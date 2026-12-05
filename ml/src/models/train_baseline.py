"""Train and compare multiclass CIC-IDS2017 baselines E02 and E03."""

import gc
import json
from collections import Counter
from pathlib import Path
from typing import Any

import joblib
import matplotlib.pyplot as plt
import mlflow
import mlflow.sklearn
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.utils.class_weight import compute_sample_weight
from xgboost import XGBClassifier

PROJECT_ROOT = Path(__file__).resolve().parents[3]
EXPECTED_DATA_DIR = PROJECT_ROOT / "ml" / "data" / "raw" / "CIC-IDS2017"
LEGACY_DATA_DIR = PROJECT_ROOT / "MachineLearningCVE"
CSV_FILES = (
    "Monday-WorkingHours.pcap_ISCX.csv",
    "Tuesday-WorkingHours.pcap_ISCX.csv",
    "Wednesday-workingHours.pcap_ISCX.csv",
    "Thursday-WorkingHours-Morning-WebAttacks.pcap_ISCX.csv",
    "Thursday-WorkingHours-Afternoon-Infilteration.pcap_ISCX.csv",
    "Friday-WorkingHours-Morning.pcap_ISCX.csv",
    "Friday-WorkingHours-Afternoon-PortScan.pcap_ISCX.csv",
    "Friday-WorkingHours-Afternoon-DDos.pcap_ISCX.csv",
)
LEAKAGE_COLUMNS = (
    "Flow ID",
    "Source IP",
    "Destination IP",
    "Timestamp",
    "Fwd Header Length.1",
)
MODEL_PATH = PROJECT_ROOT / "ml" / "artifacts" / "models" / "best_multiclass_model.pkl"
RANDOM_FOREST_MODEL_PATH = (
    PROJECT_ROOT / "ml" / "artifacts" / "models" / "random_forest_model.pkl"
)
LABEL_MAPPING_PATH = (
    PROJECT_ROOT / "ml" / "artifacts" / "models" / "label_encoder_mapping.json"
)
SAMPLE_SIZE = 500_000
SAMPLE_RANDOM_STATE = 42
CSV_CHUNK_SIZE = 25_000


def resolve_data_directory() -> Path:
    """Find a directory containing all expected CIC-IDS2017 files."""
    for candidate in (EXPECTED_DATA_DIR, LEGACY_DATA_DIR):
        if all((candidate / filename).is_file() for filename in CSV_FILES):
            return candidate

    missing = [
        filename
        for filename in CSV_FILES
        if not (EXPECTED_DATA_DIR / filename).is_file()
    ]
    raise FileNotFoundError(
        "Could not find all eight CIC-IDS2017 CSVs. Expected them in "
        f"{EXPECTED_DATA_DIR}. Missing: {', '.join(missing)}"
    )


def count_dataset_labels(data_dir: Path) -> Counter[str]:
    """Count labels in bounded-size chunks before allocating a stratified sample."""
    counts: Counter[str] = Counter()
    for filename in CSV_FILES:
        file_path = data_dir / filename
        if not file_path.is_file():
            raise FileNotFoundError(f"Dataset file not found: {file_path}")
        for chunk in pd.read_csv(
            file_path,
            usecols=lambda column: column.strip() == "Label",
            chunksize=CSV_CHUNK_SIZE,
            low_memory=False,
        ):
            chunk.columns = chunk.columns.str.strip()
            if "Label" not in chunk.columns:
                raise ValueError(f"Missing required Label column in {file_path}")
            labels = chunk["Label"].astype("string").str.strip().dropna()
            counts.update(labels.value_counts().to_dict())
    return counts


def allocate_sample_quotas(
    label_counts: Counter[str], sample_size: int
) -> dict[str, int]:
    """Allocate a proportional random sample while retaining every class."""
    total_rows = sum(label_counts.values())
    if total_rows < sample_size:
        raise ValueError(
            f"Dataset contains {total_rows:,} labeled rows, fewer than the "
            f"requested sample size of {sample_size:,}."
        )

    labels = sorted(label_counts)
    proportions = np.array([label_counts[label] for label in labels], dtype=np.float64)
    exact_quotas = proportions * sample_size / total_rows
    quotas_array = np.floor(exact_quotas).astype(int)
    remainders = exact_quotas - quotas_array
    remaining = sample_size - int(quotas_array.sum())
    for index in np.argsort(-remainders)[:remaining]:
        quotas_array[index] += 1

    minimums = np.minimum(
        np.array([label_counts[label] for label in labels], dtype=int),
        2,
    )
    quotas_array = np.maximum(quotas_array, minimums)
    while quotas_array.sum() > sample_size:
        available = np.flatnonzero(quotas_array > minimums)
        if not len(available):
            raise ValueError("Cannot allocate the requested sample across labels.")
        donor = available[np.argmax(quotas_array[available])]
        quotas_array[donor] -= 1
    while quotas_array.sum() < sample_size:
        available = np.flatnonzero(
            quotas_array < np.array([label_counts[label] for label in labels])
        )
        if not len(available):
            raise ValueError("Cannot allocate the requested sample across labels.")
        recipient = available[np.argmax(remainders[available])]
        quotas_array[recipient] += 1

    return {
        label: int(quota) for label, quota in zip(labels, quotas_array)
    }


def load_dataset(data_dir: Path) -> tuple[pd.DataFrame, pd.Series]:
    """Read CSVs in chunks and keep a reproducible, stratified random sample."""
    label_counts = count_dataset_labels(data_dir)
    if not label_counts:
        raise ValueError("No non-missing labels were found in the dataset.")
    quotas = allocate_sample_quotas(label_counts, SAMPLE_SIZE)
    print(
        f"Sampling {SAMPLE_SIZE:,} of {sum(label_counts.values()):,} labeled rows "
        f"with random_state={SAMPLE_RANDOM_STATE}."
    )

    reservoirs: dict[str, pd.DataFrame] = {}
    expected_features: list[str] | None = None
    rng = np.random.default_rng(SAMPLE_RANDOM_STATE)

    for filename in CSV_FILES:
        file_path = data_dir / filename
        loaded_rows = 0
        for frame in pd.read_csv(
            file_path,
            chunksize=CSV_CHUNK_SIZE,
            low_memory=False,
        ):
            frame.columns = frame.columns.str.strip()
            if frame.columns.duplicated().any():
                duplicates = frame.columns[frame.columns.duplicated()].tolist()
                raise ValueError(f"Duplicate columns in {file_path}: {duplicates}")
            if "Label" not in frame.columns:
                raise ValueError(f"Missing required Label column in {file_path}")

            frame["Label"] = frame["Label"].astype("string").str.strip()
            frame = frame.dropna(subset=["Label"])
            frame = frame.drop(
                columns=[
                    column for column in LEAKAGE_COLUMNS if column in frame.columns
                ]
            )
            feature_columns = [column for column in frame.columns if column != "Label"]
            if expected_features is None:
                expected_features = feature_columns
            elif feature_columns != expected_features:
                raise ValueError(
                    f"Feature columns in {file_path} do not match the first CSV."
                )

            non_numeric = frame[feature_columns].select_dtypes(
                exclude=[np.number]
            ).columns
            if len(non_numeric):
                raise ValueError(
                    f"Non-numeric feature columns in {file_path}: "
                    f"{non_numeric.tolist()}"
                )
            frame[feature_columns] = (
                frame[feature_columns]
                .replace([np.inf, -np.inf], np.nan)
                .astype(np.float32)
            )

            for label in frame["Label"].unique():
                quota = quotas[str(label)]
                candidates = frame.loc[frame["Label"] == label].copy()
                candidates["_sample_priority"] = rng.random(len(candidates))
                if len(candidates) > quota:
                    candidates = candidates.nsmallest(quota, "_sample_priority")

                existing = reservoirs.get(str(label))
                if existing is not None:
                    candidates = pd.concat(
                        [existing, candidates],
                        ignore_index=True,
                        copy=False,
                    )
                if len(candidates) > quota:
                    priorities = candidates["_sample_priority"].to_numpy()
                    keep = np.argpartition(priorities, quota - 1)[:quota]
                    candidates = candidates.iloc[keep]
                reservoirs[str(label)] = candidates

            loaded_rows += len(frame)
        print(f"Scanned {loaded_rows:,} rows from {file_path.name}")

    missing_samples = {
        label: quota
        for label, quota in quotas.items()
        if label not in reservoirs or len(reservoirs[label]) != quota
    }
    if missing_samples:
        raise ValueError(f"Could not sample the requested rows for classes: {missing_samples}")

    dataset = pd.concat(reservoirs.values(), ignore_index=True, copy=False)
    dataset.drop(columns=["_sample_priority"], inplace=True)
    labels = dataset.pop("Label").astype(str)
    if dataset.empty:
        raise ValueError("The sampled dataset contains no rows.")
    return dataset, labels


def build_pipeline(feature_columns: list[str], classifier: Any) -> Pipeline:
    """Build the numerical preprocessing and estimator pipeline."""
    numerical_pipeline = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
        ]
    )
    preprocessor = ColumnTransformer(
        transformers=[("numerical", numerical_pipeline, feature_columns)],
        remainder="drop",
    )
    return Pipeline(
        steps=[
            ("preprocessor", preprocessor),
            ("classifier", classifier),
        ]
    )


def build_experiments(class_count: int) -> list[tuple[str, Any, dict[str, Any]]]:
    """Return configured estimators and the parameters to log for each run."""
    rf_params = {
        "n_estimators": 100,
        "max_depth": None,
        "max_features": "sqrt",
        "min_samples_split": 2,
        "min_samples_leaf": 1,
        "class_weight": "balanced",
        "random_state": 42,
        "n_jobs": -1,
    }
    xgb_params = {
        "n_estimators": 100,
        "max_depth": 6,
        "learning_rate": 0.1,
        "subsample": 0.8,
        "colsample_bytree": 0.8,
        "objective": "multi:softprob",
        "num_class": class_count,
        "eval_metric": "mlogloss",
        "tree_method": "hist",
        "random_state": 42,
        "n_jobs": -1,
    }
    return [
        (
            "E02_RandomForest",
            RandomForestClassifier(**rf_params),
            {"experiment": "E02", "imbalance_handling": "class_weight=balanced", **rf_params},
        ),
        (
            "E03_XGBoost",
            XGBClassifier(**xgb_params),
            {
                "experiment": "E03",
                "imbalance_handling": "balanced training sample_weight",
                **xgb_params,
            },
        ),
    ]


def evaluate_model(
    labels: np.ndarray,
    predictions: np.ndarray,
    class_labels: np.ndarray,
) -> tuple[dict[str, float], np.ndarray]:
    """Calculate multiclass classification metrics and confusion matrix."""
    metrics = {
        "accuracy": float(accuracy_score(labels, predictions)),
        "f1_macro": float(
            f1_score(
                labels,
                predictions,
                labels=class_labels,
                average="macro",
                zero_division=0,
            )
        ),
        "f1_weighted": float(
            f1_score(
                labels,
                predictions,
                labels=class_labels,
                average="weighted",
                zero_division=0,
            )
        ),
        "precision_macro": float(
            precision_score(
                labels,
                predictions,
                labels=class_labels,
                average="macro",
                zero_division=0,
            )
        ),
        "recall_macro": float(
            recall_score(
                labels,
                predictions,
                labels=class_labels,
                average="macro",
                zero_division=0,
            )
        ),
        "precision_weighted": float(
            precision_score(
                labels,
                predictions,
                labels=class_labels,
                average="weighted",
                zero_division=0,
            )
        ),
        "recall_weighted": float(
            recall_score(
                labels,
                predictions,
                labels=class_labels,
                average="weighted",
                zero_division=0,
            )
        ),
    }
    matrix = confusion_matrix(labels, predictions, labels=class_labels)
    return metrics, matrix


def log_confusion_matrix(
    matrix: np.ndarray, class_names: list[str], experiment_name: str
) -> None:
    """Log the confusion matrix as a figure artifact for an MLflow run."""
    expected_shape = (len(class_names), len(class_names))
    if matrix.shape != expected_shape:
        raise ValueError(
            f"Confusion matrix shape {matrix.shape} does not match "
            f"{len(class_names)} class labels."
        )

    figure, axis = plt.subplots(figsize=(max(10, len(class_names) * 0.8), 8))
    image = axis.imshow(matrix, interpolation="nearest", cmap="Blues")
    figure.colorbar(image, ax=axis)
    tick_locations = np.arange(len(class_names))
    axis.set(
        xticks=tick_locations,
        yticks=tick_locations,
        xticklabels=class_names,
        yticklabels=class_names,
        xlabel="Predicted label",
        ylabel="True label",
    )
    plt.setp(axis.get_xticklabels(), rotation=90, ha="center")

    threshold = matrix.max() / 2 if matrix.size else 0
    for row_index, column_index in np.ndindex(matrix.shape):
        axis.text(
            column_index,
            row_index,
            f"{matrix[row_index, column_index]:d}",
            ha="center",
            va="center",
            color="white" if matrix[row_index, column_index] > threshold else "black",
        )

    axis.set_title(f"{experiment_name} Confusion Matrix")
    figure.tight_layout()
    try:
        mlflow.log_figure(figure, "confusion_matrix.png")
    finally:
        plt.close(figure)


def main() -> None:
    data_dir = resolve_data_directory()
    print(f"Using dataset directory: {data_dir}")
    features, original_labels = load_dataset(data_dir)

    label_encoder = LabelEncoder()
    encoded_labels = label_encoder.fit_transform(original_labels)
    class_names = label_encoder.classes_.tolist()
    class_counts = pd.Series(original_labels).value_counts().sort_index()
    dataset_row_count = len(original_labels)
    if class_counts.min() < 2:
        raise ValueError(
            "Stratified 80/20 split requires at least two rows in every class."
        )

    label_mapping = {
        "label_to_id": {
            label: int(label_id)
            for label_id, label in enumerate(class_names)
        },
        "id_to_label": {
            str(label_id): label for label_id, label in enumerate(class_names)
        },
    }
    LABEL_MAPPING_PATH.parent.mkdir(parents=True, exist_ok=True)
    LABEL_MAPPING_PATH.write_text(
        json.dumps(label_mapping, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )

    x_train, x_test, y_train, y_test = train_test_split(
        features,
        encoded_labels,
        test_size=0.2,
        random_state=42,
        stratify=encoded_labels,
    )
    feature_columns = x_train.columns.tolist()
    del features, original_labels, encoded_labels
    gc.collect()
    print(
        f"Dataset: {dataset_row_count:,} rows, {len(feature_columns)} features, "
        f"{len(class_names)} original classes."
    )
    mlflow.set_experiment("NIDS_MultiClass")
    print(f"Training rows: {len(x_train):,}; test rows: {len(x_test):,}.")

    summaries: list[dict[str, Any]] = []
    best_model_score: tuple[float, float] | None = None
    best_model_name: str | None = None

    for run_name, classifier, parameters in build_experiments(len(class_names)):
        print(f"\nStarting {run_name}...")
        model = build_pipeline(feature_columns, classifier)

        with mlflow.start_run(run_name=run_name):
            mlflow.log_params(parameters)
            mlflow.log_param("test_size", 0.2)
            mlflow.log_param("split_random_state", 42)
            mlflow.log_param("dataset_sample_size", dataset_row_count)
            mlflow.log_param("dataset_sample_random_state", SAMPLE_RANDOM_STATE)
            mlflow.log_param("class_count", len(class_names))
            mlflow.log_dict(label_mapping, "label_encoder_mapping.json")

            if run_name == "E03_XGBoost":
                sample_weights = compute_sample_weight(
                    class_weight="balanced",
                    y=y_train,
                )
                model.fit(
                    x_train,
                    y_train,
                    classifier__sample_weight=sample_weights,
                )
            else:
                model.fit(x_train, y_train)

            predictions = model.predict(x_test)
            metrics, matrix = evaluate_model(
                y_test,
                predictions,
                class_labels=np.arange(len(class_names)),
            )
            mlflow.log_metrics(metrics)

            if run_name == "E02_RandomForest":
                RANDOM_FOREST_MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)
                joblib.dump(model, RANDOM_FOREST_MODEL_PATH)

            model_score = (metrics["f1_macro"], metrics["accuracy"])
            if best_model_score is None or model_score > best_model_score:
                MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)
                joblib.dump(model, MODEL_PATH)
                best_model_score = model_score
                best_model_name = run_name

            log_confusion_matrix(matrix, class_names, run_name)
            mlflow.sklearn.log_model(
                model,
                artifact_path="model",
                serialization_format="cloudpickle",
            )
            summaries.append({"model": run_name, **metrics})
            print(f"{run_name} metrics: {metrics}")

        del model
        gc.collect()

    print("\nModel comparison (higher is better):")
    columns = (
        ("Model", "model", 20),
        ("Accuracy", "accuracy", 12),
        ("F1 Macro", "f1_macro", 12),
        ("F1 Weighted", "f1_weighted", 14),
        ("Precision Macro", "precision_macro", 17),
        ("Recall Macro", "recall_macro", 14),
    )
    print(" | ".join(title.ljust(width) for title, _, width in columns))
    print("-+-".join("-" * width for _, _, width in columns))
    for summary in summaries:
        print(
            " | ".join(
                (
                    str(summary[key]).ljust(width)
                    if key == "model"
                    else f"{summary[key]:.6f}".ljust(width)
                )
                for _, key, width in columns
            )
        )

    print(f"\nBest model by macro F1 (accuracy breaks ties): {best_model_name}")
    print(f"Best model saved to: {MODEL_PATH}")
    print(f"Label encoder mapping saved to: {LABEL_MAPPING_PATH}")
    print("MLflow experiment: NIDS_MultiClass")


if __name__ == "__main__":
    main()
