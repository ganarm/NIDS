"""Export MLflow summary metrics and per-class test metrics as CSV tables."""

import json
import os
import sys
import tempfile
from pathlib import Path
from typing import Any

import mlflow
import mlflow.sklearn
import numpy as np
import pandas as pd
from sklearn.metrics import precision_recall_fscore_support
from sklearn.model_selection import train_test_split

PROJECT_ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(PROJECT_ROOT))

from ml.src.models import train_baseline

MODEL_NAMES = {
    "E02_RandomForest": "Random Forest",
    "E03_XGBoost": "XGBoost",
}
REQUIRED_METRICS = (
    "accuracy",
    "precision_macro",
    "recall_macro",
    "f1_macro",
    "f1_weighted",
)
METRIC_COLUMNS = {
    "accuracy": "Accuracy",
    "precision_macro": "Precision",
    "recall_macro": "Recall",
    "f1_macro": "Macro F1",
    "f1_weighted": "Weighted F1",
}
FINAL_METRICS_PATH = PROJECT_ROOT / "research" / "tables" / "final_metrics.csv"
CLASS_METRICS_PATH = PROJECT_ROOT / "research" / "tables" / "class_wise_metrics.csv"


def tracking_uri_candidates() -> list[str]:
    """Find explicit, default, and local fallback MLflow tracking stores."""
    candidates: list[str] = []
    configured_uri = os.environ.get("MLFLOW_TRACKING_URI")
    if configured_uri:
        candidates.append(configured_uri)

    completed_run_store = (
        Path(tempfile.gettempdir()) / "nids-end-to-end-mlruns"
    ).resolve()
    if completed_run_store.is_dir():
        candidates.append(completed_run_store.as_uri())

    candidates.append(mlflow.get_tracking_uri())
    project_store = (PROJECT_ROOT / "mlruns").resolve()
    if project_store.is_dir():
        candidates.append(project_store.as_uri())

    unique_candidates: list[str] = []
    for candidate in candidates:
        if candidate not in unique_candidates:
            unique_candidates.append(candidate)
    return unique_candidates


def get_completed_runs() -> tuple[str, dict[str, Any]]:
    """Find matching finished E02/E03 runs from one tracking store."""
    required_params = {
        "dataset_sample_size": str(train_baseline.SAMPLE_SIZE),
        "dataset_sample_random_state": str(train_baseline.SAMPLE_RANDOM_STATE),
        "split_random_state": "42",
        "test_size": "0.2",
    }

    errors: list[str] = []
    for tracking_uri in tracking_uri_candidates():
        try:
            mlflow.set_tracking_uri(tracking_uri)
            experiment = mlflow.get_experiment_by_name("NIDS_MultiClass")
            if experiment is None:
                errors.append(f"{tracking_uri}: NIDS_MultiClass not found")
                continue

            runs = mlflow.search_runs(
                experiment_ids=[experiment.experiment_id],
                filter_string="attributes.status = 'FINISHED'",
            )
            matching_runs: dict[str, Any] = {}
            for run_name in MODEL_NAMES:
                candidates = runs[
                    runs["tags.mlflow.runName"] == run_name
                ].copy()
                for param_name, expected_value in required_params.items():
                    column = f"params.{param_name}"
                    if column not in candidates.columns:
                        candidates = candidates.iloc[0:0]
                        break
                    candidates = candidates[
                        candidates[column].astype(str) == expected_value
                    ]
                if candidates.empty:
                    break
                candidates = candidates.sort_values("end_time", ascending=False)
                run_id = str(candidates.iloc[0]["run_id"])
                run = mlflow.get_run(run_id)
                missing_metrics = [
                    metric for metric in REQUIRED_METRICS if metric not in run.data.metrics
                ]
                if missing_metrics:
                    break
                matching_runs[run_name] = run

            if len(matching_runs) == len(MODEL_NAMES):
                return tracking_uri, matching_runs
            errors.append(
                f"{tracking_uri}: missing a finished E02/E03 pair for sample "
                f"size {train_baseline.SAMPLE_SIZE}"
            )
        except Exception as error:
            errors.append(f"{tracking_uri}: {type(error).__name__}: {error}")

    raise RuntimeError(
        "Could not find completed matching E02 and E03 MLflow runs. Checked: "
        + " | ".join(errors)
    )


def load_test_data() -> tuple[pd.DataFrame, np.ndarray, list[str]]:
    """Recreate the deterministic sampled test split used for the experiments."""
    data_directory = train_baseline.resolve_data_directory()
    features, labels = train_baseline.load_dataset(data_directory)
    with train_baseline.LABEL_MAPPING_PATH.open(encoding="utf-8") as mapping_file:
        mapping = json.load(mapping_file)
    label_to_id = {
        str(label): int(class_id)
        for label, class_id in mapping["label_to_id"].items()
    }
    id_to_label = {
        int(class_id): str(label)
        for class_id, label in mapping["id_to_label"].items()
    }

    encoded_labels = labels.map(label_to_id)
    if encoded_labels.isna().any():
        unknown = sorted(labels[encoded_labels.isna()].unique().tolist())
        raise ValueError(f"Dataset contains labels absent from the model mapping: {unknown}")
    encoded_array = encoded_labels.to_numpy(dtype=np.int32)
    class_ids = np.arange(len(id_to_label))
    x_train, x_test, _, y_test = train_test_split(
        features,
        encoded_array,
        test_size=0.2,
        random_state=42,
        stratify=encoded_array,
    )
    if x_train.columns.tolist() != features.columns.tolist():
        raise ValueError("Recreated feature ordering differs from training.")
    del x_train, features, labels, encoded_labels, encoded_array
    return x_test, y_test, [id_to_label[int(class_id)] for class_id in class_ids]


def validate_run_metrics(
    run_name: str,
    logged_metrics: dict[str, float],
    predictions: np.ndarray,
    y_test: np.ndarray,
    class_ids: np.ndarray,
) -> None:
    """Confirm loaded models reproduce metrics recorded by MLflow."""
    calculated, _ = train_baseline.evaluate_model(
        y_test,
        predictions,
        class_labels=class_ids,
    )
    for metric in REQUIRED_METRICS:
        if not np.isclose(
            calculated[metric],
            logged_metrics[metric],
            rtol=0,
            atol=1e-10,
        ):
            raise ValueError(
                f"{run_name} {metric} does not match the recorded MLflow metric: "
                f"{calculated[metric]} != {logged_metrics[metric]}."
            )


def main() -> None:
    tracking_uri, runs = get_completed_runs()
    print(f"Using MLflow tracking store: {tracking_uri}")
    print("Recreating the original 500,000-row sample and stratified test split...")
    x_test, y_test, class_names = load_test_data()
    class_ids = np.arange(len(class_names))
    if len(class_names) != 15:
        raise ValueError(
            f"Expected 15 CIC-IDS2017 classes, found {len(class_names)}."
        )

    final_rows: list[dict[str, Any]] = []
    xgboost_report: tuple[np.ndarray, np.ndarray] | None = None
    for run_name, display_name in MODEL_NAMES.items():
        run = runs[run_name]
        model = mlflow.sklearn.load_model(f"runs:/{run.info.run_id}/model")
        if model.feature_names_in_.tolist() != x_test.columns.tolist():
            raise ValueError(
                f"{display_name} feature columns differ from the recreated test set."
            )

        predictions = model.predict(x_test)
        logged_metrics = run.data.metrics
        validate_run_metrics(
            run_name,
            logged_metrics,
            predictions,
            y_test,
            class_ids,
        )
        final_rows.append(
            {
                "Model": display_name,
                **{
                    output_name: float(logged_metrics[input_name])
                    for input_name, output_name in METRIC_COLUMNS.items()
                },
            }
        )
        if run_name == "E03_XGBoost":
            xgboost_report = (y_test.copy(), np.asarray(predictions))
        del model, predictions

    if xgboost_report is None:
        raise RuntimeError("The completed E03 XGBoost run was not evaluated.")

    y_true, xgboost_predictions = xgboost_report
    precision, recall, f1, support = precision_recall_fscore_support(
        y_true,
        xgboost_predictions,
        labels=class_ids,
        zero_division=0,
    )
    class_rows = [
        {
            "Class": class_names[index],
            "Precision": float(precision[index]),
            "Recall": float(recall[index]),
            "F1-score": float(f1[index]),
            "Support": int(support[index]),
            "Model": "XGBoost (E03)",
        }
        for index in range(len(class_names))
    ]

    FINAL_METRICS_PATH.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(final_rows).to_csv(
        FINAL_METRICS_PATH,
        index=False,
        encoding="utf-8-sig",
        float_format="%.12f",
    )
    pd.DataFrame(class_rows).to_csv(
        CLASS_METRICS_PATH,
        index=False,
        encoding="utf-8-sig",
        float_format="%.12f",
    )

    print("\nFinal metrics (Precision and Recall are macro averages):")
    print(pd.DataFrame(final_rows).to_string(index=False, float_format=lambda x: f"{x:.12f}"))
    print("\nClass-wise metrics for best run E03 XGBoost:")
    print(pd.DataFrame(class_rows).to_string(index=False, float_format=lambda x: f"{x:.12f}"))
    print(f"\nSaved: {FINAL_METRICS_PATH}")
    print(f"Saved: {CLASS_METRICS_PATH}")
    print("Both loaded models reproduced their logged MLflow test metrics.")


if __name__ == "__main__":
    main()
