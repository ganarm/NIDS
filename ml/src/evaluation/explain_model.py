"""Generate SHAP explanations for the saved CIC-IDS2017 multiclass model."""

import json
from pathlib import Path
from typing import Any

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import shap
from sklearn.model_selection import train_test_split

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
LABEL_MAPPING_PATH = (
    PROJECT_ROOT / "ml" / "artifacts" / "models" / "label_encoder_mapping.json"
)
FIGURES_DIR = PROJECT_ROOT / "research" / "figures"
TABLES_DIR = PROJECT_ROOT / "research" / "tables"
SAMPLE_SIZE = 500
RANDOM_STATE = 42
CHUNK_SIZE = 100_000
FIGURE_DPI = 300


def resolve_data_directory() -> Path:
    """Find a directory containing all CIC-IDS2017 source files."""
    for candidate in (EXPECTED_DATA_DIR, LEGACY_DATA_DIR):
        if all((candidate / filename).is_file() for filename in CSV_FILES):
            return candidate
    raise FileNotFoundError(
        "Could not find all eight CIC-IDS2017 CSVs in "
        f"{EXPECTED_DATA_DIR} or {LEGACY_DATA_DIR}."
    )


def load_label_ids(
    data_dir: Path, label_to_id: dict[str, int]
) -> np.ndarray:
    """Read only labels in chunks, preserving training dataset row order."""
    label_parts: list[np.ndarray] = []
    for filename in CSV_FILES:
        file_path = data_dir / filename
        for chunk in pd.read_csv(
            file_path,
            usecols=lambda column: column.strip() == "Label",
            chunksize=CHUNK_SIZE,
            low_memory=False,
        ):
            chunk.columns = chunk.columns.str.strip()
            if "Label" not in chunk.columns:
                raise ValueError(f"Missing Label column in {file_path}")
            labels = chunk["Label"].astype("string").str.strip().dropna()
            encoded = labels.map(label_to_id)
            if encoded.isna().any():
                unknown_labels = sorted(labels[encoded.isna()].unique().tolist())
                raise ValueError(
                    f"Labels in {file_path} are missing from the saved model mapping: "
                    f"{unknown_labels}"
                )
            label_parts.append(encoded.to_numpy(dtype=np.int32))

    if not label_parts:
        raise ValueError("No labeled rows were found in the CIC-IDS2017 CSV files.")
    return np.concatenate(label_parts)


def load_sample_rows(
    data_dir: Path,
    sample_indices: np.ndarray,
    label_to_id: dict[str, int],
    feature_names: list[str],
) -> tuple[pd.DataFrame, np.ndarray]:
    """Load only requested rows from source CSVs using bounded-size chunks."""
    ordered_indices = np.sort(sample_indices)
    sample_features: list[pd.DataFrame] = []
    sample_labels: list[np.ndarray] = []
    global_offset = 0

    for filename in CSV_FILES:
        file_path = data_dir / filename
        for chunk in pd.read_csv(file_path, chunksize=CHUNK_SIZE, low_memory=False):
            chunk.columns = chunk.columns.str.strip()
            if chunk.columns.duplicated().any():
                raise ValueError(f"Duplicate columns found in {file_path}.")
            if "Label" not in chunk.columns:
                raise ValueError(f"Missing Label column in {file_path}")

            chunk["Label"] = chunk["Label"].astype("string").str.strip()
            chunk = chunk.dropna(subset=["Label"])
            chunk_end = global_offset + len(chunk)
            left = np.searchsorted(ordered_indices, global_offset, side="left")
            right = np.searchsorted(ordered_indices, chunk_end, side="left")
            if left < right:
                local_indices = ordered_indices[left:right] - global_offset
                selected = chunk.iloc[local_indices]
                selected_labels = selected["Label"].map(label_to_id)
                if selected_labels.isna().any():
                    raise ValueError(
                        f"Unknown label in sampled rows from {file_path}."
                    )

                selected_features = selected.drop(
                    columns=[
                        column
                        for column in ("Label", *LEAKAGE_COLUMNS)
                        if column in selected.columns
                    ]
                )
                missing_features = sorted(set(feature_names) - set(selected_features.columns))
                extra_features = sorted(set(selected_features.columns) - set(feature_names))
                if missing_features or extra_features:
                    raise ValueError(
                        f"Feature columns in {file_path} do not match the saved "
                        f"pipeline. Missing: {missing_features}; extra: {extra_features}"
                    )
                selected_features = selected_features.loc[:, feature_names]
                non_numeric = selected_features.select_dtypes(
                    exclude=[np.number]
                ).columns.tolist()
                if non_numeric:
                    raise ValueError(
                        f"Non-numeric features in {file_path}: {non_numeric}"
                    )

                sample_features.append(
                    selected_features.replace([np.inf, -np.inf], np.nan).astype(
                        np.float32
                    )
                )
                sample_labels.append(selected_labels.to_numpy(dtype=np.int32))
            global_offset = chunk_end

    if sum(len(part) for part in sample_features) != len(sample_indices):
        raise ValueError(
            "Could not load every selected test row; check that the data files "
            "match those used to train the saved model."
        )
    return (
        pd.concat(sample_features, ignore_index=True, copy=False),
        np.concatenate(sample_labels),
    )


def normalize_shap_values(values: Any, class_count: int) -> np.ndarray:
    """Normalize SHAP's supported multiclass return shapes to (rows, features, classes)."""
    if isinstance(values, list):
        if len(values) != class_count:
            raise ValueError(
                f"SHAP returned {len(values)} outputs for {class_count} classes."
            )
        values = np.stack(values, axis=-1)
    values = np.asarray(values)
    if values.ndim == 2 and class_count == 1:
        values = values[:, :, np.newaxis]
    if values.ndim != 3 or values.shape[2] != class_count:
        raise ValueError(
            "Unsupported SHAP output shape "
            f"{values.shape}; expected (rows, features, {class_count})."
        )
    return values


def main() -> None:
    if not MODEL_PATH.is_file():
        raise FileNotFoundError(
            f"Trained multiclass model not found: {MODEL_PATH}. "
            "Run ml/src/models/train_baseline.py first."
        )
    if not LABEL_MAPPING_PATH.is_file():
        raise FileNotFoundError(
            f"Label mapping not found: {LABEL_MAPPING_PATH}. "
            "Run ml/src/models/train_baseline.py first."
        )

    model = joblib.load(MODEL_PATH)
    with LABEL_MAPPING_PATH.open(encoding="utf-8") as mapping_file:
        label_mapping = json.load(mapping_file)
    label_to_id = {
        str(label): int(label_id)
        for label, label_id in label_mapping["label_to_id"].items()
    }
    id_to_label = {
        int(label_id): str(label)
        for label_id, label in label_mapping["id_to_label"].items()
    }
    if not hasattr(model, "named_steps") or "preprocessor" not in model.named_steps:
        raise TypeError("Saved model must be a fitted sklearn pipeline with preprocessor.")
    if "classifier" not in model.named_steps:
        raise TypeError("Saved model pipeline does not contain a classifier step.")
    if "DDoS" not in label_to_id:
        raise ValueError("The saved label mapping does not contain the DDoS class.")

    preprocessor = model.named_steps["preprocessor"]
    classifier = model.named_steps["classifier"]
    feature_names = list(model.feature_names_in_)
    class_ids = sorted(id_to_label)
    if class_ids != list(range(len(class_ids))):
        raise ValueError("Saved label IDs must be contiguous and start at zero.")
    class_names = [id_to_label[class_id] for class_id in class_ids]
    ddos_class_id = label_to_id["DDoS"]
    ddos_output_index = class_ids.index(ddos_class_id)

    data_dir = resolve_data_directory()
    print(f"Using dataset directory: {data_dir}")
    encoded_labels = load_label_ids(data_dir, label_to_id)
    if len(encoded_labels) < SAMPLE_SIZE:
        raise ValueError(
            f"Dataset has fewer than {SAMPLE_SIZE} labeled rows; cannot create "
            "the matching 80/20 test sample."
        )
    _, test_indices = train_test_split(
        np.arange(len(encoded_labels)),
        test_size=0.2,
        random_state=RANDOM_STATE,
        stratify=encoded_labels,
    )
    if len(test_indices) < SAMPLE_SIZE:
        raise ValueError(f"Test split has fewer than {SAMPLE_SIZE} rows.")
    rng = np.random.default_rng(RANDOM_STATE)
    sample_indices = rng.choice(test_indices, size=SAMPLE_SIZE, replace=False)

    features, sample_labels = load_sample_rows(
        data_dir,
        sample_indices,
        label_to_id,
        feature_names,
    )
    transformed = preprocessor.transform(features)
    transformed = np.asarray(transformed)
    if transformed.ndim != 2 or transformed.shape[1] != len(feature_names):
        raise ValueError(
            "Pipeline preprocessing output does not match the input feature names."
        )

    explainer = shap.TreeExplainer(classifier)
    explanation = explainer(transformed)
    values = normalize_shap_values(explanation.values, len(class_names))
    if values.shape[:2] != transformed.shape:
        raise ValueError(
            f"SHAP values shape {values.shape} does not match data {transformed.shape}."
        )
    base_values = np.asarray(explanation.base_values)
    if base_values.ndim == 0:
        base_values = np.full((SAMPLE_SIZE, len(class_names)), base_values.item())
    elif base_values.ndim == 1:
        if len(base_values) == len(class_names):
            base_values = np.broadcast_to(base_values, (SAMPLE_SIZE, len(class_names)))
        elif len(base_values) == SAMPLE_SIZE:
            base_values = np.repeat(base_values[:, np.newaxis], len(class_names), axis=1)
    if base_values.shape != (SAMPLE_SIZE, len(class_names)):
        raise ValueError(f"Unsupported SHAP base value shape: {base_values.shape}.")

    predictions = np.asarray(classifier.predict(transformed), dtype=np.int32)
    ddos_predictions = np.flatnonzero(predictions == ddos_class_id)
    if len(ddos_predictions) == 0:
        raise ValueError(
            "The 500-row test sample contains no rows predicted as DDoS, so a "
            "DDoS force plot cannot be generated. Re-run to draw a new sample."
        )
    ddos_row = int(ddos_predictions[0])

    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    TABLES_DIR.mkdir(parents=True, exist_ok=True)
    global_importance = np.mean(np.abs(values), axis=(0, 2))
    importance_order = np.argsort(global_importance)[::-1]

    plt.figure()
    shap.summary_plot(
        np.mean(np.abs(values), axis=2),
        transformed,
        feature_names=feature_names,
        plot_type="bar",
        max_display=20,
        show=False,
    )
    plt.gcf().set_size_inches(12, 9)
    plt.tight_layout()
    plt.savefig(
        FIGURES_DIR / "shap_summary_bar.png",
        dpi=FIGURE_DPI,
        bbox_inches="tight",
    )
    plt.close()

    plt.figure()
    shap.summary_plot(
        values[:, :, ddos_output_index],
        transformed,
        feature_names=feature_names,
        max_display=20,
        show=False,
    )
    plt.gcf().set_size_inches(12, 9)
    plt.tight_layout()
    plt.savefig(
        FIGURES_DIR / "shap_summary_dot.png",
        dpi=FIGURE_DPI,
        bbox_inches="tight",
    )
    plt.close()

    shap.plots.force(
        float(base_values[ddos_row, ddos_output_index]),
        values[ddos_row, :, ddos_output_index],
        features=transformed[ddos_row],
        feature_names=feature_names,
        matplotlib=True,
        show=False,
    )
    plt.gcf().set_size_inches(18, 4)
    plt.savefig(
        FIGURES_DIR / "shap_force_ddos.png",
        dpi=FIGURE_DPI,
        bbox_inches="tight",
    )
    plt.close()

    waterfall_explanation = shap.Explanation(
        values=values[ddos_row, :, ddos_output_index],
        base_values=float(base_values[ddos_row, ddos_output_index]),
        data=transformed[ddos_row],
        feature_names=feature_names,
    )
    shap.plots.waterfall(waterfall_explanation, max_display=20, show=False)
    plt.gcf().set_size_inches(12, 9)
    plt.savefig(
        FIGURES_DIR / "shap_waterfall_ddos.png",
        dpi=FIGURE_DPI,
        bbox_inches="tight",
    )
    plt.close()

    top_features = pd.DataFrame(
        {
            "rank": np.arange(1, len(importance_order) + 1),
            "feature": [feature_names[index] for index in importance_order],
            "mean_absolute_shap_value": global_importance[importance_order],
        }
    ).head(15)
    top_features.to_csv(
        TABLES_DIR / "shap_top_15_features.csv",
        index=False,
        encoding="utf-8-sig",
    )

    print(f"Explained {SAMPLE_SIZE} rows from the reproducible 20% test split.")
    print(
        "DDoS force/waterfall example: "
        f"sample row {ddos_row}, predicted {id_to_label[int(predictions[ddos_row])]}, "
        f"actual {id_to_label[int(sample_labels[ddos_row])]}"
    )
    print("\nTop 15 features by mean absolute SHAP value across classes:")
    print(top_features.to_string(index=False))
    print(f"\nResearch figures saved to: {FIGURES_DIR}")
    print(f"Feature table saved to: {TABLES_DIR / 'shap_top_15_features.csv'}")


if __name__ == "__main__":
    main()
