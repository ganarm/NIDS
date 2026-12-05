"""Generate publication-quality SHAP plots for the CIC-IDS2017 DDoS data."""

import json
import logging
from pathlib import Path
from typing import Any

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import shap

PROJECT_ROOT = Path(__file__).resolve().parents[3]
MODEL_PATH = PROJECT_ROOT / "ml" / "artifacts" / "models" / "best_multiclass_model.pkl"
LABEL_MAPPING_PATH = (
    PROJECT_ROOT / "ml" / "artifacts" / "models" / "label_encoder_mapping.json"
)
DATA_PATHS = (
    PROJECT_ROOT
    / "ml"
    / "data"
    / "raw"
    / "CIC-IDS2017"
    / "Friday-WorkingHours-Afternoon-DDos.pcap_ISCX.csv",
    PROJECT_ROOT
    / "MachineLearningCVE"
    / "Friday-WorkingHours-Afternoon-DDos.pcap_ISCX.csv",
)
FIGURES_DIR = PROJECT_ROOT / "research" / "figures"
SAMPLE_SIZE = 500
RANDOM_STATE = 42
FIGURE_DPI = 300
LEAKAGE_COLUMNS = (
    "Flow ID",
    "Source IP",
    "Destination IP",
    "Timestamp",
    "Fwd Header Length.1",
)
logger = logging.getLogger("nids.generate_shap")


def load_sample(data_path: Path, feature_names: list[str]) -> tuple[pd.DataFrame, pd.Series]:
    """Load 500 reproducible rows and align columns with the saved model."""
    data = pd.read_csv(data_path)
    data.columns = data.columns.str.strip()
    if data.columns.duplicated().any():
        duplicates = data.columns[data.columns.duplicated()].tolist()
        raise ValueError(f"Dataset has duplicate columns: {duplicates}")
    if "Label" not in data.columns:
        raise ValueError(f"Dataset is missing the required Label column: {data_path}")

    labels = data.pop("Label").astype("string").str.strip()
    data = data.drop(
        columns=[column for column in LEAKAGE_COLUMNS if column in data.columns]
    )
    missing = sorted(set(feature_names) - set(data.columns))
    unexpected = sorted(set(data.columns) - set(feature_names))
    if missing or unexpected:
        raise ValueError(
            f"Dataset feature columns do not match model. Missing: {missing}; "
            f"unexpected: {unexpected}"
        )
    data = data.loc[:, feature_names]
    non_numeric = data.select_dtypes(exclude=[np.number]).columns.tolist()
    if non_numeric:
        raise ValueError(f"Dataset has non-numeric feature columns: {non_numeric}")
    data = data.replace([np.inf, -np.inf], np.nan)

    if len(data) < SAMPLE_SIZE:
        raise ValueError(
            f"Expected at least {SAMPLE_SIZE} rows, found {len(data)} in {data_path}."
        )
    sampled_indices = data.sample(
        n=SAMPLE_SIZE,
        random_state=RANDOM_STATE,
    ).index
    return (
        data.loc[sampled_indices].reset_index(drop=True),
        labels.loc[sampled_indices].reset_index(drop=True),
    )


def normalize_shap_values(values: Any, class_count: int) -> np.ndarray:
    """Return multiclass SHAP values in (rows, features, classes) order."""
    if isinstance(values, list):
        if len(values) != class_count:
            raise ValueError(
                f"SHAP returned {len(values)} outputs for {class_count} model classes."
            )
        values = np.stack(values, axis=-1)

    result = np.asarray(values)
    if result.ndim == 2 and class_count == 1:
        result = result[:, :, np.newaxis]
    if result.ndim != 3 or result.shape[2] != class_count:
        raise ValueError(
            f"Unsupported SHAP value shape {result.shape}; expected "
            f"(rows, features, {class_count})."
        )
    return result


def normalize_base_values(values: Any, row_count: int, class_count: int) -> np.ndarray:
    """Return SHAP expected values in (rows, classes) order."""
    base_values = np.asarray(values)
    if base_values.ndim == 0:
        base_values = np.full((row_count, class_count), base_values.item())
    elif base_values.ndim == 1:
        if len(base_values) == class_count:
            base_values = np.broadcast_to(base_values, (row_count, class_count))
        elif len(base_values) == row_count and class_count == 1:
            base_values = base_values[:, np.newaxis]
    if base_values.shape != (row_count, class_count):
        raise ValueError(f"Unsupported SHAP base value shape {base_values.shape}.")
    return base_values


def main() -> None:
    if not MODEL_PATH.is_file():
        raise FileNotFoundError(
            f"Model artifact not found: {MODEL_PATH}. Train the multiclass model first."
        )
    if not LABEL_MAPPING_PATH.is_file():
        raise FileNotFoundError(
            f"Label mapping not found: {LABEL_MAPPING_PATH}. Train the multiclass model first."
        )
    data_path = next((path for path in DATA_PATHS if path.is_file()), None)
    if data_path is None:
        raise FileNotFoundError(
            "DDoS dataset file not found. Expected it under "
            f"{DATA_PATHS[0].parent} or {DATA_PATHS[1].parent}."
        )

    model = joblib.load(MODEL_PATH)
    if not hasattr(model, "named_steps") or not {
        "preprocessor",
        "classifier",
    }.issubset(model.named_steps):
        raise ValueError("Saved model must be a fitted preprocessing/classifier pipeline.")
    if not hasattr(model, "feature_names_in_"):
        raise ValueError("Saved model pipeline does not contain its input feature names.")

    with LABEL_MAPPING_PATH.open(encoding="utf-8") as mapping_file:
        mapping = json.load(mapping_file)
    label_to_id = {
        str(label): int(class_id)
        for label, class_id in mapping["label_to_id"].items()
    }
    if "DDoS" not in label_to_id:
        raise ValueError("Saved label mapping has no DDoS class.")

    feature_names = [str(name) for name in model.feature_names_in_]
    features, actual_labels = load_sample(data_path, feature_names)
    pipeline = model.named_steps
    preprocessor = pipeline["preprocessor"]
    classifier = pipeline["classifier"]
    transformed = np.asarray(preprocessor.transform(features))
    class_ids = [int(class_id) for class_id in classifier.classes_]
    if label_to_id["DDoS"] not in class_ids:
        raise ValueError("The saved classifier has no DDoS output class.")
    ddos_output = class_ids.index(label_to_id["DDoS"])

    logger.info("Calculating SHAP values for %s rows.", len(features))
    explainer = shap.TreeExplainer(classifier)
    explanation = explainer(transformed)
    values = normalize_shap_values(explanation.values, len(class_ids))
    if values.shape[:2] != transformed.shape:
        raise ValueError(
            f"SHAP output {values.shape} does not match transformed data "
            f"{transformed.shape}."
        )
    base_values = normalize_base_values(
        explanation.base_values,
        row_count=len(features),
        class_count=len(class_ids),
    )

    predictions = np.asarray(classifier.predict(transformed), dtype=int)
    ddos_rows = np.flatnonzero(predictions == label_to_id["DDoS"])
    if not len(ddos_rows):
        actual_ddos_rows = np.flatnonzero(
            actual_labels.to_numpy() == "DDoS"
        )
        if not len(actual_ddos_rows):
            raise ValueError(
                "The sample contains no rows predicted as DDoS and no actual "
                "DDoS rows to explain."
            )
        raise ValueError(
            "The model did not predict DDoS for any of the 500 sampled rows. "
            "A DDoS force plot cannot be created for this sample."
        )
    ddos_row = int(ddos_rows[0])

    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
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
        FIGURES_DIR / "shap_summary.png",
        dpi=FIGURE_DPI,
        bbox_inches="tight",
    )
    plt.close()

    shap.plots.force(
        float(base_values[ddos_row, ddos_output]),
        values[ddos_row, :, ddos_output],
        features=transformed[ddos_row],
        feature_names=feature_names,
        matplotlib=True,
        show=False,
    )
    plt.gcf().set_size_inches(18, 4)
    plt.savefig(
        FIGURES_DIR / "shap_force_plot.png",
        dpi=FIGURE_DPI,
        bbox_inches="tight",
    )
    plt.close()

    logger.info(
        "Saved SHAP plots for sampled row %s (predicted DDoS; actual label %s).",
        ddos_row,
        actual_labels.iloc[ddos_row],
    )
    print(f"SHAP summary saved: {FIGURES_DIR / 'shap_summary.png'}")
    print(f"SHAP force plot saved: {FIGURES_DIR / 'shap_force_plot.png'}")


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
    try:
        main()
    except (FileNotFoundError, ValueError, KeyError) as error:
        logger.error("%s", error)
        raise SystemExit(1) from error
    except Exception:
        logger.exception("SHAP generation failed unexpectedly.")
        raise SystemExit(1)
