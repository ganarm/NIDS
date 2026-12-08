"""Flask application factory and API routes for the NIDS model."""

import json
from collections import Counter
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
from flask import Flask, current_app, jsonify, render_template, request, send_file

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_MODEL_PATH = (
    PROJECT_ROOT / "ml" / "artifacts" / "models" / "best_multiclass_model.pkl"
)
DEFAULT_RANDOM_FOREST_PATH = (
    PROJECT_ROOT / "ml" / "artifacts" / "models" / "random_forest_model.pkl"
)
DEFAULT_LABEL_MAPPING_PATH = (
    PROJECT_ROOT / "ml" / "artifacts" / "models" / "label_encoder_mapping.json"
)
LEAKAGE_COLUMNS = {
    "Flow ID",
    "Source IP",
    "Destination IP",
    "Timestamp",
    "Fwd Header Length.1",
}
LABEL_COLUMN = "Label"
CSV_CHUNK_SIZE = 25_000


class InvalidCSVError(ValueError):
    """Raised when an uploaded CSV cannot be used by the trained pipeline."""


def _load_model_state(
    model_path: Path, label_mapping_path: Path
) -> dict[str, Any] | None:
    """Load and validate the model artifacts once when the app is created."""
    if not model_path.is_file() or not label_mapping_path.is_file():
        return None

    model = joblib.load(model_path)
    if not hasattr(model, "named_steps"):
        raise ValueError("Saved model must be a fitted sklearn pipeline.")
    if "preprocessor" not in model.named_steps or "classifier" not in model.named_steps:
        raise ValueError(
            "Saved model pipeline must contain preprocessor and classifier steps."
        )
    if not hasattr(model, "feature_names_in_"):
        raise ValueError("Saved model pipeline does not include feature names.")
    classifier = model.named_steps["classifier"]
    if not hasattr(classifier, "predict_proba") or not hasattr(classifier, "classes_"):
        raise ValueError("Saved classifier must support predict_proba and classes_.")

    with label_mapping_path.open(encoding="utf-8") as mapping_file:
        mapping = json.load(mapping_file)
    label_to_id = mapping.get("label_to_id")
    id_to_label = mapping.get("id_to_label")
    if not isinstance(label_to_id, dict) or not isinstance(id_to_label, dict):
        raise ValueError("Label mapping must contain label_to_id and id_to_label maps.")

    normalized_id_to_label = {
        int(class_id): str(label) for class_id, label in id_to_label.items()
    }
    normalized_label_to_id = {
        str(label): int(class_id) for label, class_id in label_to_id.items()
    }
    classes = [int(class_id) for class_id in classifier.classes_]
    missing_classes = [
        class_id
        for class_id in classes
        if class_id not in normalized_id_to_label
    ]
    if missing_classes:
        raise ValueError(
            f"Label mapping is missing trained model classes: {missing_classes}"
        )
    if "BENIGN" not in normalized_label_to_id:
        raise ValueError("Label mapping is missing the BENIGN class.")

    return {
        "model": model,
        "feature_names": [str(name) for name in model.feature_names_in_],
        "classes": classes,
        "id_to_label": normalized_id_to_label,
        "label_to_id": normalized_label_to_id,
        "benign_class_id": normalized_label_to_id["BENIGN"],
    }


def create_app(config: dict[str, Any] | None = None) -> Flask:
    """Create the Flask app and load the trained model into memory once."""
    app = Flask(__name__)
    app.config.from_mapping(
        MODEL_PATH=str(DEFAULT_MODEL_PATH),
        RANDOM_FOREST_MODEL_PATH=str(DEFAULT_RANDOM_FOREST_PATH),
        LABEL_MAPPING_PATH=str(DEFAULT_LABEL_MAPPING_PATH),
        MAX_CONTENT_LENGTH=256 * 1024 * 1024,
    )
    if config:
        app.config.update(config)

    app.extensions["nids_model_state"] = _load_model_state(
        Path(app.config["MODEL_PATH"]),
        Path(app.config["LABEL_MAPPING_PATH"]),
    )
    app.extensions["nids_random_forest_state"] = _load_model_state(
        Path(app.config["RANDOM_FOREST_MODEL_PATH"]),
        Path(app.config["LABEL_MAPPING_PATH"]),
    )
    if app.extensions["nids_model_state"] is None:
        app.logger.warning(
            "XGBoost model is unavailable. Train the multiclass model and provide "
            "its model and label mapping artifacts."
        )
    if app.extensions["nids_random_forest_state"] is None:
        app.logger.warning(
            "Random Forest model is unavailable. Provide its model artifact and "
            "the shared label mapping."
        )

    @app.get("/")
    def index() -> Any:
        return render_template("index.html")

    @app.get("/api/v1/health")
    def health() -> Any:
        xgboost_loaded = current_app.extensions["nids_model_state"] is not None
        random_forest_loaded = (
            current_app.extensions["nids_random_forest_state"] is not None
        )
        all_loaded = xgboost_loaded and random_forest_loaded
        return jsonify(
            {
                "status": "healthy" if all_loaded else "unavailable",
                "model_loaded": xgboost_loaded,
                "xgboost_loaded": xgboost_loaded,
                "random_forest_loaded": random_forest_loaded,
            }
        )

    @app.get("/api/v1/model-info")
    def model_info() -> Any:
        tables_dir = PROJECT_ROOT / "research" / "tables"
        try:
            final_metrics = pd.read_csv(
                tables_dir / "final_metrics.csv"
            ).replace({np.nan: None}).to_dict(orient="records")
            class_metrics = pd.read_csv(
                tables_dir / "class_wise_metrics.csv"
            ).replace({np.nan: None}).to_dict(orient="records")
        except (FileNotFoundError, pd.errors.EmptyDataError, pd.errors.ParserError) as exc:
            return jsonify({"error": f"Research metrics unavailable: {exc}"}), 404

        return jsonify(
            {
                "final_metrics": final_metrics,
                "class_wise_metrics": class_metrics,
            }
        )

    @app.get("/api/v1/shap-summary")
    def shap_summary() -> Any:
        image_path = PROJECT_ROOT / "research" / "figures" / "shap_summary.png"
        if not image_path.is_file():
            return jsonify({"error": "SHAP summary image is unavailable."}), 404
        return send_file(image_path, mimetype="image/png")

    @app.get("/api/v1/dataset-stats")
    def dataset_stats() -> Any:
        stats_path = PROJECT_ROOT / "research" / "tables" / "dataset_stats.json"
        try:
            with stats_path.open(encoding="utf-8") as stats_file:
                return jsonify(json.load(stats_file))
        except FileNotFoundError:
            return jsonify({"error": "Dataset statistics are unavailable."}), 404
        except json.JSONDecodeError:
            return jsonify({"error": "Dataset statistics contain invalid JSON."}), 500

    @app.get("/api/v1/dataset-info")
    def dataset_info() -> Any:
        metadata_path = PROJECT_ROOT / "research" / "tables" / "feature_metadata.json"
        try:
            with metadata_path.open(encoding="utf-8") as metadata_file:
                return jsonify(json.load(metadata_file))
        except FileNotFoundError:
            return jsonify({"error": "Feature metadata is unavailable."}), 404
        except json.JSONDecodeError:
            return jsonify({"error": "Feature metadata is invalid JSON."}), 500

    @app.post("/api/v1/analyze")
    def analyze() -> Any:
        model_type = request.form.get("model_type", "xgboost").strip().lower()
        model_keys = {
            "xgboost": ("nids_model_state", "XGBoost"),
            "random_forest": ("nids_random_forest_state", "Random Forest"),
        }
        if model_type not in model_keys:
            return jsonify({
                "error": "Invalid model_type. Use 'xgboost' or 'random_forest'."
            }), 400

        state_key, model_name = model_keys[model_type]
        state = current_app.extensions[state_key]
        if state is None:
            return jsonify({"error": f"The {model_name} model is not loaded."}), 503

        uploaded_file = request.files.get("file")
        if uploaded_file is None:
            return jsonify({"error": "Upload a CSV file using the 'file' field."}), 400
        if not uploaded_file.filename or Path(uploaded_file.filename).suffix.lower() != ".csv":
            return jsonify({"error": "Uploaded file must have a .csv extension."}), 400

        model = state["model"]
        expected_features = state["feature_names"]
        class_ids = state["classes"]
        id_to_label = state["id_to_label"]
        benign_class_id = state["benign_class_id"]
        counts: Counter[str] = Counter()
        top_flows: list[dict[str, Any]] = []
        total_rows = 0
        received_columns: list[str] | None = None

        try:
            chunks = pd.read_csv(
                uploaded_file.stream,
                chunksize=CSV_CHUNK_SIZE,
                low_memory=False,
            )
            for chunk in chunks:
                chunk.columns = chunk.columns.str.strip()
                if chunk.columns.duplicated().any():
                    duplicate_columns = chunk.columns[
                        chunk.columns.duplicated()
                    ].tolist()
                    raise InvalidCSVError(
                        f"CSV contains duplicate column names: {duplicate_columns}"
                    )
                if received_columns is None:
                    received_columns = [str(column) for column in chunk.columns]

                feature_chunk = chunk.drop(
                    columns=[
                        column
                        for column in (LABEL_COLUMN, *LEAKAGE_COLUMNS)
                        if column in chunk.columns
                    ]
                )
                missing_columns = sorted(
                    set(expected_features) - set(feature_chunk.columns)
                )
                extra_columns = sorted(
                    set(feature_chunk.columns) - set(expected_features)
                )
                if missing_columns or extra_columns:
                    details = []
                    if missing_columns:
                        details.append(f"missing columns: {missing_columns}")
                    if extra_columns:
                        details.append(f"unexpected columns: {extra_columns}")
                    raise InvalidCSVError(
                        "CSV feature columns do not match the model ("
                        + "; ".join(details)
                        + ")."
                    )

                feature_chunk = feature_chunk.loc[:, expected_features]
                non_numeric = feature_chunk.select_dtypes(
                    exclude=[np.number]
                ).columns.tolist()
                if non_numeric:
                    raise InvalidCSVError(
                        f"CSV features must be numeric; invalid columns: {non_numeric}"
                    )
                feature_chunk = feature_chunk.replace([np.inf, -np.inf], np.nan)

                transformed_features = model.named_steps["preprocessor"].transform(
                    feature_chunk
                )
                classifier = model.named_steps["classifier"]
                probabilities = classifier.predict_proba(transformed_features)
                if probabilities.shape != (len(chunk), len(class_ids)):
                    raise ValueError(
                        "The model returned probabilities with an unexpected shape."
                    )

                benign_index = class_ids.index(benign_class_id)
                suspicious_scores = 1.0 - probabilities[:, benign_index]
                predicted_class_indices = np.argmax(probabilities, axis=1)
                predictions = np.asarray(class_ids)[predicted_class_indices]
                predicted_labels = [
                    id_to_label[int(prediction)] for prediction in predictions
                ]
                counts.update(predicted_labels)

                chunk_flows = []
                for local_index, predicted_label in enumerate(predicted_labels):
                    chunk_flows.append(
                        {
                            "row_index": total_rows + local_index,
                            "predicted_label": predicted_label,
                            "confidence": float(
                                probabilities[
                                    local_index, predicted_class_indices[local_index]
                                ]
                            ),
                            "suspicious_score": float(
                                suspicious_scores[local_index]
                            ),
                            "destination_port": (
                                float(chunk.iloc[local_index]["Destination Port"])
                                if "Destination Port" in chunk.columns
                                and pd.notna(chunk.iloc[local_index]["Destination Port"])
                                else None
                            ),
                            "flow_duration": (
                                float(chunk.iloc[local_index]["Flow Duration"])
                                if "Flow Duration" in chunk.columns
                                and pd.notna(chunk.iloc[local_index]["Flow Duration"])
                                else None
                            ),
                        }
                    )
                top_flows.extend(chunk_flows)
                top_flows.sort(
                    key=lambda flow: flow["suspicious_score"],
                    reverse=True,
                )
                del top_flows[5:]
                total_rows += len(chunk)
        except InvalidCSVError as exc:
            return jsonify({"error": str(exc)}), 400
        except pd.errors.EmptyDataError:
            return jsonify({"error": "Uploaded CSV is empty or has no header."}), 400
        except pd.errors.ParserError as exc:
            return jsonify({"error": f"Could not parse uploaded CSV: {exc}"}), 400
        except UnicodeDecodeError:
            return jsonify({"error": "Uploaded CSV must be UTF-8 encoded."}), 400

        if total_rows == 0:
            return jsonify({"error": "Uploaded CSV contains no data rows."}), 400

        top_flows.sort(key=lambda flow: flow["suspicious_score"], reverse=True)
        ordered_counts = {
            id_to_label[class_id]: int(counts.get(id_to_label[class_id], 0))
            for class_id in class_ids
        }
        return jsonify(
            {
                "row_count": total_rows,
                "counts": ordered_counts,
                "top_suspicious_flows": top_flows[:5],
                "model_name": model_name,
                "processing": {
                    "columns_received": received_columns or [],
                    "features_used": expected_features,
                    "columns_excluded": [
                        column
                        for column in (LABEL_COLUMN, *sorted(LEAKAGE_COLUMNS))
                        if received_columns and column in received_columns
                    ],
                    "chunk_size": CSV_CHUNK_SIZE,
                },
                "logs": [
                    "Initialized inference engine.",
                    f"Parsed CSV successfully. Found {total_rows:,} rows.",
                    "Validated 77 features and handled missing values.",
                    f"Applied {model_name} predictions.",
                    "Calculated threat scores and top 5 suspicious flows.",
                ],
            }
        )

    @app.errorhandler(413)
    def request_too_large(_: Any) -> Any:
        return jsonify({"error": "Uploaded file exceeds the 256 MiB limit."}), 413

    return app
