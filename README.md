# Network Intrusion Detection System with Explainable AI

## Project Overview

This project implements an AI-based Network Intrusion Detection System (NIDS) for identifying benign and malicious network traffic. It uses the CIC-IDS2017 dataset to train multiclass machine-learning models that classify network flows into normal traffic or specific attack categories.

The system combines:

- Multiclass machine learning for network intrusion detection
- Random Forest and XGBoost model comparison
- Explainable AI using SHAP
- A Flask REST API
- A browser-based dashboard for CSV upload and analysis

## Project Objective

The objective is to develop a complete, explainable network intrusion detection system that:

- Detects normal and malicious network flows
- Compares Random Forest and XGBoost models
- Selects the best-performing model using macro F1 and accuracy
- Explains significant model decisions using SHAP
- Provides predictions through a Flask API and web dashboard

## Dataset

The project uses the CIC-IDS2017 network traffic dataset. The eight source CSV files are located in `MachineLearningCVE/`.

The training script creates a reproducible 500,000-row stratified sample using a random seed of `42`. Stratified sampling preserves the proportional representation of attack and benign classes while reducing memory and training requirements.

The original data contains more than 2.8 million usable labeled rows. The 500,000-row sample is divided into:

- 400,000 training rows
- 100,000 test rows

## Project Structure

- `MachineLearningCVE/` - source CIC-IDS2017 CSV files
- `backend/app/` - Flask application, API routes, dashboard template, and static files
- `ml/src/models/` - training and model-comparison code
- `ml/src/evaluation/` - SHAP and report-generation scripts
- `ml/artifacts/models/` - trained model and label mapping
- `mlruns/` - local MLflow experiment records
- `research/figures/` - SHAP visualisations
- `research/tables/` - final and class-wise research metrics
- `requirements.txt` - pinned Python dependencies

## Windows Setup

Open PowerShell in the project root and create and activate a virtual environment:

```powershell
py -m venv venv
Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass
.\venv\Scripts\Activate.ps1
```

Install all required Python packages with:

```powershell
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

## Train the Models

With the virtual environment activated, run:

```powershell
python .\ml\src\models\train_baseline.py
```

The script:

- Finds all eight CIC-IDS2017 CSV files in `MachineLearningCVE/`
- Creates the reproducible 500,000-row stratified sample
- Removes identity and leakage columns
- Converts infinite values to missing values
- Replaces missing numeric values using median imputation
- Standardizes the numeric features
- Trains Random Forest (E02) and XGBoost (E03)
- Saves the best model to `ml/artifacts/models/best_multiclass_model.pkl`
- Saves the class mapping to `ml/artifacts/models/label_encoder_mapping.json`

## Run the Flask Dashboard

With the virtual environment activated and model artifacts present, start Flask:

```powershell
python -m flask --app backend.app:create_app run --debug
```

Open the dashboard in a browser:

```text
http://127.0.0.1:5000
```

Upload a CIC-IDS2017 CSV file through the dashboard. The Flask API processes the file, predicts the traffic class for each flow, and displays the overall class counts and five highest-risk flows.

The health endpoint can be checked directly:

```powershell
curl.exe http://127.0.0.1:5000/api/v1/health
```

The Dataset Explorer reads real counts and sample rows from
`research/tables/dataset_stats.json`. Regenerate that file from the source CSVs
with:

```powershell
python .\ml\src\evaluation\generate_dataset_stats.py
```

The resulting data is available at `GET /api/v1/dataset-stats`. Traffic
analysis continues to default to XGBoost; submit `model_type=xgboost` or
`model_type=random_forest` with the CSV to select an inference model.

## Research Results

The final model and evaluation results are stored in:

- `research/tables/final_metrics.csv` - comparison of final model metrics
- `research/tables/class_wise_metrics.csv` - precision, recall, F1, and support by class
- `ml/artifacts/models/best_multiclass_model.pkl` - final XGBoost model
- `ml/artifacts/models/label_encoder_mapping.json` - mapping between class names and numeric IDs

The two main SHAP visualisations are stored in:

- `research/figures/shap_summary.png`
- `research/figures/shap_force_plot.png`

Additional SHAP explanations may be generated with:

```powershell
python .\ml\src\evaluation\generate_shap.py
```

The generated plots should be saved at 300 DPI for use in a university report.

## MLflow Experiment Tracking

Training results are recorded in the local MLflow store. To view the experiment dashboard without conflicting with Flask, run:

```powershell
mlflow ui --port 5001
```

Then open:

```text
http://127.0.0.1:5001
```

## Model Output and Explainability

The final XGBoost model processes network-flow features and calculates a probability for every known traffic class. SHAP measures the effect of each feature on a specific prediction and identifies which features increased or decreased the predicted probability.

Model artifacts are generated using the project environment and should only be loaded from trusted sources.
"# NIDS" 
