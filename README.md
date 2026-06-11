# ML Model Monitoring with MLflow

End-to-end ML training, experiment tracking, and production drift monitoring pipeline built with MLflow, Scikit-learn, and SciPy. Uses a combined healthcare + credit risk dataset to simulate real-world enterprise ML workflows.

---

## Project Structure

```
1_mlflow_monitoring/
├── train_and_log.py       # Train multiple models, log metrics/params to MLflow
├── drift_monitor.py       # Production drift detection using KS test
├── requirements.txt
├── .gitignore
└── README.md
```

---

## Features

- Trains 3 models (Logistic Regression, Random Forest, Gradient Boosting) with full MLflow experiment tracking
- Logs accuracy, precision, recall, F1, ROC-AUC, and cross-validation scores per run
- Simulates 3 drift scenarios (none / mild / severe) using Kolmogorov-Smirnov test
- Generates drift reports as JSON artifacts per monitoring run
- Full MLflow UI for comparing runs, metrics, and artifacts

---

## Dataset

Synthetic dataset combining healthcare risk indicators and financial credit features:

| Feature | Description |
|---|---|
| age | Patient age |
| cholesterol | Cholesterol level (mg/dL) |
| blood_pressure | Systolic BP (mmHg) |
| glucose | Fasting glucose (mg/dL) |
| bmi | Body Mass Index |
| credit_score | FICO-style credit score |
| debt_ratio | Debt-to-income ratio |
| income_level | Annual income (USD) |
| loan_amount | Loan amount requested |
| high_risk | Target: 1 = high risk, 0 = low risk |

---

## Quickstart

```bash
# 1. Clone and install
git clone https://github.com/yourusername/ml-monitoring-mlflow.git
cd ml-monitoring-mlflow
pip install -r requirements.txt

# 2. Train models and log to MLflow
python train_and_log.py

# 3. Run drift monitoring
python drift_monitor.py

# 4. Launch MLflow UI
mlflow ui --backend-store-uri sqlite:///mlflow.db

# 5. Open browser
# http://localhost:5000
```

---

## MLflow Experiments

Two experiments are created:

**healthcare_credit_risk_monitoring** — model training runs
- Compare 3 algorithms side by side
- View all logged metrics and parameters
- Download trained model artifacts

**drift_monitoring** — production drift runs
- KS test results per feature
- Drift rate metric per scenario
- JSON drift report artifacts

---

## Key Concepts Demonstrated

- **Experiment tracking** — every training run logged with full reproducibility
- **Model registry** — models versioned and stored as MLflow artifacts
- **Drift detection** — KS test comparing reference vs production distributions
- **Alerting logic** — drift rate threshold triggers alert flag
- **Artifact management** — drift reports saved and linked to MLflow runs

---

## Tech Stack

- Python 3.10+
- MLflow 2.11
- Scikit-learn 1.4
- SciPy 1.12
- Pandas / NumPy
