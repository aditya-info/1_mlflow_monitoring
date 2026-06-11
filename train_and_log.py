"""
ML Model Training & Monitoring with MLflow
Dataset: UCI Heart Disease + Financial Credit Risk (combined)
"""

import mlflow
import mlflow.sklearn
import pandas as pd
import numpy as np
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score,
    f1_score, roc_auc_score, confusion_matrix
)
from sklearn.datasets import make_classification
import warnings
warnings.filterwarnings("ignore")

MLFLOW_TRACKING_URI = "sqlite:///mlflow.db"
EXPERIMENT_NAME = "healthcare_credit_risk_monitoring"


def generate_dataset():
    """
    Simulate a combined healthcare + credit risk dataset.
    Features: age, cholesterol, blood_pressure, glucose, bmi,
              credit_score, debt_ratio, income_level, loan_amount
    Target: high_risk (1) or low_risk (0)
    """
    np.random.seed(42)
    n_samples = 2000

    age = np.random.normal(55, 15, n_samples).clip(20, 90)
    cholesterol = np.random.normal(200, 40, n_samples).clip(100, 400)
    blood_pressure = np.random.normal(120, 20, n_samples).clip(70, 200)
    glucose = np.random.normal(100, 25, n_samples).clip(60, 300)
    bmi = np.random.normal(27, 5, n_samples).clip(15, 50)
    credit_score = np.random.normal(650, 100, n_samples).clip(300, 850)
    debt_ratio = np.random.uniform(0.1, 0.9, n_samples)
    income_level = np.random.normal(60000, 25000, n_samples).clip(15000, 200000)
    loan_amount = np.random.normal(15000, 8000, n_samples).clip(1000, 50000)

    # Risk score logic
    risk_score = (
        (age > 60).astype(int) * 0.2 +
        (cholesterol > 240).astype(int) * 0.15 +
        (blood_pressure > 140).astype(int) * 0.15 +
        (glucose > 126).astype(int) * 0.1 +
        (bmi > 30).astype(int) * 0.1 +
        (credit_score < 600).astype(int) * 0.15 +
        (debt_ratio > 0.5).astype(int) * 0.1 +
        np.random.uniform(0, 0.15, n_samples)
    )
    target = (risk_score > 0.4).astype(int)

    df = pd.DataFrame({
        "age": age.round(1),
        "cholesterol": cholesterol.round(1),
        "blood_pressure": blood_pressure.round(1),
        "glucose": glucose.round(1),
        "bmi": bmi.round(2),
        "credit_score": credit_score.round(0),
        "debt_ratio": debt_ratio.round(3),
        "income_level": income_level.round(0),
        "loan_amount": loan_amount.round(0),
        "high_risk": target
    })
    return df


def compute_drift(reference_data, current_data, feature_cols):
    """Simple statistical drift detection using mean shift."""
    drift_report = {}
    for col in feature_cols:
        ref_mean = reference_data[col].mean()
        cur_mean = current_data[col].mean()
        ref_std = reference_data[col].std()
        drift_pct = abs(cur_mean - ref_mean) / (ref_std + 1e-9)
        drift_report[col] = {
            "reference_mean": round(ref_mean, 4),
            "current_mean": round(cur_mean, 4),
            "drift_score": round(drift_pct, 4),
            "drifted": drift_pct > 0.5
        }
    return drift_report


def train_model(model, model_name, X_train, X_test, y_train, y_test, params):
    """Train a model and log everything to MLflow."""
    mlflow.set_tracking_uri(MLFLOW_TRACKING_URI)
    mlflow.set_experiment(EXPERIMENT_NAME)

    with mlflow.start_run(run_name=model_name):
        # Log parameters
        mlflow.log_params(params)
        mlflow.log_param("model_type", model_name)
        mlflow.log_param("train_size", len(X_train))
        mlflow.log_param("test_size", len(X_test))
        mlflow.log_param("n_features", X_train.shape[1])

        # Train
        model.fit(X_train, y_train)
        y_pred = model.predict(X_test)
        y_prob = model.predict_proba(X_test)[:, 1]

        # Metrics
        acc = accuracy_score(y_test, y_pred)
        prec = precision_score(y_test, y_pred)
        rec = recall_score(y_test, y_pred)
        f1 = f1_score(y_test, y_pred)
        auc = roc_auc_score(y_test, y_prob)
        cv_scores = cross_val_score(model, X_train, y_train, cv=5, scoring="roc_auc")

        mlflow.log_metric("accuracy", round(acc, 4))
        mlflow.log_metric("precision", round(prec, 4))
        mlflow.log_metric("recall", round(rec, 4))
        mlflow.log_metric("f1_score", round(f1, 4))
        mlflow.log_metric("roc_auc", round(auc, 4))
        mlflow.log_metric("cv_auc_mean", round(cv_scores.mean(), 4))
        mlflow.log_metric("cv_auc_std", round(cv_scores.std(), 4))

        # Drift simulation
        ref_data = pd.DataFrame(X_train, columns=[f"f{i}" for i in range(X_train.shape[1])])
        cur_data = pd.DataFrame(X_test, columns=[f"f{i}" for i in range(X_test.shape[1])])
        drift = compute_drift(ref_data, cur_data, ref_data.columns.tolist())
        drifted_features = sum(1 for v in drift.values() if v["drifted"])
        mlflow.log_metric("drifted_features_count", drifted_features)

        # Log model
        mlflow.sklearn.log_model(model, "model")

        print(f"\n{'='*50}")
        print(f"Model: {model_name}")
        print(f"  Accuracy : {acc:.4f}")
        print(f"  Precision: {prec:.4f}")
        print(f"  Recall   : {rec:.4f}")
        print(f"  F1 Score : {f1:.4f}")
        print(f"  ROC-AUC  : {auc:.4f}")
        print(f"  CV AUC   : {cv_scores.mean():.4f} ± {cv_scores.std():.4f}")
        print(f"  Drifted Features: {drifted_features}")

        return mlflow.active_run().info.run_id


def main():
    print("Generating dataset...")
    df = generate_dataset()
    df.to_csv("data/dataset.csv", index=False)
    print(f"Dataset: {df.shape[0]} rows, {df.shape[1]} columns")
    print(f"Class balance: {df['high_risk'].value_counts().to_dict()}")

    feature_cols = [c for c in df.columns if c != "high_risk"]
    X = df[feature_cols].values
    y = df["high_risk"].values

    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)

    X_train, X_test, y_train, y_test = train_test_split(
        X_scaled, y, test_size=0.2, random_state=42, stratify=y
    )

    models = [
        (
            LogisticRegression(max_iter=1000, random_state=42),
            "LogisticRegression",
            {"C": 1.0, "solver": "lbfgs", "max_iter": 1000}
        ),
        (
            RandomForestClassifier(n_estimators=100, max_depth=8, random_state=42),
            "RandomForest",
            {"n_estimators": 100, "max_depth": 8, "min_samples_split": 2}
        ),
        (
            GradientBoostingClassifier(n_estimators=100, learning_rate=0.1, random_state=42),
            "GradientBoosting",
            {"n_estimators": 100, "learning_rate": 0.1, "max_depth": 3}
        ),
    ]

    run_ids = []
    for model, name, params in models:
        run_id = train_model(model, name, X_train, X_test, y_train, y_test, params)
        run_ids.append((name, run_id))

    print("\n\nAll runs logged to MLflow.")
    print("Run: mlflow ui --backend-store-uri sqlite:///mlflow.db")
    print("Open: http://localhost:5000")


if __name__ == "__main__":
    import os
    os.makedirs("data", exist_ok=True)
    main()
