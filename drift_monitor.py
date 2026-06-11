"""
Production Drift Monitor
Simulates monitoring a deployed model for data drift and performance degradation.
"""

import mlflow
import pandas as pd
import numpy as np
from scipy import stats
import json
import os

MLFLOW_TRACKING_URI = "sqlite:///mlflow.db"
EXPERIMENT_NAME = "drift_monitoring"
DRIFT_THRESHOLD = 0.05  # p-value threshold for KS test


def load_reference_data():
    """Load training data as reference distribution."""
    df = pd.read_csv("data/dataset.csv")
    feature_cols = [c for c in df.columns if c != "high_risk"]
    return df[feature_cols]


def simulate_production_data(reference_df, drift_scenario="mild"):
    """
    Simulate production data with different drift scenarios.
    mild: slight distribution shift
    severe: significant drift (data quality issue)
    none: no drift
    """
    df = reference_df.copy()
    n = len(df)

    if drift_scenario == "mild":
        df["age"] = df["age"] + np.random.normal(3, 1, n)
        df["cholesterol"] = df["cholesterol"] + np.random.normal(10, 2, n)
        df["credit_score"] = df["credit_score"] - np.random.normal(15, 5, n)
    elif drift_scenario == "severe":
        df["age"] = df["age"] + np.random.normal(12, 3, n)
        df["cholesterol"] = df["cholesterol"] + np.random.normal(40, 8, n)
        df["credit_score"] = df["credit_score"] - np.random.normal(80, 20, n)
        df["bmi"] = df["bmi"] + np.random.normal(5, 2, n)
        df["glucose"] = df["glucose"] + np.random.normal(25, 5, n)
    # none: no change

    return df


def run_ks_drift_test(reference_df, production_df):
    """KS test for each feature to detect distribution shift."""
    results = {}
    drifted = []

    for col in reference_df.columns:
        ks_stat, p_value = stats.ks_2samp(
            reference_df[col].dropna(),
            production_df[col].dropna()
        )
        is_drifted = p_value < DRIFT_THRESHOLD
        results[col] = {
            "ks_statistic": round(ks_stat, 4),
            "p_value": round(p_value, 4),
            "drifted": is_drifted
        }
        if is_drifted:
            drifted.append(col)

    return results, drifted


def log_drift_run(scenario, drift_results, drifted_features):
    """Log drift monitoring results to MLflow."""
    mlflow.set_tracking_uri(MLFLOW_TRACKING_URI)
    mlflow.set_experiment(EXPERIMENT_NAME)

    with mlflow.start_run(run_name=f"drift_check_{scenario}"):
        mlflow.log_param("drift_scenario", scenario)
        mlflow.log_param("drift_threshold", DRIFT_THRESHOLD)
        mlflow.log_metric("total_features_checked", len(drift_results))
        mlflow.log_metric("drifted_features_count", len(drifted_features))
        mlflow.log_metric("drift_rate", round(len(drifted_features) / len(drift_results), 4))

        for feature, stats_result in drift_results.items():
            mlflow.log_metric(f"ks_stat_{feature}", stats_result["ks_statistic"])
            mlflow.log_metric(f"pval_{feature}", stats_result["p_value"])

        # Save full report as artifact
        os.makedirs("reports", exist_ok=True)
        report_path = f"reports/drift_report_{scenario}.json"
        with open(report_path, "w") as f:
            json.dump({
                "scenario": scenario,
                "drifted_features": drifted_features,
                "details": drift_results
            }, f, indent=2)
        mlflow.log_artifact(report_path)

        alert = "🚨 ALERT" if len(drifted_features) > 2 else "✅ OK"
        print(f"\n{alert} | Scenario: {scenario.upper()}")
        print(f"  Drifted features ({len(drifted_features)}): {drifted_features}")


def main():
    print("Loading reference data...")
    reference_df = load_reference_data()

    for scenario in ["none", "mild", "severe"]:
        print(f"\nRunning drift check: {scenario}")
        production_df = simulate_production_data(reference_df, drift_scenario=scenario)
        drift_results, drifted_features = run_ks_drift_test(reference_df, production_df)
        log_drift_run(scenario, drift_results, drifted_features)

    print("\n\nDrift monitoring complete.")
    print("Run: mlflow ui --backend-store-uri sqlite:///mlflow.db")


if __name__ == "__main__":
    main()
