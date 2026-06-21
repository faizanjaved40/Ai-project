"""Train KNN regression and classification models."""

from __future__ import annotations

import json
from pathlib import Path

import joblib
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    mean_absolute_error,
    mean_squared_error,
    r2_score,
)
from sklearn.neighbors import KNeighborsClassifier, KNeighborsRegressor

from data.generate_dataset import generate_student_data
from src.preprocessing import load_dataset, scale_features, split_data

ROOT = Path(__file__).resolve().parent
DATA_PATH = ROOT / "student_data.csv"
MODELS_DIR = ROOT / "models"
METRICS_PATH = MODELS_DIR / "metrics.json"


def ensure_dataset() -> pd.DataFrame:
    if not DATA_PATH.exists():
        df = generate_student_data()
        df.to_csv(DATA_PATH, index=False)
    return load_dataset(DATA_PATH)


def train_models(k_neighbors: int = 5):
    df = ensure_dataset()
    (
        x_train,
        x_test,
        y_gpa_train,
        y_gpa_test,
        y_pct_train,
        y_pct_test,
        y_grade_train,
        y_grade_test,
        y_pass_train,
        y_pass_test,
    ) = split_data(df)

    x_train_scaled, x_test_scaled, scaler = scale_features(x_train, x_test)

    gpa_model = KNeighborsRegressor(n_neighbors=k_neighbors)
    pct_model = KNeighborsRegressor(n_neighbors=k_neighbors)
    grade_model = KNeighborsClassifier(n_neighbors=k_neighbors)
    pass_model = KNeighborsClassifier(n_neighbors=k_neighbors)

    gpa_model.fit(x_train_scaled, y_gpa_train)
    pct_model.fit(x_train_scaled, y_pct_train)
    grade_model.fit(x_train_scaled, y_grade_train)
    pass_model.fit(x_train_scaled, y_pass_train)

    gpa_pred = gpa_model.predict(x_test_scaled)
    pct_pred = pct_model.predict(x_test_scaled)
    grade_pred = grade_model.predict(x_test_scaled)
    pass_pred = pass_model.predict(x_test_scaled)

    metrics = {
        "regression": {
            "final_gpa": {
                "mae": round(mean_absolute_error(y_gpa_test, gpa_pred), 4),
                "mse": round(mean_squared_error(y_gpa_test, gpa_pred), 4),
                "r2": round(r2_score(y_gpa_test, gpa_pred), 4),
            },
            "final_percentage": {
                "mae": round(mean_absolute_error(y_pct_test, pct_pred), 4),
                "mse": round(mean_squared_error(y_pct_test, pct_pred), 4),
                "r2": round(r2_score(y_pct_test, pct_pred), 4),
            },
        },
        "classification": {
            "grade": {
                "accuracy": round(accuracy_score(y_grade_test, grade_pred), 4),
                "report": classification_report(y_grade_test, grade_pred, output_dict=True),
                "confusion_matrix": confusion_matrix(y_grade_test, grade_pred).tolist(),
            },
            "pass_fail": {
                "accuracy": round(accuracy_score(y_pass_test, pass_pred), 4),
                "report": classification_report(y_pass_test, pass_pred, output_dict=True),
                "confusion_matrix": confusion_matrix(y_pass_test, pass_pred).tolist(),
            },
        },
        "training_samples": len(x_train),
        "testing_samples": len(x_test),
        "k_neighbors": k_neighbors,
    }

    MODELS_DIR.mkdir(exist_ok=True)
    joblib.dump(scaler, MODELS_DIR / "scaler.joblib")
    joblib.dump(gpa_model, MODELS_DIR / "knn_gpa_regressor.joblib")
    joblib.dump(pct_model, MODELS_DIR / "knn_pct_regressor.joblib")
    joblib.dump(grade_model, MODELS_DIR / "knn_grade_classifier.joblib")
    joblib.dump(pass_model, MODELS_DIR / "knn_pass_classifier.joblib")

    with open(METRICS_PATH, "w", encoding="utf-8") as f:
        json.dump(metrics, f, indent=2)

    print("Models saved to:", MODELS_DIR)
    print("GPA R2:", metrics["regression"]["final_gpa"]["r2"])
    print("Percentage R2:", metrics["regression"]["final_percentage"]["r2"])
    print("Grade Accuracy:", metrics["classification"]["grade"]["accuracy"])
    print("Pass/Fail Accuracy:", metrics["classification"]["pass_fail"]["accuracy"])
    return metrics


if __name__ == "__main__":
    train_models()
