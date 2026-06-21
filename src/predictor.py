"""Load saved models and run predictions."""

from __future__ import annotations

from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from src.preprocessing import FEATURE_COLUMNS


class StudentPerformancePredictor:
    def __init__(self, models_dir: str | Path = "models"):
        self.models_dir = Path(models_dir)
        self.scaler = joblib.load(self.models_dir / "scaler.joblib")
        self.gpa_model = joblib.load(self.models_dir / "knn_gpa_regressor.joblib")
        self.pct_model = joblib.load(self.models_dir / "knn_pct_regressor.joblib")
        self.grade_model = joblib.load(self.models_dir / "knn_grade_classifier.joblib")
        self.pass_model = joblib.load(self.models_dir / "knn_pass_classifier.joblib")

    def predict(self, attendance: float, previous_gpa: float, quiz: float, assignment: float) -> dict:
        row = pd.DataFrame(
            [
                {
                    "Attendance": attendance,
                    "Previous_GPA": previous_gpa,
                    "Quiz_Marks": quiz,
                    "Assignment_Marks": assignment,
                }
            ]
        )
        scaled = self.scaler.transform(row[FEATURE_COLUMNS])

        pred_gpa = float(np.clip(self.gpa_model.predict(scaled)[0], 0, 4.0))
        pred_pct = float(np.clip(self.pct_model.predict(scaled)[0], 0, 100))
        pred_grade = str(self.grade_model.predict(scaled)[0])
        pred_pass = str(self.pass_model.predict(scaled)[0])

        return {
            "attendance": attendance,
            "previous_gpa": previous_gpa,
            "quiz_marks": quiz,
            "assignment_marks": assignment,
            "predicted_gpa": round(pred_gpa, 2),
            "predicted_percentage": round(pred_pct, 1),
            "predicted_grade": pred_grade,
            "pass_fail": pred_pass,
        }
