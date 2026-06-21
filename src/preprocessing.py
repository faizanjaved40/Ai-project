"""Data preprocessing utilities."""

from __future__ import annotations

import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

FEATURE_COLUMNS = [
    "Attendance",
    "Previous_GPA",
    "Quiz_Marks",
    "Assignment_Marks",
]


def load_dataset(path: str) -> pd.DataFrame:
    return pd.read_csv(path)


def prepare_features(df: pd.DataFrame) -> pd.DataFrame:
    missing = [col for col in FEATURE_COLUMNS if col not in df.columns]
    if missing:
        raise ValueError(f"Missing columns: {missing}")
    return df[FEATURE_COLUMNS].copy()


def split_data(
    df: pd.DataFrame,
    test_size: float = 0.2,
    random_state: int = 42,
):
    x = prepare_features(df)
    y_gpa = df["Final_GPA"]
    y_pct = df["Final_Percentage"]
    y_grade = df["Grade"]
    y_pass = df["Pass_Fail"]

    return train_test_split(
        x,
        y_gpa,
        y_pct,
        y_grade,
        y_pass,
        test_size=test_size,
        random_state=random_state,
    )


def scale_features(x_train, x_test):
    scaler = StandardScaler()
    x_train_scaled = scaler.fit_transform(x_train)
    x_test_scaled = scaler.transform(x_test)
    return x_train_scaled, x_test_scaled, scaler
