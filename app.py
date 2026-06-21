"""Streamlit web application for Student Performance Predictor."""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
import streamlit as st

from src.predictor import StudentPerformancePredictor

ROOT = Path(__file__).resolve().parent
METRICS_PATH = ROOT / "models" / "metrics.json"


st.set_page_config(
    page_title="Student Performance Predictor",
    page_icon="🎓",
    layout="wide",
)

st.title("🎓 Student Performance Predictor")
st.markdown(
    "Predict **Final GPA**, **Percentage**, **Grade**, and **Pass/Fail** using "
    "K-Nearest Neighbors (KNN) Machine Learning."
)

if not (ROOT / "models" / "scaler.joblib").exists():
    st.error("Models not found. Run `python train_model.py` first or use start.bat / start.dat.")
    st.stop()

predictor = StudentPerformancePredictor(ROOT / "models")

with st.sidebar:
    st.header("Student Input")
    attendance = st.slider("Attendance (%)", 0.0, 100.0, 85.0, 1.0)
    previous_gpa = st.slider("Previous GPA (0-4.0)", 0.0, 4.0, 3.4, 0.1)
    quiz_marks = st.slider("Quiz Marks", 0.0, 100.0, 78.0, 1.0)
    assignment_marks = st.slider("Assignment Marks", 0.0, 100.0, 82.0, 1.0)
    predict_btn = st.button("Predict Performance", type="primary", use_container_width=True)

col1, col2 = st.columns([1, 1.2])

with col1:
    st.subheader("Input Summary")
    input_df = pd.DataFrame(
        {
            "Metric": ["Attendance", "Previous GPA", "Quiz Marks", "Assignment Marks"],
            "Value": [f"{attendance}%", f"{previous_gpa}", f"{quiz_marks}", f"{assignment_marks}"],
        }
    )
    st.dataframe(input_df, hide_index=True, use_container_width=True)

if predict_btn:
    result = predictor.predict(attendance, previous_gpa, quiz_marks, assignment_marks)

    with col2:
        st.subheader("Predicted Results")
        m1, m2, m3, m4 = st.columns(4)
        m1.metric("Final GPA", f"{result['predicted_gpa']}")
        m2.metric("Final %", f"{result['predicted_percentage']}%")
        m3.metric("Grade", result["predicted_grade"])
        status_color = "normal" if result["pass_fail"] == "Pass" else "inverse"
        m4.metric("Status", result["pass_fail"], delta_color=status_color)

    st.subheader("Performance Comparison Graph")

    labels = ["Attendance", "Quiz", "Assignment", "Final Score"]
    values = [
        attendance,
        quiz_marks,
        assignment_marks,
        result["predicted_percentage"],
    ]
    colors = ["#3498db", "#2ecc71", "#9b59b6", "#e74c3c"]

    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))

    axes[0].barh(labels, values, color=colors)
    axes[0].set_xlim(0, 100)
    axes[0].set_xlabel("Score (%)")
    axes[0].set_title("Input vs Predicted Final Score")
    for i, v in enumerate(values):
        axes[0].text(v + 1, i, f"{v:.1f}%", va="center")

    gpa_values = [previous_gpa, result["predicted_gpa"]]
    gpa_labels = ["Previous GPA", "Predicted GPA"]
    axes[1].bar(gpa_labels, gpa_values, color=["#f39c12", "#1abc9c"])
    axes[1].set_ylim(0, 4.2)
    axes[1].set_ylabel("GPA")
    axes[1].set_title("GPA Prediction")
    for i, v in enumerate(gpa_values):
        axes[1].text(i, v + 0.05, f"{v:.2f}", ha="center")

    plt.tight_layout()
    st.pyplot(fig)
    plt.close(fig)

    st.subheader("Performance Trend")
    trend_df = pd.DataFrame(
        {
            "Stage": ["Previous GPA (scaled)", "Quiz", "Assignment", "Predicted Final"],
            "Score": [
                previous_gpa / 4.0 * 100,
                quiz_marks,
                assignment_marks,
                result["predicted_percentage"],
            ],
        }
    )
    st.line_chart(trend_df.set_index("Stage"))

else:
    with col2:
        st.info("Adjust student inputs in the sidebar and click **Predict Performance**.")

st.divider()
st.subheader("Model Evaluation Metrics")
if METRICS_PATH.exists():
    metrics = json.loads(METRICS_PATH.read_text(encoding="utf-8"))
    r1, r2, r3, r4 = st.columns(4)
    r1.metric("GPA R²", metrics["regression"]["final_gpa"]["r2"])
    r2.metric("Percentage R²", metrics["regression"]["final_percentage"]["r2"])
    r3.metric("Grade Accuracy", metrics["classification"]["grade"]["accuracy"])
    r4.metric("Pass/Fail Accuracy", metrics["classification"]["pass_fail"]["accuracy"])
else:
    st.warning("Metrics file not found. Retrain the model.")

with st.expander("View Sample Dataset"):
    sample_path = ROOT / "student_data.csv"
    if sample_path.exists():
        st.dataframe(pd.read_csv(sample_path).head(20), use_container_width=True)
    else:
        st.write("Dataset file not found.")

st.caption("Student Performance Predictor | KNN Regression + Classification | Course Project")
