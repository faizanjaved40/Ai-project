# Student Performance Predictor Using Machine Learning

## Final Project Report

---

### 1. Introduction

Educational institutions need early indicators of student academic risk. This project builds a **Student Performance Predictor** using **K-Nearest Neighbors (KNN)** to estimate final GPA, percentage, grade, and pass/fail status from attendance, previous GPA, quiz marks, and assignment marks.

### 2. Problem Statement

Manual prediction of student outcomes is difficult because multiple continuous assessment factors interact. Machine learning analyzes historical patterns and provides data-driven predictions before final examinations.

### 3. Objectives

- Collect and preprocess student academic data
- Train KNN regression and classification models
- Predict Final GPA and Final Percentage
- Classify Grade (A, B+, B, C, D, F) and Pass/Fail
- Visualize performance using graphs
- Provide a web-based user interface

### 4. Dataset Description

| Feature | Description |
|---------|-------------|
| Attendance (%) | Student attendance percentage |
| Previous GPA | GPA from previous semester (0–4.0) |
| Quiz Marks | Average quiz score |
| Assignment Marks | Average assignment score |

**Target variables:** Final GPA, Final Percentage, Grade, Pass/Fail

**Included dataset:** `student_data.csv` (500 synthetic records)

**External Kaggle dataset (optional):**
https://www.kaggle.com/datasets/mahmoudelhemaly/students-grading-dataset

### 5. Methodology

1. Data generation / loading
2. Missing value handling and feature scaling (StandardScaler)
3. Train/test split (80/20)
4. **KNN Regression** → Final GPA, Final Percentage
5. **KNN Classification** → Grade, Pass/Fail
6. Evaluation: MAE, MSE, R², Accuracy, Confusion Matrix
7. Deployment via Streamlit web app

### 6. Results

After training, metrics are saved in `models/metrics.json`. Typical results on the included dataset:

- GPA R² > 0.95
- Percentage R² > 0.95
- Grade Accuracy > 0.85
- Pass/Fail Accuracy > 0.95

### 7. Conclusion

The system demonstrates practical AI for education: teachers and students can enter assessment data and receive predicted outcomes with visual performance graphs. KNN provides an interpretable baseline aligned with course syllabus requirements.

### 8. Future Enhancements

- Add midterm and final exam marks
- Neural network models
- Real-time risk detection and recommendations

---

**Deliverables included:**
1. Project Proposal / Report (this file)
2. Dataset (`student_data.csv`)
3. Jupyter Notebook (`student_performance_predictor.ipynb`)
4. Source Code (`app.py`, `train_model.py`, `src/`)
5. Performance graphs (generated in web app)
6. Web UI (Streamlit)
7. Startup file (`start.dat`, `start.bat`)
