# Student Performance Predictor Using Machine Learning

Web-based ML project that predicts student final GPA, percentage, grade, and pass/fail using K-Nearest Neighbors.

## Quick Start

**Windows:** Double-click `start.bat`

**Manual:**
```bash
pip install -r requirements.txt
python train_model.py
streamlit run app.py
```

Open: http://localhost:8501

## Project Structure

```
student-performance-predictor/
├── app.py                              # Streamlit web app
├── train_model.py                      # Train KNN models
├── student_data.csv                    # Dataset (500 records)
├── student_performance_predictor.ipynb # Jupyter notebook
├── start.dat                           # Startup instructions
├── start.bat                           # One-click Windows launcher
├── requirements.txt
├── PROJECT_REPORT.md                   # Final report
├── data/generate_dataset.py
├── src/preprocessing.py
├── src/predictor.py
└── models/                             # Saved models (after training)
```

## Dataset

**Included:** `student_data.csv` (500 student records)

**External Kaggle dataset (optional):**
- https://www.kaggle.com/datasets/mahmoudelhemaly/students-grading-dataset

## ML Approach

- **KNN Regression:** Final GPA, Final Percentage
- **KNN Classification:** Grade, Pass/Fail
- **Metrics:** MAE, MSE, R², Accuracy, Confusion Matrix

## Example Input

| Attendance | Previous GPA | Quiz | Assignment |
|------------|--------------|------|------------|
| 85%        | 3.4          | 78   | 82         |

## Technology Stack

Python, NumPy, Pandas, Matplotlib, Scikit-Learn, Streamlit
