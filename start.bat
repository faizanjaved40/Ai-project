@echo off
title Student Performance Predictor
cd /d "%~dp0"
echo ============================================
echo  Student Performance Predictor - Starting
echo ============================================
echo.
echo [1/3] Installing dependencies...
pip install -r requirements.txt
if errorlevel 1 (
    echo Failed to install dependencies.
    pause
    exit /b 1
)
echo.
echo [2/3] Training KNN models...
python train_model.py
if errorlevel 1 (
    echo Failed to train models.
    pause
    exit /b 1
)
echo.
echo [3/3] Starting web application...
echo Open browser at: http://localhost:8501
echo.
python -m streamlit run app.py --server.port 8501
pause
