@echo off
REM Fraud Detection Dashboard Launcher (Windows)
REM Quick start script for launching the Streamlit dashboard

echo ==========================================
echo   Fraud Detection Dashboard Launcher
echo ==========================================
echo.

REM Check if virtual environment exists
if not exist ".venv" (
    echo Warning: Virtual environment not found. Creating one...
    python -m venv .venv
    echo Virtual environment created
)

REM Activate virtual environment
echo Activating virtual environment...
call .venv\Scripts\activate.bat

REM Check if dependencies are installed
echo Checking dependencies...
python -c "import streamlit" 2>nul
if errorlevel 1 (
    echo Warning: Dependencies not installed. Installing now...
    pip install -r requirements.txt
    echo Dependencies installed
) else (
    echo Dependencies already installed
)

REM Check if required data files exist
echo.
echo Checking required files...

if not exist "models\random_forest_tuned.pkl" (
    echo Warning: Trained model not found. Please run Stage 4 first:
    echo    python run_stage4.py
    echo.
    set /p continue="Continue anyway? (y/n): "
    if /i not "%continue%"=="y" exit /b 1
) else (
    echo Trained model found
)

if not exist "reports\stage5_streaming_predictions.csv" (
    echo Warning: Streaming data not found. Dashboard will use synthetic data.
    echo    For real data, run Stage 5 first:
    echo    python run_stage5.py
) else (
    echo Streaming data found
)

echo.
echo ==========================================
echo   Starting Dashboard...
echo ==========================================
echo.
echo Dashboard will open at: http://localhost:8501
echo.
echo Press Ctrl+C to stop the dashboard
echo.

REM Launch Streamlit dashboard
streamlit run fraud_dashboard.py --server.port=8501 --server.headless=true
