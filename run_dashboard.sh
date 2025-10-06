#!/bin/bash

# Fraud Detection Dashboard Launcher
# Quick start script for launching the Streamlit dashboard

echo "=========================================="
echo "  Fraud Detection Dashboard Launcher"
echo "=========================================="
echo ""

# Check if virtual environment exists
if [ ! -d ".venv" ]; then
    echo "⚠️  Virtual environment not found. Creating one..."
    python3 -m venv .venv
    echo "✓ Virtual environment created"
fi

# Activate virtual environment
echo "Activating virtual environment..."
source .venv/bin/activate

# Check if dependencies are installed
echo "Checking dependencies..."
python3 -c "import streamlit" 2>/dev/null
if [ $? -ne 0 ]; then
    echo "⚠️  Dependencies not installed. Installing now..."
    pip install -r requirements.txt
    echo "✓ Dependencies installed"
else
    echo "✓ Dependencies already installed"
fi

# Check if required data files exist
echo ""
echo "Checking required files..."

if [ ! -f "models/random_forest_tuned.pkl" ]; then
    echo "⚠️  Trained model not found. Please run Stage 4 first:"
    echo "   python run_stage4.py"
    echo ""
    read -p "Continue anyway? (y/n) " -n 1 -r
    echo ""
    if [[ ! $REPLY =~ ^[Yy]$ ]]; then
        exit 1
    fi
else
    echo "✓ Trained model found"
fi

if [ ! -f "reports/stage5_streaming_predictions.csv" ]; then
    echo "⚠️  Streaming data not found. Dashboard will use synthetic data."
    echo "   For real data, run Stage 5 first:"
    echo "   python run_stage5.py"
else
    echo "✓ Streaming data found"
fi

echo ""
echo "=========================================="
echo "  Starting Dashboard..."
echo "=========================================="
echo ""
echo "Dashboard will open at: http://localhost:8501"
echo ""
echo "Press Ctrl+C to stop the dashboard"
echo ""

# Launch Streamlit dashboard
streamlit run fraud_dashboard.py --server.port=8501 --server.headless=true
