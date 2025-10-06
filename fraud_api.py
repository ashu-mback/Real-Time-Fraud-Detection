"""
FastAPI Application for Real-Time Fraud Detection
Provides REST API endpoints for fraud prediction with <200ms latency
"""

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field
from typing import List, Dict, Optional
import pickle
import numpy as np
import pandas as pd
from datetime import datetime
import time

# ============================================================================
# LOAD MODEL & PREPROCESSING ARTIFACTS
# ============================================================================

print("Loading model and preprocessing artifacts...")
with open('models/random_forest_tuned.pkl', 'rb') as f:
    model = pickle.load(f)

with open('models/encoders.pkl', 'rb') as f:
    encoders = pickle.load(f)

with open('models/feature_names.pkl', 'rb') as f:
    feature_names = pickle.load(f)

print(f"✓ Model loaded: {type(model).__name__}")
print(f"✓ Features: {len(feature_names)}")

# Optimal threshold from Stage 4
OPTIMAL_THRESHOLD = 0.44

# ============================================================================
# PYDANTIC MODELS
# ============================================================================

class Transaction(BaseModel):
    """Transaction input model"""
    transactionAmount: float = Field(..., description="Transaction amount in USD", example=150.50)
    merchantCategory: str = Field(..., description="Merchant category", example="Retail")
    deviceType: str = Field(..., description="Device type", example="Mobile")
    paymentMethod: str = Field(..., description="Payment method", example="CreditCard")
    transactionVelocity: int = Field(..., description="Recent transaction count", example=5)
    isInternational: int = Field(..., description="Is international transaction (0/1)", example=0)
    previousChargebackHistory: int = Field(..., description="Previous chargeback count", example=0)
    country: str = Field(..., description="Transaction country", example="USA")
    transaction_hour: int = Field(..., description="Hour of transaction (0-23)", example=14)
    transaction_day: int = Field(..., description="Day of month (1-31)", example=15)
    transaction_month: int = Field(..., description="Month (1-12)", example=6)
    transaction_dayofweek: int = Field(..., description="Day of week (0=Mon, 6=Sun)", example=2)
    is_weekend: int = Field(..., description="Is weekend (0/1)", example=0)
    is_night: int = Field(..., description="Is night time (0/1)", example=0)

class PredictionResponse(BaseModel):
    """Prediction output model"""
    transaction_id: Optional[str] = None
    is_fraud: int
    fraud_probability: float
    risk_level: str
    processing_time_ms: float
    threshold_used: float
    model_version: str
    timestamp: str

class BatchPredictionRequest(BaseModel):
    """Batch prediction input"""
    transactions: List[Transaction]

class BatchPredictionResponse(BaseModel):
    """Batch prediction output"""
    predictions: List[PredictionResponse]
    total_transactions: int
    total_processing_time_ms: float
    avg_latency_ms: float

class HealthResponse(BaseModel):
    """Health check response"""
    status: str
    model_loaded: bool
    model_type: str
    feature_count: int
    optimal_threshold: float
    timestamp: str

# ============================================================================
# FASTAPI APPLICATION
# ============================================================================

app = FastAPI(
    title="Fraud Detection API",
    description="Real-time fraud detection for digital payments with <200ms latency",
    version="1.0.0"
)

# ============================================================================
# HELPER FUNCTIONS
# ============================================================================

def preprocess_transaction(txn: Transaction) -> np.ndarray:
    """Preprocess single transaction for model input"""
    # Create DataFrame with correct feature order
    data = {
        'transactionAmount': txn.transactionAmount,
        'merchantCategory': txn.merchantCategory,
        'deviceType': txn.deviceType,
        'paymentMethod': txn.paymentMethod,
        'transactionVelocity': txn.transactionVelocity,
        'isInternational': txn.isInternational,
        'previousChargebackHistory': txn.previousChargebackHistory,
        'country': txn.country,
        'transaction_hour': txn.transaction_hour,
        'transaction_day': txn.transaction_day,
        'transaction_month': txn.transaction_month,
        'transaction_dayofweek': txn.transaction_dayofweek,
        'is_weekend': txn.is_weekend,
        'is_night': txn.is_night
    }

    df = pd.DataFrame([data])

    # Encode categorical variables
    label_encoders = encoders['label_encoders']
    for col in ['merchantCategory', 'deviceType', 'paymentMethod', 'country']:
        if col in label_encoders:
            try:
                df[col] = label_encoders[col].transform(df[col].astype(str))
            except ValueError:
                # Handle unseen categories
                df[col] = 0

    # Scale numerical features
    scaler = encoders['scaler']
    numerical_cols = encoders['numerical_cols']
    df[numerical_cols] = scaler.transform(df[numerical_cols])

    return df.values

def get_risk_level(probability: float) -> str:
    """Classify risk level based on probability"""
    if probability < 0.3:
        return "LOW"
    elif probability < 0.6:
        return "MEDIUM"
    else:
        return "HIGH"

# ============================================================================
# API ENDPOINTS
# ============================================================================

@app.get("/", response_model=Dict)
async def root():
    """Root endpoint"""
    return {
        "service": "Fraud Detection API",
        "version": "1.0.0",
        "status": "active",
        "endpoints": [
            "/predict - Single transaction prediction",
            "/predict/batch - Batch predictions",
            "/health - Health check",
            "/docs - API documentation"
        ]
    }

@app.get("/health", response_model=HealthResponse)
async def health_check():
    """Health check endpoint"""
    return HealthResponse(
        status="healthy",
        model_loaded=model is not None,
        model_type=type(model).__name__,
        feature_count=len(feature_names),
        optimal_threshold=OPTIMAL_THRESHOLD,
        timestamp=datetime.now().isoformat()
    )

@app.post("/predict", response_model=PredictionResponse)
async def predict_fraud(transaction: Transaction, transaction_id: Optional[str] = None):
    """
    Predict fraud for a single transaction

    - **Latency target**: <200ms (typically <5ms)
    - **Returns**: Fraud prediction with probability and risk level
    """
    start_time = time.time()

    try:
        # Preprocess transaction
        X = preprocess_transaction(transaction)

        # Predict
        fraud_proba = model.predict_proba(X)[0, 1]
        is_fraud = int(fraud_proba >= OPTIMAL_THRESHOLD)

        processing_time = (time.time() - start_time) * 1000  # ms

        return PredictionResponse(
            transaction_id=transaction_id or f"TXN_{int(time.time())}",
            is_fraud=is_fraud,
            fraud_probability=round(fraud_proba, 4),
            risk_level=get_risk_level(fraud_proba),
            processing_time_ms=round(processing_time, 4),
            threshold_used=OPTIMAL_THRESHOLD,
            model_version="RF-Tuned-v1.0",
            timestamp=datetime.now().isoformat()
        )

    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Prediction error: {str(e)}")

@app.post("/predict/batch", response_model=BatchPredictionResponse)
async def predict_fraud_batch(request: BatchPredictionRequest):
    """
    Predict fraud for multiple transactions

    - **Use case**: Batch processing, historical analysis
    - **Returns**: List of predictions with aggregate stats
    """
    start_time = time.time()

    try:
        predictions = []
        for idx, txn in enumerate(request.transactions):
            txn_start = time.time()

            X = preprocess_transaction(txn)
            fraud_proba = model.predict_proba(X)[0, 1]
            is_fraud = int(fraud_proba >= OPTIMAL_THRESHOLD)

            txn_time = (time.time() - txn_start) * 1000

            predictions.append(PredictionResponse(
                transaction_id=f"BATCH_TXN_{idx:04d}",
                is_fraud=is_fraud,
                fraud_probability=round(fraud_proba, 4),
                risk_level=get_risk_level(fraud_proba),
                processing_time_ms=round(txn_time, 4),
                threshold_used=OPTIMAL_THRESHOLD,
                model_version="RF-Tuned-v1.0",
                timestamp=datetime.now().isoformat()
            ))

        total_time = (time.time() - start_time) * 1000

        return BatchPredictionResponse(
            predictions=predictions,
            total_transactions=len(predictions),
            total_processing_time_ms=round(total_time, 4),
            avg_latency_ms=round(total_time / len(predictions), 4) if predictions else 0
        )

    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Batch prediction error: {str(e)}")

# ============================================================================
# RUN SERVER
# ============================================================================

if __name__ == "__main__":
    import uvicorn
    print("\n" + "="*80)
    print("STARTING FRAUD DETECTION API")
    print("="*80)
    print(f"Model: {type(model).__name__}")
    print(f"Optimal Threshold: {OPTIMAL_THRESHOLD}")
    print(f"Features: {len(feature_names)}")
    print("\nAPI Endpoints:")
    print("  • http://localhost:8000/docs - Swagger UI")
    print("  • http://localhost:8000/predict - Single prediction")
    print("  • http://localhost:8000/predict/batch - Batch predictions")
    print("  • http://localhost:8000/health - Health check")
    print("\n" + "="*80)

    uvicorn.run(app, host="0.0.0.0", port=8000, log_level="info")
