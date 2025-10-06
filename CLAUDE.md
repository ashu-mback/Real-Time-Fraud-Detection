# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Project Overview

This is a **Real-Time Fraud Detection System** for digital payments. The goal is to build and deploy ML/DL models that detect fraudulent transactions with:
- Real-time classification latency ≤ 200 ms
- High precision while minimizing false positives
- Scalability to handle 10,000+ transactions per second
- Interpretable insights for compliance teams

## Dataset Structure

**File**: `fraud_detection_dataset.csv`

**Features**:
- `transactionID`, `customerID`: Identifiers
- `transactionAmount`: Transaction value
- `transactionTime`: Timestamp (DD-MM-YYYY HH:MM format)
- `merchantCategory`: Category (Retail, Food, Travel, Others)
- `deviceType`: Web, Mobile, POS
- `geoLocation`: Country-City format
- `paymentMethod`: CreditCard, NetBanking, Wallet
- `transactionVelocity`: Transaction frequency metric
- `isInternational`: Binary flag (0/1)
- `ipAddress`, `browserFingerprint`: Device identifiers
- `previousChargebackHistory`: Historical fraud indicator

**Target**: `isFraud` (1 = fraudulent, 0 = genuine)

**Key Challenge**: Class imbalance - fraudulent transactions are minority class.

## Implementation Phases

### Phase 1: Baseline Models
- Logistic Regression and Random Forest benchmarks
- Metrics: accuracy, precision, recall, AUC
- Establish performance baseline for comparison

### Phase 2: Advanced Models
- **XGBoost**: Gradient boosting for structured data
- **LSTM**: For sequential transaction patterns (time-series analysis)
- **Autoencoder**: Anomaly detection approach
- Address class imbalance using SMOTE, undersampling, or class-weighted loss

### Phase 3: Experimentation
- Hyperparameter tuning (Grid/Random/Bayesian optimization)
- Error analysis and precision-recall trade-offs
- Track experiments with MLflow or equivalent

### Phase 4: Deployment
- Build FastAPI or Flask REST API for fraud prediction
- Simulate streaming with Kafka/Spark/Flink
- Ensure latency constraint ≤ 200 ms

### Phase 5: Monitoring
- Implement data drift and concept drift detection
- Track false positive rates with alert thresholds
- Build monitoring dashboard (Streamlit recommended)

### Phase 6: Business Insights
- Generate fraud pattern analysis
- Provide actionable compliance recommendations
- Create executive summary for stakeholders

## Architecture Considerations

**Model Pipeline**:
1. Data preprocessing (handle timestamps, categorical encoding, scaling)
2. Feature engineering (velocity metrics, time-based features, geo-patterns)
3. Class imbalance handling (critical for fraud detection)
4. Model training with cross-validation
5. Model evaluation with business-focused metrics (precision/recall trade-offs)
6. Model serialization for deployment

**API Design**:
- Single prediction endpoint for real-time inference
- Batch prediction endpoint for bulk processing
- Health check and model metadata endpoints
- Response includes prediction, confidence score, and explainability features

**Monitoring System**:
- Input data distribution tracking
- Model performance metrics (precision, recall, F1, AUC)
- Drift detection (statistical tests on feature distributions)
- Alert system for degradation thresholds

## Key Technical Requirements

- **Latency**: All predictions must complete within 200 ms
- **Explainability**: Use SHAP or feature importance for model interpretability
- **Reproducibility**: All experiments must be tracked and reproducible
- **Scalability**: Architecture must support high-throughput scenarios

## Recommended Tech Stack

- **Modeling**: Python, scikit-learn, XGBoost, Keras/TensorFlow
- **Experimentation**: MLflow, SHAP, Matplotlib/Seaborn
- **API**: FastAPI (preferred for performance)
- **Streaming**: Kafka/Spark Streaming/Flink
- **Monitoring**: Streamlit
- **Deployment**: Docker containerization recommended

## Data Preprocessing Notes

- **Timestamp parsing**: Convert `transactionTime` from DD-MM-YYYY HH:MM format
- **Categorical encoding**: One-hot or target encoding for `merchantCategory`, `deviceType`, `paymentMethod`
- **Geolocation**: Extract country and potentially engineer distance-based features
- **IP addresses**: Consider hashing or extracting network patterns (avoid using raw IPs in model)
- **Browser fingerprint**: Treat as categorical identifier
- **Feature scaling**: Required for logistic regression, neural networks; optional for tree-based models

## Evaluation Priorities

1. **Precision-Recall Balance**: More important than raw accuracy due to class imbalance
2. **Business Cost**: False positives frustrate customers; false negatives cause financial loss
3. **AUC-ROC**: Primary metric for comparing models
4. **Latency**: Must meet 200 ms constraint in production
5. **Explainability**: Compliance teams need interpretable fraud reasons

---

## Project Structure

The codebase is organized into **stage-based execution scripts**:

- `run_stage1.py` - Data exploration and EDA
- `run_stage2.py` - Baseline models (Logistic Regression, Random Forest)
- `run_stage3.py` - Advanced models (XGBoost with class imbalance handling)
- `run_stage4.py` - Hyperparameter tuning and error analysis
- `run_stage5.py` - API deployment and streaming simulation
- `run_stage6.py` - Drift monitoring and business insights
- `fraud_api.py` - FastAPI production server
- `fraud_dashboard.py` - Streamlit monitoring dashboard (combines Stage 5 & 6)
- `utils.py` - Shared utilities for all stages (preprocessing, evaluation, visualization, drift detection)

**Models directory**: `models/` contains serialized models (.pkl files) and preprocessing artifacts (encoders, feature names)

**Reports directory**: `reports/` contains stage results (markdown reports, JSON metrics, PNG visualizations)

**Dataset**: `fraud_detection_dataset.csv` (5,000 transactions, ~53% fraud rate)

## Running the Project

### Environment Setup
```bash
# Install uv (if needed)
curl -LsSf https://astral.sh/uv/install.sh | sh
source $HOME/.local/bin/env

# Create and activate virtual environment
uv venv
source .venv/bin/activate  # On Windows: .venv\Scripts\activate

# Install dependencies
uv pip install -r requirements.txt
```

### Running Stages Sequentially
Execute stages in order (each depends on previous artifacts):
```bash
python run_stage1.py  # Data exploration → reports/stage1.md
python run_stage2.py  # Baseline models → models/*.pkl + reports/stage2.md
python run_stage3.py  # Advanced models → reports/stage3.md
python run_stage4.py  # Hyperparameter tuning → models/random_forest_tuned.pkl
python run_stage5.py  # Deployment simulation → reports/stage5.md
python run_stage6.py  # Monitoring & insights → reports/stage6.md
```

### Running the API Server
```bash
# Start FastAPI server (requires trained model from Stage 4)
python fraud_api.py

# Or with uvicorn directly
uvicorn fraud_api:app --host 0.0.0.0 --port 8000 --reload

# Access endpoints
curl http://localhost:8000/health
curl http://localhost:8000/docs  # Swagger UI
```

### Running the Monitoring Dashboard
```bash
# Start Streamlit dashboard (requires Stage 4 model, Stage 5 data recommended)
streamlit run fraud_dashboard.py

# Or use the launcher scripts
./run_dashboard.sh        # Linux/Mac
run_dashboard.bat         # Windows

# Access dashboard at http://localhost:8501
```

**Dashboard Features**:
- Real-time metrics (transactions, fraud rate, latency, FP/TP rates)
- Model performance (confusion matrix, ROC, precision-recall curves)
- Drift detection (PSI calculation, distribution comparison)
- Business insights (fraud trends, high-risk analysis, feature importance)
- Export functionality (CSV, JSON, executive summary)
- Configurable alerts and filtering

## Code Architecture

### utils.py - Central Utilities Module
This is the **most important file** - all stages import heavily from it. Key function categories:

**Data Preprocessing** (lines 25-238):
- `load_dataset()` - CSV loading with cleanup
- `parse_transaction_time()` - Extract temporal features (hour, day, weekend, night)
- `extract_geo_features()` - Parse country/city from geoLocation
- `preprocess_features()` - **Main pipeline**: full preprocessing + train/test split + scaling

**EDA & Visualization** (lines 79-185):
- `plot_target_distribution()`, `plot_numerical_distributions()`, `plot_categorical_distributions()`
- `plot_correlation_heatmap()`, `get_outlier_summary()`

**Model Training** (lines 350-443):
- `train_logistic_regression()`, `train_random_forest()`, `train_xgboost()`
- `predict_and_evaluate()` - Unified prediction + metrics calculation
- `get_feature_importance()`, `save_model()`, `load_model()`

**Class Imbalance Handling** (lines 470-581):
- `apply_smote()`, `apply_random_undersampling()`, `apply_smote_tomek()`
- `build_autoencoder()`, `train_autoencoder()` (TensorFlow-based anomaly detection)

**Hyperparameter Tuning** (lines 587-668):
- `tune_random_forest_grid()` - GridSearchCV
- `tune_xgboost_random()` - RandomizedSearchCV
- `tune_xgboost_bayesian()` - Optuna-based optimization

**Error Analysis** (lines 673-822):
- `get_error_analysis()` - Classify false positives/negatives
- `plot_error_distribution()`, `analyze_error_features()`
- `plot_precision_recall_vs_threshold()`, `find_optimal_threshold()`

**Deployment & Latency** (lines 827-987):
- `benchmark_latency()` - Measure P50/P95/P99 latency
- `simulate_transaction_stream()` - Generate synthetic transactions
- `calculate_throughput()`, `plot_throughput_analysis()`

**Drift Detection** (lines 993-1090):
- `detect_feature_drift()` - Kolmogorov-Smirnov test
- `analyze_all_features_drift()` - Multi-feature drift analysis
- `generate_fraud_pattern_analysis()` - Business insights

### fraud_api.py - Production API
- **FastAPI app** with Pydantic models for validation
- **Endpoints**: `/predict` (single), `/predict/batch`, `/health`
- **Optimal threshold**: 0.44 (from Stage 4 tuning)
- **Model loaded**: `models/random_forest_tuned.pkl` + preprocessing artifacts
- **Latency target**: <200ms (actual: <5ms P99)

### Stage Scripts Pattern
Each `run_stageX.py` follows similar structure:
1. Import utilities from `utils.py`
2. Load data and/or previous models
3. Execute stage-specific logic
4. Save results to `reports/stageX.md` + JSON + visualizations
5. Save new models (if applicable)

## Key Implementation Details

### Feature Engineering Pipeline
The `preprocess_features()` function (utils.py:190-238) performs:
1. Parse `transactionTime` → extract hour, day, month, dayofweek, is_weekend, is_night
2. Split `geoLocation` → extract country (city dropped)
3. Drop identifiers: transactionID, customerID, ipAddress, browserFingerprint
4. Label-encode categorical: merchantCategory, deviceType, paymentMethod, country
5. Train/test split (stratified, 80/20)
6. StandardScaler on numerical features only

**Feature count**: 14 features after preprocessing

### Model Selection
After 6 stages of experimentation:
- **Best model**: Random Forest (tuned via GridSearchCV in Stage 4)
- **AUC-ROC**: 0.7242 (test set)
- **Optimal threshold**: 0.44 (maximizes F1-score)
- **Latency**: 1.22ms P99 (well below 200ms SLA)

### Class Imbalance Strategy
- Dataset is ~53% fraud (nearly balanced)
- Stage 3 tested SMOTE, undersampling, SMOTE-Tomek, class weights
- **Best approach**: Class-weighted XGBoost (but Random Forest ultimately chosen for latency)

## Testing and Validation

### Model Performance Metrics
All models evaluated with:
- Accuracy, Precision, Recall, F1-Score, AUC-ROC
- Confusion matrices
- ROC curves and Precision-Recall curves
- Per-prediction latency benchmarks

### Drift Monitoring
Stage 6 uses KS test (p-value threshold 0.05) on:
- transactionAmount, transactionVelocity, previousChargebackHistory, isInternational

**Current status**: No drift detected (all p-values > 0.24)

## Common Development Tasks

### Adding a New Model
1. Add training function to `utils.py` (see lines 350-468 for examples)
2. Import and call in `run_stage3.py` or `run_stage4.py`
3. Use `predict_and_evaluate()` for consistent metrics
4. Save model with `save_model(model, 'models/your_model.pkl')`

### Modifying Feature Engineering
1. Edit `parse_transaction_time()` or `extract_geo_features()` in utils.py
2. Update `preprocess_features()` if adding/removing features
3. Re-run all stages from stage 1 to propagate changes

### Updating the API
1. Modify `fraud_api.py` endpoints or Pydantic models
2. Update preprocessing in `preprocess_transaction()` to match `utils.preprocess_features()`
3. Test with: `python fraud_api.py` then `curl http://localhost:8000/health`

### Generating New Reports
Each stage script automatically generates:
- Markdown report (`reports/stageX.md`)
- JSON metrics (`reports/stageX_results.json`)
- Visualizations (`reports/stageX_*.png`)

## Important Notes

- **All preprocessing must be consistent** between training (utils.py) and API (fraud_api.py)
- **Feature order matters** - API uses `feature_names.pkl` to ensure correct column order
- **Encoders are critical** - Label encoders trained on train data, saved to `models/encoders.pkl`
- **Threshold tuning** - Default 0.5 is not optimal; Stage 4 found 0.44 maximizes F1-score
