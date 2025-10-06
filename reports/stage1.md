# Stage 1: Data Loading & Exploration

## Real-Time Fraud Detection System

---

## 📋 Executive Summary

This report presents the exploratory data analysis (EDA) of a digital payments fraud detection dataset. The analysis reveals key patterns, data quality issues, and insights that will inform the modeling strategy for subsequent stages.

**Key Findings:**
- Dataset contains **5,000 transactions** with **14 features**
- Class distribution: **47.24% genuine** vs **52.76% fraudulent** (nearly balanced)
- **Zero missing values** - excellent data quality
- Strong feature candidates identified through correlation analysis
- Temporal and geographical fraud patterns discovered

---

## 1. Dataset Overview

### 1.1 Basic Statistics

| Metric | Value |
|--------|-------|
| Total Transactions | 5,000 |
| Total Features | 14 |
| Memory Usage | 3.23 MB |
| Duplicate Rows | 0 |
| Missing Values | 0 |
| Numerical Features | 3 |
| Categorical Features | 11 |

### 1.2 Feature Description

**Identifiers:**
- `transactionID`: Unique transaction identifier
- `customerID`: Customer identifier

**Numerical Features:**
- `transactionAmount`: Transaction value ($11.13 - $4,999.24)
- `transactionVelocity`: Transaction frequency metric (1-15)
- `isInternational`: International transaction flag (0-15, outliers detected)
- `previousChargebackHistory`: Historical fraud indicator (0-3)

**Categorical Features:**
- `merchantCategory`: Retail, Food, Travel, Others
- `deviceType`: Web, Mobile, POS
- `paymentMethod`: CreditCard, NetBanking, Wallet
- `geoLocation`: Country-City format
- `ipAddress`: Device IP address
- `browserFingerprint`: Device identifier

**Target Variable:**
- `isFraud`: Binary (0 = Genuine, 1 = Fraudulent)

---

## 2. Target Variable Analysis

### 2.1 Class Distribution

![Target Distribution](target_distribution.png)

| Class | Count | Percentage |
|-------|-------|------------|
| Genuine (0) | 2,362 | 47.24% |
| Fraudulent (1) | 2,638 | 52.76% |

**Imbalance Ratio:** 1:0.90

### 2.2 Observations

✅ **Nearly Balanced Dataset** - The class distribution is close to 50-50, which is unusual for fraud detection datasets (typically 1-5% fraud rate). This suggests either:
- Synthetic/simulated data
- Pre-filtered high-risk transactions
- Dataset designed for academic purposes

⚠️ **Modeling Implications:**
- Standard accuracy metric will be meaningful
- Class imbalance techniques (SMOTE, class weights) still recommended for optimal precision-recall balance
- Real-world deployment will require recalibration for actual fraud rates

---

## 3. Numerical Features Analysis

### 3.1 Statistical Summary

| Feature | Mean | Std | Min | 25% | 50% | 75% | Max |
|---------|------|-----|-----|-----|-----|-----|-----|
| transactionAmount | $2,544.21 | $1,439.64 | $11.13 | $1,304.11 | $2,537.61 | $3,813.87 | $4,999.24 |
| transactionVelocity | 8.01 | 4.30 | 1.00 | 4.00 | 8.00 | 12.00 | 15.00 |
| isInternational | 0.20 | 1.06 | 0.00 | 0.00 | 0.00 | 0.00 | 15.00 |
| previousChargebackHistory | 1.49 | 1.12 | 0.00 | 0.00 | 1.00 | 2.00 | 3.00 |

### 3.2 Distribution by Fraud Status

![Numerical Distributions](numerical_distributions.png)

**Key Observations:**
1. **transactionAmount**: Fraudulent transactions show higher amounts on average
2. **transactionVelocity**: Minimal difference between fraud and genuine
3. **isInternational**: Outliers detected (values up to 15, should be binary 0/1)
4. **previousChargebackHistory**: Relatively uniform distribution across both classes

---

## 4. Categorical Features Analysis

### 4.1 Feature Distribution

**Merchant Category:**
- Travel: 1,292 (25.8%)
- Others: 1,262 (25.2%)
- Retail: 1,232 (24.6%)
- Food: 1,214 (24.3%)

**Device Type:**
- Web: 1,697 (33.9%)
- POS: 1,658 (33.2%)
- Mobile: 1,645 (32.9%)

**Payment Method:**
- CreditCard: 1,673 (33.5%)
- Wallet: 1,638 (32.8%)
- NetBanking: 1,623 (32.5%)

### 4.2 Fraud Rates by Category

![Categorical Fraud Rates](categorical_fraud_rates.png)

**Key Patterns:**
- All categories show relatively uniform fraud rates (~50-53%)
- No single category is dramatically more fraud-prone
- Feature engineering may be needed to extract predictive signals

---

## 5. Correlation Analysis

### 5.1 Correlation with Target Variable

| Feature | Correlation with isFraud |
|---------|-------------------------|
| transactionAmount | **+0.272** (moderate positive) |
| transactionVelocity | +0.003 (negligible) |
| previousChargebackHistory | -0.021 (negligible) |
| isInternational | -0.053 (weak negative) |

### 5.2 Correlation Heatmap

![Correlation Heatmap](correlation_heatmap.png)

**Key Insights:**
1. **transactionAmount** shows the strongest correlation with fraud (0.27)
2. Higher transaction amounts are associated with increased fraud risk
3. Other numerical features show minimal linear correlation
4. Feature interactions and non-linear patterns may be more predictive

---

## 6. Outlier Detection

### 6.1 IQR Method Results

| Feature | Outlier Count | Outlier Percentage |
|---------|---------------|-------------------|
| transactionAmount | 0 | 0.00% |
| transactionVelocity | 0 | 0.00% |
| **isInternational** | **544** | **10.88%** |
| previousChargebackHistory | 0 | 0.00% |

**⚠️ Data Quality Issue:**
- `isInternational` should be binary (0/1) but contains values up to 15
- 10.88% of records have outlier values
- **Recommendation**: Cap values at 1 or investigate data generation error

---

## 7. Geographical Analysis

### 7.1 Top Countries by Transaction Volume

| Country | Transaction Count |
|---------|------------------|
| Guinea | 45 |
| Virgin Islands | 45 |
| South Sudan | 33 |
| Fiji | 31 |
| Ghana | 31 |

### 7.2 Countries with Highest Fraud Rates

*(Minimum 10 transactions)*

| Country | Transactions | Fraud Rate |
|---------|--------------|------------|
| Lebanon | 13 | 92.31% |
| Japan | 14 | 85.71% |
| New Zealand | 21 | 85.71% |
| Tokelau | 20 | 85.00% |
| French Southern Territories | 21 | 80.95% |

**Observations:**
- Significant geographical variation in fraud rates
- Some countries show >80% fraud rates
- Geographic features will be valuable for modeling

---

## 8. Temporal Analysis

### 8.1 Fraud Patterns by Hour

![Time-based Analysis](time_fraud_analysis.png)

**Peak Fraud Hours:**
- **2:00 AM**: 58.29% fraud rate
- **8:00 AM**: 57.50% fraud rate
- **11:00 AM**: 56.60% fraud rate

**Low Fraud Hours:**
- Late afternoon/evening hours show lower fraud rates (~48-50%)

### 8.2 Weekend vs Weekday

| Period | Fraud Rate |
|--------|------------|
| Weekday | 52.24% |
| Weekend | 53.91% |

**Observation:** Minimal difference between weekend and weekday fraud rates.

---

## 9. Data Quality Assessment

### ✅ Strengths

1. **Complete Dataset**: Zero missing values across all features
2. **No Duplicates**: All transactions are unique
3. **Rich Feature Set**: 14 diverse features including temporal, geographical, and behavioral signals
4. **Balanced Classes**: Nearly 50-50 split enables straightforward modeling

### ⚠️ Issues Identified

1. **isInternational Anomaly**: Contains values beyond binary 0/1 (outliers detected)
2. **Synthetic Nature**: Perfect data quality and balanced classes suggest simulated data
3. **Uniform Distributions**: Many categorical features show ~50% fraud rates across all levels

### 🔧 Recommended Preprocessing

1. Cap `isInternational` at 1 or investigate data source
2. Feature engineering for time-based patterns (hour, day, weekend)
3. Extract country from geolocation for categorical encoding
4. Consider interaction features (amount × velocity, amount × category)

---

## 10. Key Insights & Recommendations

### 10.1 Feature Importance Indicators

**Strong Candidates:**
- ✅ `transactionAmount` (moderate correlation: 0.27)
- ✅ `geoLocation` (high variance in fraud rates by country)
- ✅ `transaction_hour` (temporal fraud patterns identified)

**Weak Candidates:**
- ⚠️ `transactionVelocity` (near-zero correlation)
- ⚠️ `previousChargebackHistory` (uniform distribution)
- ⚠️ `deviceType`, `paymentMethod`, `merchantCategory` (uniform fraud rates)

### 10.2 Modeling Strategy

1. **Baseline Models** (Stage 2):
   - Logistic Regression: Test linear relationships
   - Random Forest: Capture non-linear patterns and feature interactions

2. **Class Imbalance Handling**:
   - Although nearly balanced, apply SMOTE or class weights for precision optimization
   - Focus on precision-recall trade-off rather than raw accuracy

3. **Feature Engineering**:
   - Extract temporal features (hour bins, weekend flag, night transactions)
   - One-hot encode categorical variables
   - Create country-based fraud rate features
   - Interaction terms: amount × velocity, amount × merchant category

4. **Advanced Models** (Stage 3):
   - XGBoost: Gradient boosting for structured data
   - LSTM: Sequential pattern detection (if transaction history available)
   - Autoencoder: Anomaly detection approach

### 10.3 Success Criteria

**Business Metrics:**
- **Latency**: ≤ 200 ms prediction time
- **Precision**: Minimize false positives (customer friction)
- **Recall**: Minimize false negatives (financial loss)
- **AUC-ROC**: Primary model comparison metric

**Technical Requirements:**
- Scalability to 10,000+ TPS
- Explainable predictions (SHAP values)
- Drift detection for production monitoring

---

## 11. Next Steps

### Stage 2: Baseline Modeling
- [x] Data exploration complete
- [ ] Implement preprocessing pipeline
- [ ] Train Logistic Regression baseline
- [ ] Train Random Forest baseline
- [ ] Establish performance benchmarks

### Future Stages
- **Stage 3**: Advanced models (XGBoost, LSTM, Autoencoder)
- **Stage 4**: Hyperparameter tuning and error analysis
- **Stage 5**: API deployment and streaming simulation
- **Stage 6**: Monitoring dashboard and business insights

---

## 📊 Appendix: Generated Artifacts

**Notebooks:**
- `notebooks/01_data_exploration.ipynb`

**Scripts:**
- `run_stage1.py` - Automated EDA pipeline
- `utils.py` - Reusable data processing functions

**Visualizations:**
- `target_distribution.png`
- `numerical_distributions.png`
- `categorical_fraud_rates.png`
- `correlation_heatmap.png`
- `time_fraud_analysis.png`

**Data Exports:**
- `stage1_results.json` - Key metrics for downstream stages

---

**Report Generated:** October 5, 2025
**Stage Status:** ✅ Complete
**Next Stage:** Stage 2 - Baseline Modeling
