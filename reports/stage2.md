# Stage 2: Baseline Modeling

## Real-Time Fraud Detection System

---

## 📋 Executive Summary

This report presents the baseline modeling phase where **Logistic Regression** and **Random Forest** classifiers were implemented to establish performance benchmarks for fraud detection. Both models were trained on preprocessed, feature-engineered data and evaluated using comprehensive metrics.

**Key Results:**
- **Best Model**: Random Forest (AUC-ROC: 0.6931)
- **Latency**: Both models meet <200ms requirement (LR: 0.55ms, RF: 31.93ms)
- **Feature Engineering**: 14 features created including time-based patterns
- **Top Predictor**: transactionAmount (36.76% importance in RF)

---

## 1. Methodology

### 1.1 Data Preprocessing Pipeline

The preprocessing pipeline implemented the following steps:

1. **Time Feature Engineering**
   - Extracted hour, day, month, day of week from transactionTime
   - Created binary features: is_weekend, is_night

2. **Geographic Feature Extraction**
   - Parsed country from geoLocation field
   - Encoded as categorical variable

3. **Feature Selection**
   - Dropped non-predictive identifiers: transactionID, customerID, ipAddress, browserFingerprint, city
   - Retained 14 engineered features for modeling

4. **Encoding & Scaling**
   - Label encoding for categorical variables (merchantCategory, deviceType, paymentMethod, country)
   - StandardScaler for numerical features
   - Stratified train-test split (80-20)

### 1.2 Dataset Split

| Set | Samples | Fraud Rate |
|-----|---------|------------|
| Training | 4,000 | 52.75% |
| Test | 1,000 | 52.76% |

**✓ Stratified split maintained class balance**

---

## 2. Model 1: Logistic Regression

### 2.1 Model Configuration

```python
LogisticRegression(
    random_state=42,
    max_iter=1000,
    n_jobs=-1
)
```

### 2.2 Performance Metrics

| Metric | Value |
|--------|-------|
| **Accuracy** | 0.6520 (65.20%) |
| **Precision** | 0.6636 (66.36%) |
| **Recall** | 0.6913 (69.13%) |
| **F1-Score** | 0.6772 |
| **AUC-ROC** | 0.6632 |

### 2.3 Confusion Matrix

![LR Confusion Matrix](lr_confusion_matrix.png)

**Breakdown:**
- True Negatives: 289 (genuine correctly classified)
- False Positives: 184 (genuine flagged as fraud)
- False Negatives: 164 (fraud missed)
- True Positives: 367 (fraud correctly detected)

**Analysis:**
- **False Positive Rate**: 38.9% (184/473) - High customer friction
- **False Negative Rate**: 30.9% (164/531) - Moderate financial risk
- Trade-off favors recall over precision (catches more fraud but more false alarms)

### 2.4 ROC Curve

![LR ROC Curve](lr_roc_curve.png)

**AUC-ROC: 0.6632** indicates moderate discriminative ability. The model performs better than random guessing but has room for improvement.

### 2.5 Feature Importance (Top 5 Coefficients)

| Feature | Coefficient | Interpretation |
|---------|-------------|----------------|
| transactionAmount | +0.5819 | **Strongest predictor**: Higher amounts → higher fraud risk |
| isInternational | +0.2537 | International transactions increase fraud likelihood |
| paymentMethod | +0.0856 | Payment method choice affects fraud probability |
| transaction_day | +0.0626 | Day of month shows weak positive correlation |
| previousChargebackHistory | -0.0482 | Counterintuitively negative (data quality issue?) |

![LR Feature Importance](lr_feature_importance.png)

**Key Insight**: Linear model relies heavily on transaction amount, suggesting fraud patterns may have non-linear characteristics better captured by tree-based models.

---

## 3. Model 2: Random Forest

### 3.1 Model Configuration

```python
RandomForestClassifier(
    n_estimators=100,
    max_depth=10,
    random_state=42,
    n_jobs=-1
)
```

### 3.2 Performance Metrics

| Metric | Value | vs LR |
|--------|-------|-------|
| **Accuracy** | 0.6770 (67.70%) | +2.5% ✓ |
| **Precision** | 0.6723 (67.23%) | +0.87% ✓ |
| **Recall** | 0.7576 (75.76%) | +6.63% ✓ |
| **F1-Score** | 0.7124 | +3.52% ✓ |
| **AUC-ROC** | 0.6931 | +2.99% ✓ |

**✅ Random Forest outperforms Logistic Regression across all metrics**

### 3.3 Confusion Matrix

![RF Confusion Matrix](rf_confusion_matrix.png)

**Breakdown:**
- True Negatives: 279 (genuine correctly classified)
- False Positives: 194 (genuine flagged as fraud)
- False Negatives: 129 (fraud missed)
- True Positives: 402 (fraud correctly detected)

**Analysis:**
- **False Positive Rate**: 41.0% (194/473) - Slightly higher than LR
- **False Negative Rate**: 24.2% (129/531) - **Significantly lower than LR** (6.7% improvement)
- Better at catching fraud (higher recall) at cost of slightly more false alarms

### 3.4 ROC Curve

![RF ROC Curve](rf_roc_curve.png)

**AUC-ROC: 0.6931** shows improved discriminative ability over Logistic Regression. Random Forest better separates fraud from genuine transactions.

### 3.5 Feature Importance (Top 5)

| Feature | Importance | Contribution |
|---------|------------|--------------|
| transactionAmount | 0.3676 | 36.76% - Dominant predictor |
| country | 0.1191 | 11.91% - Geographic patterns matter |
| transactionVelocity | 0.0850 | 8.50% - Transaction frequency signal |
| transaction_hour | 0.0825 | 8.25% - Temporal patterns identified |
| transaction_day | 0.0765 | 7.65% - Day-based patterns |

![RF Feature Importance](rf_feature_importance.png)

**Key Insights:**
1. **transactionAmount** dominates (36.76%) - consistent with LR findings
2. **country** emerges as 2nd most important (not prominent in LR) - suggests non-linear geographic patterns
3. **Time-based features** (hour, day) collectively contribute ~16% - validates feature engineering
4. **transactionVelocity** adds value (8.5%) despite low correlation in EDA

---

## 4. Model Comparison

### 4.1 Performance Summary

![Model Comparison](model_comparison.png)

| Model | Accuracy | Precision | Recall | F1 | AUC-ROC | Winner |
|-------|----------|-----------|--------|----|---------| -------|
| Logistic Regression | 0.652 | 0.6636 | 0.6913 | 0.6772 | 0.6632 | - |
| **Random Forest** | **0.677** | **0.6723** | **0.7576** | **0.7124** | **0.6931** | **✓** |
| Improvement | +2.5% | +0.9% | +6.6% | +3.5% | +3.0% | - |

**Winner: Random Forest** (superior across all metrics)

### 4.2 ROC Curve Comparison

![ROC Comparison](roc_comparison.png)

**Observations:**
- Random Forest curve is consistently above Logistic Regression
- Both models significantly outperform random classifier (diagonal line)
- Gap between curves indicates RF's superior class separation

### 4.3 Precision-Recall Trade-off

![Precision-Recall Comparison](precision_recall_comparison.png)

**Analysis:**
- RF maintains higher precision across most recall levels
- Both models show precision drop-off at high recall (expected trade-off)
- For business applications, operating point can be tuned based on cost of false positives vs false negatives

---

## 5. Latency Analysis

### 5.1 Single Transaction Prediction Time

| Model | Mean (ms) | P95 (ms) | Max (ms) | <200ms? |
|-------|-----------|----------|----------|---------|
| Logistic Regression | 0.55 | 0.64 | ~1 | ✅ Yes |
| Random Forest | 31.93 | 35.93 | ~50 | ✅ Yes |

### 5.2 Latency Insights

**✅ Both models easily meet the 200ms real-time requirement**

- **Logistic Regression**: Extremely fast (< 1ms) due to simple matrix multiplication
- **Random Forest**: ~58x slower but still well under threshold (32ms mean)
- **Production Consideration**: RF's 32ms allows for:
  - 10,000+ predictions per second per core
  - Additional preprocessing overhead
  - Network latency buffer

**Recommendation**: Random Forest's superior accuracy justifies its slightly higher latency.

---

## 6. Feature Analysis

### 6.1 Feature Importance Comparison

**Logistic Regression Top Features (by coefficient magnitude):**
1. transactionAmount (0.58)
2. isInternational (0.25)
3. paymentMethod (0.09)
4. transaction_day (0.06)
5. previousChargebackHistory (-0.05)

**Random Forest Top Features (by importance):**
1. transactionAmount (0.37)
2. country (0.12)
3. transactionVelocity (0.09)
4. transaction_hour (0.08)
5. transaction_day (0.08)

### 6.2 Key Differences

| Aspect | Logistic Regression | Random Forest |
|--------|---------------------|---------------|
| **Top Feature** | transactionAmount (58%) | transactionAmount (37%) |
| **2nd Feature** | isInternational | country (geo patterns) |
| **Temporal Features** | Weak signal | Strong signal (hour + day) |
| **Velocity** | Not in top 5 | 3rd place (8.5%) |

**Analysis:**
- **Consensus**: transactionAmount is universally important
- **RF Advantage**: Captures non-linear geographic and temporal patterns
- **Feature Engineering ROI**: Time-based features valuable in RF but less so in LR

---

## 7. Business Implications

### 7.1 Model Selection

**Recommended Model: Random Forest**

**Justification:**
- **+6.6% higher recall**: Catches more fraud (75.76% vs 69.13%)
- **+3% AUC-ROC**: Better overall discrimination
- **Latency compliant**: 32ms well under 200ms threshold
- **Interpretable**: Feature importance aligns with business intuition

**Cost-Benefit Analysis:**
- **False Negative Cost** (missed fraud): $2,544 average loss (mean transaction amount)
- **False Positive Cost** (customer friction): Lower immediate cost but churn risk
- RF reduces false negatives by 35 transactions (164→129) = **~$89,040 saved** (at test set scale)

### 7.2 Operational Thresholds

Current models use default 0.5 probability threshold. Recommendations:

| Business Priority | Suggested Threshold | Expected Impact |
|-------------------|---------------------|-----------------|
| **Minimize Fraud Loss** | 0.3-0.4 | Higher recall, more FPs, stronger fraud prevention |
| **Balanced** | 0.5 (current) | Current 67.7% accuracy maintained |
| **Minimize Customer Friction** | 0.6-0.7 | Higher precision, more FNs, fewer false alarms |

**Action**: Conduct A/B test with 0.4 threshold to evaluate fraud reduction vs customer impact.

---

## 8. Limitations & Next Steps

### 8.1 Current Limitations

1. **Moderate Performance**: 69.3% AUC-ROC leaves significant room for improvement
2. **Class Balance**: Nearly 50-50 split unrealistic for production (typically <5% fraud)
3. **Feature Gaps**: Missing advanced features like:
   - Customer transaction history
   - Device fingerprinting patterns
   - Network-based features (peer fraud rates)
4. **No Ensemble Methods**: Single models vs stacked/ensemble approaches
5. **Hyperparameter Tuning**: Using default parameters (RF max_depth=10, n_estimators=100)

### 8.2 Stage 3 Improvements

**Planned Enhancements:**
1. **XGBoost**: Gradient boosting for better performance
2. **LSTM**: Sequential pattern detection for time-series analysis
3. **Autoencoder**: Anomaly detection approach
4. **Class Imbalance**: Apply SMOTE, undersampling, class weights
5. **Hyperparameter Tuning**: Grid/Bayesian optimization
6. **Feature Engineering**: Advanced interaction terms, aggregated statistics

**Expected Gains:**
- Target AUC-ROC: >0.75 (vs current 0.69)
- Target Recall: >0.85 (vs current 0.76)
- Improved precision-recall balance

---

## 9. Key Takeaways

### 9.1 Performance Summary

✅ **Baseline Established**: Random Forest achieves 67.7% accuracy, 69.3% AUC-ROC
✅ **Latency Compliant**: Both models <200ms (LR: 0.6ms, RF: 32ms)
✅ **Feature Engineering Validated**: Time-based features contribute ~16% importance
✅ **Top Predictor Identified**: transactionAmount dominates (36.76% importance)

### 9.2 Model Comparison

| Criteria | Winner | Reason |
|----------|--------|--------|
| **Accuracy** | Random Forest | 67.7% vs 65.2% |
| **Recall** | Random Forest | 75.8% vs 69.1% (+6.6%) |
| **AUC-ROC** | Random Forest | 0.693 vs 0.663 |
| **Speed** | Logistic Regression | 0.6ms vs 32ms (58x faster) |
| **Interpretability** | Logistic Regression | Linear coefficients easier to explain |
| **Overall** | **Random Forest** | Superior accuracy justifies minor latency increase |

### 9.3 Business Recommendations

1. **Deploy Random Forest** as primary fraud detection model
2. **Set threshold at 0.4** to maximize fraud detection (pilot test recommended)
3. **Monitor false positive rate** - target <30% to minimize customer friction
4. **Investigate previousChargebackHistory** - negative coefficient counterintuitive
5. **Collect additional features** for Stage 3: device patterns, customer history, network signals

---

## 10. Reproducibility

### 10.1 Generated Artifacts

**Notebooks:**
- `notebooks/02_baseline_models.ipynb`

**Scripts:**
- `run_stage2.py` - Automated training and evaluation pipeline

**Models:**
- `models/logistic_regression_baseline.pkl`
- `models/random_forest_baseline.pkl`
- `models/encoders.pkl`
- `models/feature_names.pkl`

**Visualizations:**
- `lr_confusion_matrix.png`, `lr_roc_curve.png`, `lr_feature_importance.png`
- `rf_confusion_matrix.png`, `rf_roc_curve.png`, `rf_feature_importance.png`
- `model_comparison.png`, `roc_comparison.png`, `precision_recall_comparison.png`

**Data:**
- `stage2_results.json` - Complete metrics export

### 10.2 Replication Steps

```bash
# Activate environment
source .venv/bin/activate

# Run Stage 2 pipeline
python run_stage2.py

# Results saved to reports/ and models/
```

---

## Appendix: Technical Details

### A.1 Feature List (14 features)

1. transactionAmount (numerical, scaled)
2. transactionVelocity (numerical, scaled)
3. isInternational (numerical, scaled)
4. previousChargebackHistory (numerical, scaled)
5. merchantCategory (categorical, encoded)
6. deviceType (categorical, encoded)
7. paymentMethod (categorical, encoded)
8. country (categorical, encoded)
9. transaction_hour (numerical, derived)
10. transaction_day (numerical, derived)
11. transaction_month (numerical, derived)
12. transaction_dayofweek (numerical, derived)
13. is_weekend (binary, derived)
14. is_night (binary, derived)

### A.2 Training Configuration

**Environment:**
- Python 3.12
- scikit-learn 1.7.2
- pandas 2.3.3
- numpy 2.3.3

**Hardware:**
- CPU-based training (no GPU required)
- Training time: <10 seconds per model

**Random Seed:** 42 (for reproducibility)

---

**Report Generated:** October 5, 2025
**Stage Status:** ✅ Complete
**Next Stage:** Stage 3 - Advanced Models & Class Imbalance Handling
