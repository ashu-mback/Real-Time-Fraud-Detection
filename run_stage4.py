"""
Stage 4: Hyperparameter Tuning & Error Analysis
Optimizes best models from Stage 3 and analyzes prediction errors
"""

import json
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from utils import (
    load_dataset, preprocess_features, load_model,
    evaluate_model, predict_and_evaluate, save_model, save_figure,
    tune_random_forest_grid, tune_xgboost_random,
    get_error_analysis, plot_error_distribution, analyze_error_features,
    plot_error_feature_comparison, plot_precision_recall_vs_threshold,
    find_optimal_threshold, generate_tuning_report,
    plot_confusion_matrix, plot_roc_curve, compare_models, plot_model_comparison,
    apply_smote_tomek
)

print("="*80)
print("STAGE 4: HYPERPARAMETER TUNING & ERROR ANALYSIS")
print("="*80)

# ============================================================================
# 1. LOAD DATA AND PREPROCESSING
# ============================================================================
print("\n[1/6] Loading dataset and preprocessing...")

df = load_dataset('fraud_detection_dataset.csv')
X_train, X_test, y_train, y_test, feature_names, encoders = preprocess_features(df)

print(f"✓ Training samples: {len(X_train)}")
print(f"✓ Test samples: {len(X_test)}")
print(f"✓ Features: {len(feature_names)}")

# ============================================================================
# 2. HYPERPARAMETER TUNING - RANDOM FOREST
# ============================================================================
print("\n[2/6] Tuning Random Forest (Grid Search)...")
print("This may take 2-3 minutes...")

# Load baseline for comparison
rf_baseline = load_model('models/random_forest_baseline.pkl')
y_pred_baseline, y_pred_proba_baseline, baseline_metrics = predict_and_evaluate(
    rf_baseline, X_test, y_test, 'RF-Baseline'
)

print(f"\nBaseline RF Performance:")
print(f"  AUC-ROC: {baseline_metrics['AUC-ROC']}")
print(f"  F1-Score: {baseline_metrics['F1-Score']}")

# Tune Random Forest
param_grid = {
    'n_estimators': [100, 200, 300],
    'max_depth': [10, 15, 20],
    'min_samples_split': [2, 5, 10],
    'min_samples_leaf': [1, 2, 4]
}

rf_tuned, rf_best_params, rf_cv_score = tune_random_forest_grid(
    X_train, y_train, param_grid=param_grid, cv=3, random_state=42
)

# Evaluate tuned model
y_pred_rf, y_pred_proba_rf, rf_tuned_metrics = predict_and_evaluate(
    rf_tuned, X_test, y_test, 'RF-Tuned'
)

print(f"\nTuned RF Performance:")
print(f"  Best CV Score: {rf_cv_score:.4f}")
print(f"  Test AUC-ROC: {rf_tuned_metrics['AUC-ROC']}")
print(f"  Test F1-Score: {rf_tuned_metrics['F1-Score']}")
print(f"  Improvement: +{rf_tuned_metrics['AUC-ROC'] - baseline_metrics['AUC-ROC']:.4f} AUC")
print(f"\nBest Parameters: {rf_best_params}")

# Save tuned model
save_model(rf_tuned, 'models/random_forest_tuned.pkl')

# ============================================================================
# 3. HYPERPARAMETER TUNING - XGBOOST
# ============================================================================
print("\n[3/6] Tuning XGBoost (Random Search with SMOTE-Tomek)...")
print("This may take 2-3 minutes...")

# Apply SMOTE-Tomek for best results (from Stage 3)
X_train_resampled, y_train_resampled = apply_smote_tomek(X_train, y_train, random_state=42)

# Tune XGBoost
param_distributions = {
    'max_depth': [6, 8, 10, 12],
    'learning_rate': [0.01, 0.05, 0.1, 0.2],
    'n_estimators': [100, 200, 300, 500],
    'subsample': [0.8, 0.9, 1.0],
    'colsample_bytree': [0.8, 0.9, 1.0]
}

xgb_tuned, xgb_best_params, xgb_cv_score = tune_xgboost_random(
    X_train_resampled, y_train_resampled,
    param_distributions=param_distributions,
    n_iter=20, cv=3, random_state=42
)

# Evaluate tuned model
y_pred_xgb, y_pred_proba_xgb, xgb_tuned_metrics = predict_and_evaluate(
    xgb_tuned, X_test, y_test, 'XGBoost-Tuned'
)

print(f"\nTuned XGBoost Performance:")
print(f"  Best CV Score: {xgb_cv_score:.4f}")
print(f"  Test AUC-ROC: {xgb_tuned_metrics['AUC-ROC']}")
print(f"  Test F1-Score: {xgb_tuned_metrics['F1-Score']}")
print(f"\nBest Parameters: {xgb_best_params}")

# Save tuned model
save_model(xgb_tuned, 'models/xgboost_tuned.pkl')

# ============================================================================
# 4. MODEL COMPARISON
# ============================================================================
print("\n[4/6] Comparing all models...")

# Load Stage 3 models for comparison
from sklearn.linear_model import LogisticRegression

lr = load_model('models/logistic_regression_baseline.pkl')
y_pred_lr, y_pred_proba_lr, lr_metrics = predict_and_evaluate(lr, X_test, y_test, 'Logistic Regression')

# Compile results
results = [
    lr_metrics,
    baseline_metrics,
    rf_tuned_metrics,
    xgb_tuned_metrics
]

df_results = compare_models(results)
print("\n" + "="*80)
print("MODEL COMPARISON (All Stages)")
print("="*80)
print(df_results.to_string(index=False))

# Visualize comparison
fig = plot_model_comparison(df_results)
save_figure(fig, 'reports/stage4_model_comparison.png')

# Best model
best_model_name = df_results.iloc[0]['Model']
best_auc = df_results.iloc[0]['AUC-ROC']
print(f"\n🏆 Best Model: {best_model_name} (AUC-ROC: {best_auc})")

# ============================================================================
# 5. ERROR ANALYSIS - RANDOM FOREST TUNED
# ============================================================================
print("\n[5/6] Performing error analysis on tuned Random Forest...")

# Get error breakdown
error_df, error_summary, fp_df, fn_df = get_error_analysis(
    X_test, y_test, y_pred_rf, feature_names
)

print("\nError Summary:")
print(error_summary)

# Plot error distribution
fig = plot_error_distribution(error_summary)
save_figure(fig, 'reports/stage4_error_distribution.png')

# Analyze error features
correct_df = error_df[error_df['error_type'] == 'Correct']
error_feature_analysis = analyze_error_features(
    fp_df, fn_df, correct_df, feature_names, top_n=10
)

print("\nTop 10 Features Contributing to Errors:")
print(error_feature_analysis.to_string(index=False))

# Plot error feature comparison
fig = plot_error_feature_comparison(error_feature_analysis)
save_figure(fig, 'reports/stage4_error_features.png')

# ============================================================================
# 6. THRESHOLD OPTIMIZATION
# ============================================================================
print("\n[6/6] Optimizing classification threshold...")

# Plot precision-recall trade-off
fig = plot_precision_recall_vs_threshold(y_test, y_pred_proba_rf)
save_figure(fig, 'reports/stage4_threshold_analysis.png')

# Find optimal thresholds for different objectives
threshold_f1, score_f1 = find_optimal_threshold(y_test, y_pred_proba_rf, metric='f1')
threshold_precision, score_precision = find_optimal_threshold(y_test, y_pred_proba_rf, metric='precision')
threshold_recall, score_recall = find_optimal_threshold(y_test, y_pred_proba_rf, metric='recall')

print(f"\nOptimal Thresholds:")
print(f"  F1-Score maximization: {threshold_f1:.2f} (F1={score_f1:.4f})")
print(f"  Precision maximization: {threshold_precision:.2f} (Precision={score_precision:.4f})")
print(f"  Recall maximization: {threshold_recall:.2f} (Recall={score_recall:.4f})")

# Evaluate at optimal F1 threshold
y_pred_optimal = (y_pred_proba_rf >= threshold_f1).astype(int)
optimal_metrics = evaluate_model(y_test, y_pred_optimal, y_pred_proba_rf, 'RF-Tuned-OptimalThreshold')

print(f"\nPerformance at Optimal F1 Threshold ({threshold_f1:.2f}):")
print(f"  Accuracy: {optimal_metrics['Accuracy']}")
print(f"  Precision: {optimal_metrics['Precision']}")
print(f"  Recall: {optimal_metrics['Recall']}")
print(f"  F1-Score: {optimal_metrics['F1-Score']}")
print(f"  AUC-ROC: {optimal_metrics['AUC-ROC']}")

# Generate confusion matrix and ROC for final model
fig = plot_confusion_matrix(y_test, y_pred_optimal, 'RF-Tuned (Optimal Threshold)')
save_figure(fig, 'reports/stage4_final_confusion_matrix.png')

fig = plot_roc_curve(y_test, y_pred_proba_rf, 'RF-Tuned')
save_figure(fig, 'reports/stage4_final_roc_curve.png')

# ============================================================================
# 7. SAVE RESULTS
# ============================================================================
print("\n[7/7] Saving results...")

# Save metrics to JSON
stage4_results = {
    'random_forest': {
        'baseline': baseline_metrics,
        'tuned': rf_tuned_metrics,
        'best_params': rf_best_params,
        'cv_score': float(rf_cv_score),
        'improvement_auc': float(rf_tuned_metrics['AUC-ROC'] - baseline_metrics['AUC-ROC'])
    },
    'xgboost': {
        'tuned': xgb_tuned_metrics,
        'best_params': xgb_best_params,
        'cv_score': float(xgb_cv_score)
    },
    'threshold_optimization': {
        'optimal_f1_threshold': float(threshold_f1),
        'optimal_f1_score': float(score_f1),
        'optimal_precision_threshold': float(threshold_precision),
        'optimal_recall_threshold': float(threshold_recall)
    },
    'error_analysis': {
        'false_positives': int(error_summary.get('False Positive', 0)),
        'false_negatives': int(error_summary.get('False Negative', 0)),
        'correct_predictions': int(error_summary.get('Correct', 0))
    },
    'final_model': optimal_metrics
}

with open('reports/stage4_results.json', 'w') as f:
    json.dump(stage4_results, f, indent=2)

print("✓ Results saved to reports/stage4_results.json")

# ============================================================================
# SUMMARY
# ============================================================================
print("\n" + "="*80)
print("STAGE 4 COMPLETE")
print("="*80)
print(f"\n📊 Summary:")
print(f"  • Random Forest tuned: AUC improved by {rf_tuned_metrics['AUC-ROC'] - baseline_metrics['AUC-ROC']:.4f}")
print(f"  • XGBoost tuned: AUC = {xgb_tuned_metrics['AUC-ROC']}")
print(f"  • Best model: {best_model_name}")
print(f"  • Optimal threshold: {threshold_f1:.2f} (F1={score_f1:.4f})")
print(f"  • False positives: {error_summary.get('False Positive', 0)}")
print(f"  • False negatives: {error_summary.get('False Negative', 0)}")
print(f"\n📁 Artifacts generated:")
print(f"  • Models: models/random_forest_tuned.pkl, models/xgboost_tuned.pkl")
print(f"  • Plots: 6 visualization files in reports/")
print(f"  • Report: reports/stage4_results.json")
print(f"\n✓ Ready for Stage 5: Deployment & Streaming Simulation")
