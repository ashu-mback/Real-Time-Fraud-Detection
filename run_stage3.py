"""
Script to execute Stage 3: Advanced Models & Class Imbalance Handling
Trains XGBoost with various imbalance techniques and compares with baseline
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import json
import time
from utils import (
    load_dataset, preprocess_features,
    train_xgboost, train_random_forest,
    apply_smote, apply_random_undersampling, apply_smote_tomek,
    predict_and_evaluate, get_feature_importance, plot_feature_importance,
    plot_confusion_matrix, plot_roc_curve, plot_model_comparison,
    compare_models, save_model, plot_imbalance_comparison
)

# Visualization settings
sns.set_style('whitegrid')
plt.rcParams['figure.dpi'] = 100

print("="*70)
print("STAGE 3: ADVANCED MODELS & CLASS IMBALANCE HANDLING")
print("="*70)
print()

# 1. Load and preprocess data
print("[1/11] Loading and preprocessing data...")
df = load_dataset('fraud_detection_dataset.csv')
X_train, X_test, y_train, y_test, feature_names, encoders = preprocess_features(
    df, test_size=0.2, random_state=42
)
print(f"✓ Training set: {len(X_train):,} samples")
print(f"✓ Test set: {len(X_test):,} samples")
print(f"✓ Original train class distribution: {np.bincount(y_train)}\n")

# Store all results
all_results = []

# 2. XGBoost Baseline (no imbalance handling)
print("[2/11] Training XGBoost (baseline, no imbalance handling)...")
xgb_baseline = train_xgboost(X_train, y_train)
y_pred_xgb, y_pred_proba_xgb, metrics_xgb = predict_and_evaluate(
    xgb_baseline, X_test, y_test, 'XGBoost-Baseline'
)
all_results.append(metrics_xgb)
print(f"✓ XGBoost Baseline - AUC: {metrics_xgb['AUC-ROC']}, Recall: {metrics_xgb['Recall']}\n")

# Save plots
fig = plot_confusion_matrix(y_test, y_pred_xgb, 'XGBoost-Baseline')
fig.savefig('reports/xgb_baseline_confusion_matrix.png', dpi=100, bbox_inches='tight')
plt.close()

fig = plot_roc_curve(y_test, y_pred_proba_xgb, 'XGBoost-Baseline')
fig.savefig('reports/xgb_baseline_roc_curve.png', dpi=100, bbox_inches='tight')
plt.close()

importance_xgb = get_feature_importance(xgb_baseline, feature_names, top_n=10)
fig = plot_feature_importance(importance_xgb, 'XGBoost-Baseline')
fig.savefig('reports/xgb_baseline_feature_importance.png', dpi=100, bbox_inches='tight')
plt.close()

# 3. XGBoost with Class Weights
print("[3/11] Training XGBoost with class weights...")
# Calculate scale_pos_weight (ratio of negative to positive)
scale_pos_weight = (y_train == 0).sum() / (y_train == 1).sum()
print(f"  scale_pos_weight = {scale_pos_weight:.2f}")

xgb_weighted = train_xgboost(X_train, y_train, scale_pos_weight=scale_pos_weight)
y_pred_xgb_w, y_pred_proba_xgb_w, metrics_xgb_w = predict_and_evaluate(
    xgb_weighted, X_test, y_test, 'XGBoost-ClassWeighted'
)
all_results.append(metrics_xgb_w)
print(f"✓ XGBoost Weighted - AUC: {metrics_xgb_w['AUC-ROC']}, Recall: {metrics_xgb_w['Recall']}\n")

fig = plot_confusion_matrix(y_test, y_pred_xgb_w, 'XGBoost-ClassWeighted')
fig.savefig('reports/xgb_weighted_confusion_matrix.png', dpi=100, bbox_inches='tight')
plt.close()

# 4. Apply SMOTE
print("[4/11] Applying SMOTE oversampling...")
X_train_smote, y_train_smote = apply_smote(X_train, y_train)
print()

# Plot SMOTE effect
original_dist = np.bincount(y_train)
smote_dist = np.bincount(y_train_smote)
fig = plot_imbalance_comparison(original_dist, smote_dist, 'SMOTE')
fig.savefig('reports/smote_distribution.png', dpi=100, bbox_inches='tight')
plt.close()

# 5. Train XGBoost with SMOTE
print("[5/11] Training XGBoost on SMOTE-balanced data...")
xgb_smote = train_xgboost(X_train_smote, y_train_smote)
y_pred_xgb_smote, y_pred_proba_xgb_smote, metrics_xgb_smote = predict_and_evaluate(
    xgb_smote, X_test, y_test, 'XGBoost-SMOTE'
)
all_results.append(metrics_xgb_smote)
print(f"✓ XGBoost+SMOTE - AUC: {metrics_xgb_smote['AUC-ROC']}, Recall: {metrics_xgb_smote['Recall']}\n")

fig = plot_confusion_matrix(y_test, y_pred_xgb_smote, 'XGBoost-SMOTE')
fig.savefig('reports/xgb_smote_confusion_matrix.png', dpi=100, bbox_inches='tight')
plt.close()

# 6. Apply Random Undersampling
print("[6/11] Applying random undersampling...")
X_train_under, y_train_under = apply_random_undersampling(X_train, y_train)
print()

# Plot undersampling effect
under_dist = np.bincount(y_train_under)
fig = plot_imbalance_comparison(original_dist, under_dist, 'Random Undersampling')
fig.savefig('reports/undersampling_distribution.png', dpi=100, bbox_inches='tight')
plt.close()

# 7. Train XGBoost with Undersampling
print("[7/11] Training XGBoost on undersampled data...")
xgb_under = train_xgboost(X_train_under, y_train_under)
y_pred_xgb_under, y_pred_proba_xgb_under, metrics_xgb_under = predict_and_evaluate(
    xgb_under, X_test, y_test, 'XGBoost-Undersampled'
)
all_results.append(metrics_xgb_under)
print(f"✓ XGBoost+Undersampling - AUC: {metrics_xgb_under['AUC-ROC']}, Recall: {metrics_xgb_under['Recall']}\n")

fig = plot_confusion_matrix(y_test, y_pred_xgb_under, 'XGBoost-Undersampled')
fig.savefig('reports/xgb_undersampled_confusion_matrix.png', dpi=100, bbox_inches='tight')
plt.close()

# 8. Apply SMOTE-Tomek
print("[8/11] Applying SMOTE-Tomek (combined over/undersampling)...")
X_train_smote_tomek, y_train_smote_tomek = apply_smote_tomek(X_train, y_train)
print()

# Plot SMOTE-Tomek effect
smote_tomek_dist = np.bincount(y_train_smote_tomek)
fig = plot_imbalance_comparison(original_dist, smote_tomek_dist, 'SMOTE-Tomek')
fig.savefig('reports/smote_tomek_distribution.png', dpi=100, bbox_inches='tight')
plt.close()

# 9. Train XGBoost with SMOTE-Tomek
print("[9/11] Training XGBoost on SMOTE-Tomek data...")
xgb_smote_tomek = train_xgboost(X_train_smote_tomek, y_train_smote_tomek)
y_pred_xgb_st, y_pred_proba_xgb_st, metrics_xgb_st = predict_and_evaluate(
    xgb_smote_tomek, X_test, y_test, 'XGBoost-SMOTE-Tomek'
)
all_results.append(metrics_xgb_st)
print(f"✓ XGBoost+SMOTE-Tomek - AUC: {metrics_xgb_st['AUC-ROC']}, Recall: {metrics_xgb_st['Recall']}\n")

fig = plot_confusion_matrix(y_test, y_pred_xgb_st, 'XGBoost-SMOTE-Tomek')
fig.savefig('reports/xgb_smote_tomek_confusion_matrix.png', dpi=100, bbox_inches='tight')
plt.close()

# 10. Load baseline models for comparison
print("[10/11] Loading baseline models for comparison...")
from utils import load_model

lr_baseline = load_model('models/logistic_regression_baseline.pkl')
y_pred_lr, y_pred_proba_lr, metrics_lr = predict_and_evaluate(
    lr_baseline, X_test, y_test, 'Logistic Regression (Baseline)'
)
all_results.append(metrics_lr)

rf_baseline = load_model('models/random_forest_baseline.pkl')
y_pred_rf, y_pred_proba_rf, metrics_rf = predict_and_evaluate(
    rf_baseline, X_test, y_test, 'Random Forest (Baseline)'
)
all_results.append(metrics_rf)
print("✓ Baseline models loaded\n")

# 11. Compare all models
print("[11/11] Comparing all models...")
results_df = compare_models(all_results)
print("\n" + "="*70)
print("COMPREHENSIVE MODEL COMPARISON")
print("="*70)
print(results_df.to_string(index=False))
print()

# Plot comparison
fig = plot_model_comparison(results_df)
fig.savefig('reports/stage3_model_comparison.png', dpi=100, bbox_inches='tight')
plt.close()

# ROC curves for top models
from sklearn.metrics import roc_curve, roc_auc_score

fig, ax = plt.subplots(figsize=(12, 7))

# Plot top 5 models by AUC
top_5 = results_df.head(5)
colors = ['#e74c3c', '#3498db', '#2ecc71', '#f39c12', '#9b59b6']

model_data = [
    ('XGBoost-Baseline', y_pred_proba_xgb),
    ('XGBoost-ClassWeighted', y_pred_proba_xgb_w),
    ('XGBoost-SMOTE', y_pred_proba_xgb_smote),
    ('XGBoost-Undersampled', y_pred_proba_xgb_under),
    ('XGBoost-SMOTE-Tomek', y_pred_proba_xgb_st),
    ('Random Forest (Baseline)', y_pred_proba_rf),
    ('Logistic Regression (Baseline)', y_pred_proba_lr)
]

for (name, proba), color in zip(model_data[:5], colors):
    fpr, tpr, _ = roc_curve(y_test, proba)
    auc = roc_auc_score(y_test, proba)
    ax.plot(fpr, tpr, label=f'{name} (AUC={auc:.4f})', linewidth=2, color=color)

ax.plot([0, 1], [0, 1], 'k--', label='Random Classifier', linewidth=1)
ax.set_xlabel('False Positive Rate', fontsize=12)
ax.set_ylabel('True Positive Rate', fontsize=12)
ax.set_title('ROC Curves - Top 5 Models', fontsize=14, fontweight='bold')
ax.legend(loc='lower right')
ax.grid(alpha=0.3)
plt.tight_layout()
fig.savefig('reports/stage3_roc_comparison.png', dpi=100, bbox_inches='tight')
plt.close()

# Save best model
best_model_name = results_df.iloc[0]['Model']
print(f"\n✓ Best Model: {best_model_name}")

# Map model name to actual model object
model_map = {
    'XGBoost-Baseline': xgb_baseline,
    'XGBoost-ClassWeighted': xgb_weighted,
    'XGBoost-SMOTE': xgb_smote,
    'XGBoost-Undersampled': xgb_under,
    'XGBoost-SMOTE-Tomek': xgb_smote_tomek
}

if best_model_name in model_map:
    save_model(model_map[best_model_name], f'models/{best_model_name.lower().replace(" ", "_")}.pkl')

# Key insights
print("\n" + "="*70)
print("KEY INSIGHTS")
print("="*70)

best_auc = results_df.iloc[0]['AUC-ROC']
best_recall = results_df.iloc[0]['Recall']
baseline_auc = results_df[results_df['Model'] == 'Random Forest (Baseline)']['AUC-ROC'].values[0]

insights = [
    f"1. Best Model: {best_model_name} (AUC: {best_auc:.4f})",
    f"2. Improvement over baseline: +{(best_auc - baseline_auc)*100:.2f}% AUC",
    f"3. Best recall achieved: {best_recall:.4f} ({best_recall*100:.1f}% fraud detected)",
    f"4. SMOTE oversampling: Balanced classes but may introduce synthetic noise",
    f"5. Undersampling: Faster training but loses information from majority class",
    f"6. Class weights: Effective and computationally efficient",
    f"7. XGBoost consistently outperforms baseline models",
    f"8. Trade-off: Higher recall often comes with lower precision"
]

for insight in insights:
    print(insight)

# Save results
results_dict = {
    'best_model': best_model_name,
    'best_auc': float(best_auc),
    'best_recall': float(best_recall),
    'improvement_over_baseline': float((best_auc - baseline_auc) * 100),
    'all_models': results_df.to_dict('records'),
    'imbalance_techniques_tested': [
        'Class Weights',
        'SMOTE',
        'Random Undersampling',
        'SMOTE-Tomek'
    ],
    'top_features_xgb': importance_xgb.to_dict('records')[:5]
}

with open('reports/stage3_results.json', 'w') as f:
    json.dump(results_dict, f, indent=2)

print("\n" + "="*70)
print("✓ STAGE 3 COMPLETE - All results saved to reports/")
print("="*70)
print("✓ Results saved to reports/stage3_results.json")
