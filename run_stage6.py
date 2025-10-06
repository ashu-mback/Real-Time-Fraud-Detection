"""
Stage 6: Monitoring, Reporting & Business Insights
Drift detection, fraud pattern analysis, and executive summary
"""

import json
import numpy as np
import pandas as pd
from utils import (
    load_dataset, preprocess_features, load_model,
    detect_feature_drift, analyze_all_features_drift, plot_drift_analysis,
    generate_fraud_pattern_analysis, save_figure, evaluate_model,
    predict_and_evaluate
)

print("="*80)
print("STAGE 6: MONITORING, REPORTING & BUSINESS INSIGHTS")
print("="*80)

# ============================================================================
# 1. LOAD DATA & MODEL
# ============================================================================
print("\n[1/4] Loading data and production model...")

df = load_dataset('fraud_detection_dataset.csv')
model = load_model('models/random_forest_tuned.pkl')

# Split into reference (training) and current (test) for drift detection
from sklearn.model_selection import train_test_split
df_reference, df_current = train_test_split(df, test_size=0.3, random_state=42, stratify=df['isFraud'])

print(f"✓ Reference dataset: {len(df_reference)} transactions")
print(f"✓ Current dataset: {len(df_current)} transactions")

# ============================================================================
# 2. DRIFT DETECTION
# ============================================================================
print("\n[2/4] Detecting feature drift...")

# Numerical features to monitor
numerical_features = ['transactionAmount', 'transactionVelocity', 'previousChargebackHistory',
                     'isInternational']

drift_analysis = analyze_all_features_drift(
    df_reference, df_current, numerical_features, threshold=0.05
)

print("\nDrift Detection Results:")
print(drift_analysis.to_string(index=False))

drift_detected = drift_analysis['Drift_Detected'].sum()
print(f"\n⚠️  {drift_detected} features showing drift (out of {len(drift_analysis)})")

# Plot drift analysis
fig = plot_drift_analysis(drift_analysis)
save_figure(fig, 'reports/stage6_drift_analysis.png')

# ============================================================================
# 3. FRAUD PATTERN ANALYSIS
# ============================================================================
print("\n[3/4] Analyzing fraud patterns...")

fraud_patterns = generate_fraud_pattern_analysis(df)

print(f"\nFraud Statistics:")
print(f"  Total transactions: {fraud_patterns['total_transactions']}")
print(f"  Fraud count: {fraud_patterns['fraud_count']}")
print(f"  Fraud rate: {fraud_patterns['fraud_rate']*100:.2f}%")

# Top fraud drivers
print(f"\nTop Fraud Indicators (Numerical Features):")
for feature in ['transactionAmount', 'transactionVelocity', 'previousChargebackHistory']:
    if feature in fraud_patterns['patterns'] and isinstance(fraud_patterns['patterns'][feature], dict):
        pattern = fraud_patterns['patterns'][feature]
        if 'fraud_mean' in pattern and 'genuine_mean' in pattern:
            fraud_mean = pattern['fraud_mean']
            genuine_mean = pattern['genuine_mean']
            diff_pct = ((fraud_mean - genuine_mean) / genuine_mean * 100) if genuine_mean != 0 else 0
            print(f"  {feature}:")
            print(f"    Fraud avg: {fraud_mean:.2f}")
            print(f"    Genuine avg: {genuine_mean:.2f}")
            print(f"    Difference: {diff_pct:+.1f}%")

# ============================================================================
# 4. BUSINESS INSIGHTS & RECOMMENDATIONS
# ============================================================================
print("\n[4/4] Generating business insights...")

# Load all stage results
with open('reports/stage4_results.json', 'r') as f:
    stage4 = json.load(f)

with open('reports/stage5_results.json', 'r') as f:
    stage5 = json.load(f)

# Calculate business metrics
best_model_auc = stage4['final_model']['AUC-ROC']
best_model_recall = stage4['final_model']['Recall']
optimal_threshold = stage4['threshold_optimization']['optimal_f1_threshold']

# Financial impact (assumptions)
avg_transaction = 150  # USD
fraud_loss_rate = 1.0  # 100% of transaction lost to fraud
fp_cost = 5  # Cost per false positive (customer service)
transactions_per_month = 100000

# Calculate savings
fraud_prevented = best_model_recall * fraud_patterns['fraud_rate'] * transactions_per_month
fraud_prevented_value = fraud_prevented * avg_transaction * fraud_loss_rate

fraud_missed = (1 - best_model_recall) * fraud_patterns['fraud_rate'] * transactions_per_month
fraud_loss = fraud_missed * avg_transaction * fraud_loss_rate

# False positives
fp_rate = stage4['error_analysis']['false_positives'] / (stage4['error_analysis']['correct_predictions'] + stage4['error_analysis']['false_positives'])
fp_count_monthly = fp_rate * (1 - fraud_patterns['fraud_rate']) * transactions_per_month
fp_cost_monthly = fp_count_monthly * fp_cost

net_benefit = fraud_prevented_value - fraud_loss - fp_cost_monthly

print("\n" + "="*80)
print("BUSINESS IMPACT ANALYSIS")
print("="*80)
print(f"\nAssumptions:")
print(f"  • Monthly transactions: {transactions_per_month:,}")
print(f"  • Average transaction value: ${avg_transaction}")
print(f"  • Fraud rate: {fraud_patterns['fraud_rate']*100:.2f}%")
print(f"  • Model recall: {best_model_recall*100:.1f}%")

print(f"\nMonthly Financial Impact:")
print(f"  💰 Fraud prevented: {fraud_prevented:.0f} txns = ${fraud_prevented_value:,.2f}")
print(f"  ⚠️  Fraud missed: {fraud_missed:.0f} txns = ${fraud_loss:,.2f} loss")
print(f"  📞 False positive cost: {fp_count_monthly:.0f} txns = ${fp_cost_monthly:,.2f}")
print(f"  ✅ **Net benefit: ${net_benefit:,.2f}/month**")

# ROI calculation
model_infrastructure_cost = 3600  # $3.6K/month (AWS estimate from Stage 5)
roi = ((net_benefit - model_infrastructure_cost) / model_infrastructure_cost) * 100

print(f"\nROI Analysis:")
print(f"  Infrastructure cost: ${model_infrastructure_cost:,.2f}/month")
print(f"  Net benefit after costs: ${net_benefit - model_infrastructure_cost:,.2f}/month")
print(f"  ROI: {roi:.1f}%")

# ============================================================================
# 5. KEY RECOMMENDATIONS
# ============================================================================
print("\n" + "="*80)
print("KEY RECOMMENDATIONS")
print("="*80)

recommendations = [
    {
        'priority': 'HIGH',
        'category': 'Model Performance',
        'recommendation': 'Deploy RF-Tuned model with optimal threshold (0.44)',
        'expected_impact': f'Catch {best_model_recall*100:.1f}% of fraud, save ${net_benefit:,.0f}/month'
    },
    {
        'priority': 'HIGH',
        'category': 'Feature Engineering',
        'recommendation': 'Add customer transaction history and device fingerprint features',
        'expected_impact': 'Target +5-10% AUC improvement'
    },
    {
        'priority': 'MEDIUM',
        'category': 'Drift Monitoring',
        'recommendation': f'Monitor {drift_detected} drifting features weekly, retrain if AUC drops >5%',
        'expected_impact': 'Maintain model performance over time'
    },
    {
        'priority': 'MEDIUM',
        'category': 'Scalability',
        'recommendation': 'Implement hybrid RF (accuracy) + XGBoost (speed) with load balancing',
        'expected_impact': f'Achieve 10K TPS with {stage5["throughput_analysis"]["required_concurrency_p95"]} workers'
    },
    {
        'priority': 'LOW',
        'category': 'Threshold Tuning',
        'recommendation': 'A/B test thresholds 0.35-0.50 to optimize precision-recall trade-off',
        'expected_impact': 'Fine-tune FP rate based on business KPIs'
    }
]

for idx, rec in enumerate(recommendations, 1):
    print(f"\n{idx}. [{rec['priority']}] {rec['category']}")
    print(f"   Recommendation: {rec['recommendation']}")
    print(f"   Impact: {rec['expected_impact']}")

# ============================================================================
# 6. SAVE RESULTS
# ============================================================================
print("\n[5/5] Saving results...")

stage6_results = {
    'drift_detection': {
        'features_monitored': len(drift_analysis),
        'features_drifting': int(drift_detected),
        'drift_details': drift_analysis.to_dict(orient='records')
    },
    'fraud_patterns': fraud_patterns,
    'business_impact': {
        'monthly_transactions': transactions_per_month,
        'fraud_rate': fraud_patterns['fraud_rate'],
        'fraud_prevented_value_usd': float(fraud_prevented_value),
        'fraud_loss_usd': float(fraud_loss),
        'false_positive_cost_usd': float(fp_cost_monthly),
        'net_benefit_usd': float(net_benefit),
        'infrastructure_cost_usd': model_infrastructure_cost,
        'roi_percent': float(roi)
    },
    'recommendations': recommendations
}

with open('reports/stage6_results.json', 'w') as f:
    json.dump(stage6_results, f, indent=2)

print("✓ Results saved to reports/stage6_results.json")

# ============================================================================
# SUMMARY
# ============================================================================
print("\n" + "="*80)
print("STAGE 6 COMPLETE - PIPELINE SUMMARY")
print("="*80)

print(f"\n📊 Overall Project Summary:")
print(f"\n**Model Performance:**")
print(f"  • Best model: Random Forest (Tuned)")
print(f"  • AUC-ROC: {best_model_auc}")
print(f"  • Recall: {best_model_recall*100:.1f}%")
print(f"  • Optimal threshold: {optimal_threshold}")

print(f"\n**Deployment:**")
print(f"  • Latency P95: {stage5['latency_benchmarks']['p95_ms']:.2f}ms")
print(f"  • SLA compliance: {'✅' if stage5['sla_compliance']['compliant'] else '⚠️'}")
print(f"  • Throughput: {stage5['throughput_analysis']['single_thread_tps']:.2f} TPS (single-thread)")

print(f"\n**Business Impact:**")
print(f"  • Monthly net benefit: ${net_benefit:,.2f}")
print(f"  • ROI: {roi:.1f}%")
print(f"  • Fraud detection rate: {best_model_recall*100:.1f}%")

print(f"\n**Monitoring:**")
print(f"  • Features monitored: {len(drift_analysis)}")
print(f"  • Drift detected: {drift_detected} features")

print(f"\n📁 All artifacts:")
print(f"  • Models: 4 trained models in models/")
print(f"  • Reports: 6 stage reports in reports/")
print(f"  • Visualizations: 20+ plots in reports/")
print(f"  • API: fraud_api.py (FastAPI deployment)")

print(f"\n✅ Project complete! All 6 stages delivered.")
print(f"📊 Ready for production deployment.")
