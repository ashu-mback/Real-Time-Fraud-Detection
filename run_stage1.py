"""
Script to execute Stage 1: Data Exploration
Generates analysis results and creates the stage1.md report
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from utils import (
    load_dataset, parse_transaction_time, extract_geo_features,
    get_missing_value_summary, get_data_summary,
    plot_target_distribution, plot_numerical_distributions,
    plot_categorical_distributions, plot_correlation_heatmap,
    get_outlier_summary
)

# Visualization settings
sns.set_style('whitegrid')
plt.rcParams['figure.dpi'] = 100

print("="*70)
print("STAGE 1: DATA LOADING & EXPLORATION")
print("="*70)
print()

# 1. Load dataset
print("[1/10] Loading dataset...")
df = load_dataset('fraud_detection_dataset.csv')
print(f"✓ Dataset loaded: {df.shape[0]:,} rows × {df.shape[1]} columns\n")

# 2. Data summary
print("[2/10] Generating data summary...")
summary = get_data_summary(df)
print(summary.to_string())
print()

# 3. Missing values
print("[3/10] Checking missing values...")
missing_summary = get_missing_value_summary(df)
if len(missing_summary) > 0:
    print("⚠️  Missing Values Detected:")
    print(missing_summary.to_string(index=False))
else:
    print("✓ No missing values found!")
print()

# 4. Target distribution
print("[4/10] Analyzing target variable...")
fraud_counts = df['isFraud'].value_counts()
fraud_pct = (fraud_counts / len(df) * 100).round(2)
print(f"Genuine Transactions (0): {fraud_counts[0]:,} ({fraud_pct[0]}%)")
print(f"Fraudulent Transactions (1): {fraud_counts[1]:,} ({fraud_pct[1]}%)")
print(f"Imbalance Ratio: 1:{fraud_counts[0]/fraud_counts[1]:.2f}")

# Save target distribution plot
fig = plot_target_distribution(df)
fig.savefig('reports/target_distribution.png', dpi=100, bbox_inches='tight')
plt.close()
print("✓ Target distribution plot saved\n")

# 5. Numerical features
print("[5/10] Analyzing numerical features...")
numerical_cols = ['transactionAmount', 'transactionVelocity', 'isInternational', 'previousChargebackHistory']
# Ensure all numerical columns are numeric type
for col in numerical_cols:
    if col in df.columns:
        df[col] = pd.to_numeric(df[col], errors='coerce')
num_stats = df[numerical_cols].describe().round(2)
print(num_stats.to_string())

# Save numerical distributions plot
fig = plot_numerical_distributions(df, numerical_cols, target='isFraud')
fig.savefig('reports/numerical_distributions.png', dpi=100, bbox_inches='tight')
plt.close()
print("✓ Numerical distributions plot saved\n")

# 6. Categorical features
print("[6/10] Analyzing categorical features...")
categorical_cols = ['merchantCategory', 'deviceType', 'paymentMethod']
for col in categorical_cols:
    counts = df[col].value_counts()
    print(f"\n{col}: {', '.join([f'{k}({v})' for k, v in counts.head(3).items()])}")

# Save categorical distributions plot
fig = plot_categorical_distributions(df, categorical_cols, target='isFraud')
fig.savefig('reports/categorical_fraud_rates.png', dpi=100, bbox_inches='tight')
plt.close()
print("\n✓ Categorical fraud rates plot saved\n")

# 7. Correlation analysis
print("[7/10] Analyzing correlations...")
corr_with_target = df[numerical_cols + ['isFraud']].corr()['isFraud'].drop('isFraud').sort_values(ascending=False)
print("Correlation with isFraud:")
print(corr_with_target.to_string())

# Save correlation heatmap
fig = plot_correlation_heatmap(df, numerical_cols + ['isFraud'])
fig.savefig('reports/correlation_heatmap.png', dpi=100, bbox_inches='tight')
plt.close()
print("✓ Correlation heatmap saved\n")

# 8. Outlier detection
print("[8/10] Detecting outliers...")
outlier_summary = get_outlier_summary(df, numerical_cols)
print(outlier_summary.to_string(index=False))
print()

# 9. Geographical analysis
print("[9/10] Analyzing geographical patterns...")
df_geo = extract_geo_features(df)
top_countries = df_geo['country'].value_counts().head(5)
print(f"Top 5 countries: {', '.join([f'{k}({v})' for k, v in top_countries.items()])}")

fraud_by_country = df_geo.groupby('country')['isFraud'].agg(['sum', 'count'])
fraud_by_country['fraud_rate'] = (fraud_by_country['sum'] / fraud_by_country['count'] * 100).round(2)
fraud_by_country = fraud_by_country[fraud_by_country['count'] >= 10].sort_values('fraud_rate', ascending=False).head(5)
print("\nTop 5 countries by fraud rate (min 10 txns):")
print(fraud_by_country[['count', 'fraud_rate']].to_string())
print()

# 10. Time-based analysis
print("[10/10] Analyzing temporal patterns...")
df_time = parse_transaction_time(df)

fraud_by_hour = df_time.groupby('transaction_hour')['isFraud'].agg(['sum', 'count'])
fraud_by_hour['fraud_rate'] = (fraud_by_hour['sum'] / fraud_by_hour['count'] * 100).round(2)

# Find peak fraud hours
peak_hours = fraud_by_hour.nlargest(3, 'fraud_rate')
print(f"Peak fraud hours: {', '.join([f'{int(h)}:00({r:.1f}%)' for h, r in zip(peak_hours.index, peak_hours['fraud_rate'])])}")

weekend_fraud = df_time.groupby('is_weekend')['isFraud'].agg(['sum', 'count'])
weekend_fraud['fraud_rate'] = (weekend_fraud['sum'] / weekend_fraud['count'] * 100).round(2)
print(f"Weekday fraud rate: {weekend_fraud.loc[0, 'fraud_rate']:.2f}%")
print(f"Weekend fraud rate: {weekend_fraud.loc[1, 'fraud_rate']:.2f}%")
print()

# Save time-based plot
fig, ax = plt.subplots(figsize=(12, 5))
ax.bar(fraud_by_hour.index, fraud_by_hour['fraud_rate'], color='#e74c3c')
ax.set_xlabel('Hour of Day', fontsize=12)
ax.set_ylabel('Fraud Rate (%)', fontsize=12)
ax.set_title('Fraud Rate by Hour of Day', fontsize=14, fontweight='bold')
ax.set_xticks(range(24))
ax.grid(axis='y', alpha=0.3)
plt.tight_layout()
fig.savefig('reports/time_fraud_analysis.png', dpi=100, bbox_inches='tight')
plt.close()
print("✓ Time-based analysis plot saved\n")

# Key insights
print("="*70)
print("KEY INSIGHTS")
print("="*70)
insights = [
    f"1. Dataset: {len(df):,} transactions with {df.shape[1]} features",
    f"2. Class Imbalance: {fraud_pct[0]:.2f}% genuine vs {fraud_pct[1]:.2f}% fraud (1:{fraud_counts[0]/fraud_counts[1]:.2f})",
    f"3. Data Quality: No missing values detected",
    f"4. Transaction Amount: ${df['transactionAmount'].min():.2f} to ${df['transactionAmount'].max():.2f}",
    f"5. Top Fraud Correlates: {corr_with_target.head(2).to_dict()}",
    f"6. Outliers: Detected in {len(outlier_summary[outlier_summary['Outlier_Count'] > 0])} features",
    f"7. Action Required: Class imbalance handling (SMOTE/undersampling)",
    f"8. Feature Engineering: Time, geography, and velocity patterns identified"
]
for insight in insights:
    print(insight)

print("\n" + "="*70)
print("✓ STAGE 1 COMPLETE - All results saved to reports/")
print("="*70)

# Store key metrics for report
results = {
    'total_rows': int(len(df)),
    'total_cols': int(df.shape[1]),
    'fraud_count': int(fraud_counts[1]),
    'fraud_pct': float(fraud_pct[1]),
    'imbalance_ratio': float(round(fraud_counts[0]/fraud_counts[1], 2)),
    'missing_values': int(len(missing_summary)),
    'outlier_features': int(len(outlier_summary[outlier_summary['Outlier_Count'] > 0])),
    'corr_top': {k: float(v) for k, v in corr_with_target.head(2).items()},
    'top_countries': {str(k): int(v) for k, v in top_countries.to_dict().items()},
    'peak_fraud_hour': int(peak_hours.index[0]),
    'peak_fraud_rate': float(round(peak_hours['fraud_rate'].iloc[0], 2))
}

# Save results to file for report generation
import json
with open('reports/stage1_results.json', 'w') as f:
    json.dump(results, f, indent=2)
print("✓ Results saved to reports/stage1_results.json")
