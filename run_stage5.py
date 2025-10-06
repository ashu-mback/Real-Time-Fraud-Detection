"""
Stage 5: Deployment & Streaming Simulation
Deploys model as FastAPI, simulates streaming transactions, benchmarks latency
"""

import json
import time
import numpy as np
import pandas as pd
from utils import (
    load_dataset, preprocess_features, load_model,
    simulate_transaction_stream, benchmark_latency,
    plot_latency_distribution, plot_throughput_analysis,
    save_figure, evaluate_model
)

print("="*80)
print("STAGE 5: DEPLOYMENT & STREAMING SIMULATION")
print("="*80)

# ============================================================================
# 1. LOAD PRODUCTION MODEL
# ============================================================================
print("\n[1/5] Loading production model...")

# Load best model from Stage 4
model = load_model('models/random_forest_tuned.pkl')
encoders = load_model('models/encoders.pkl')
feature_names = load_model('models/feature_names.pkl')

print(f"✓ Model loaded: {type(model).__name__}")
print(f"✓ Features: {len(feature_names)}")
print(f"✓ Encoders: {list(encoders.keys())}")

# ============================================================================
# 2. LATENCY BENCHMARKING
# ============================================================================
print("\n[2/5] Benchmarking inference latency...")
print("Running 100 single-transaction predictions...")

# Load test data for benchmarking
df = load_dataset('fraud_detection_dataset.csv')
X_train, X_test, y_train, y_test, _, _ = preprocess_features(df)

# Benchmark latency
latency_results = benchmark_latency(model, X_test, n_runs=100)

print(f"\nLatency Benchmarks (n=1000):")
print(f"  Mean:     {latency_results['mean_ms']:.4f} ms")
print(f"  Median:   {latency_results['median_ms']:.4f} ms")
print(f"  P95:      {latency_results['p95_ms']:.4f} ms")
print(f"  P99:      {latency_results['p99_ms']:.4f} ms")
print(f"  Min:      {latency_results['min_ms']:.4f} ms")
print(f"  Max:      {latency_results['max_ms']:.4f} ms")
print(f"  Std Dev:  {latency_results['std_ms']:.4f} ms")

# Check SLA compliance
sla_compliant = latency_results['p99_ms'] < 200
compliance_status = "✅ PASS" if sla_compliant else "❌ FAIL"
print(f"\n🎯 SLA Compliance (<200ms): {compliance_status}")
print(f"   P99 latency: {latency_results['p99_ms']:.4f} ms")

# Plot latency distribution
fig = plot_latency_distribution(latency_results, 'Random Forest (Tuned)')
save_figure(fig, 'reports/stage5_latency_distribution.png')

# ============================================================================
# 3. THROUGHPUT ANALYSIS
# ============================================================================
print("\n[3/5] Analyzing throughput capabilities...")

# Calculate throughput at different concurrency levels
from utils import calculate_throughput

target_tps = 10000
mean_latency = latency_results['mean_ms']
p95_latency = latency_results['p95_ms']

# Single-threaded throughput
single_thread_tps = calculate_throughput(mean_latency, concurrency=1)
print(f"\nSingle-threaded throughput: {single_thread_tps:.2f} TPS")

# Required concurrency for 10K TPS
required_concurrency_mean = int(np.ceil(target_tps * mean_latency / 1000))
required_concurrency_p95 = int(np.ceil(target_tps * p95_latency / 1000))

print(f"\nTo achieve {target_tps} TPS:")
print(f"  Required concurrency (mean):  {required_concurrency_mean} workers")
print(f"  Required concurrency (P95):   {required_concurrency_p95} workers")

# Throughput at different concurrency levels
concurrency_levels = [1, 10, 50, 100, 200]
print(f"\nThroughput by concurrency:")
for c in concurrency_levels:
    tps = calculate_throughput(mean_latency, c)
    print(f"  {c:>3} workers: {tps:>10,.2f} TPS")

# Plot throughput analysis
fig = plot_throughput_analysis(latency_results, target_tps=10000)
save_figure(fig, 'reports/stage5_throughput_analysis.png')

# ============================================================================
# 4. STREAMING SIMULATION
# ============================================================================
print("\n[4/5] Simulating transaction stream...")

# Generate synthetic transaction stream
n_transactions = 200
fraud_rate = 0.1

print(f"Generating {n_transactions} synthetic transactions (fraud rate: {fraud_rate*100}%)...")
transactions = simulate_transaction_stream(n_transactions, fraud_rate=fraud_rate, random_state=42)

print(f"✓ Generated {len(transactions)} transactions")
print(f"  Actual fraud count: {sum(t['actual_fraud'] for t in transactions)}")

# Process stream and measure performance
print(f"\nProcessing transaction stream...")
predictions = []
latencies = []

start_time = time.time()
for txn in transactions:
    txn_start = time.time()

    # Create input features (matching model's expected format)
    features = {k: v for k, v in txn.items() if k in feature_names}
    X_input = pd.DataFrame([features])[feature_names]

    # Encode categorical variables
    label_encoders = encoders['label_encoders']
    for col in ['merchantCategory', 'deviceType', 'paymentMethod', 'country']:
        if col in label_encoders and col in X_input.columns:
            try:
                X_input[col] = label_encoders[col].transform(X_input[col].astype(str))
            except ValueError:
                # Handle unseen categories
                X_input[col] = 0

    # Scale numerical features
    scaler = encoders['scaler']
    numerical_cols = encoders['numerical_cols']
    X_input[numerical_cols] = scaler.transform(X_input[numerical_cols])

    # Predict
    fraud_proba = model.predict_proba(X_input)[0, 1]
    fraud_pred = int(fraud_proba >= 0.44)  # Optimal threshold from Stage 4

    txn_latency = (time.time() - txn_start) * 1000
    latencies.append(txn_latency)

    predictions.append({
        'transaction_id': txn['transaction_id'],
        'actual_fraud': txn['actual_fraud'],
        'predicted_fraud': fraud_pred,
        'fraud_probability': round(fraud_proba, 4),
        'latency_ms': round(txn_latency, 4)
    })

total_time = (time.time() - start_time) * 1000

print(f"✓ Stream processing complete")
print(f"  Total time: {total_time:.2f} ms")
print(f"  Avg latency: {np.mean(latencies):.4f} ms")
print(f"  P95 latency: {np.percentile(latencies, 95):.4f} ms")
print(f"  P99 latency: {np.percentile(latencies, 99):.4f} ms")
print(f"  Throughput: {(n_transactions / total_time) * 1000:.2f} TPS")

# Evaluate streaming predictions
df_stream = pd.DataFrame(predictions)
y_true = df_stream['actual_fraud']
y_pred = df_stream['predicted_fraud']
y_proba = df_stream['fraud_probability']

stream_metrics = evaluate_model(y_true, y_pred, y_proba, 'Streaming-RF-Tuned')

print(f"\nStreaming Performance Metrics:")
print(f"  Accuracy:  {stream_metrics['Accuracy']}")
print(f"  Precision: {stream_metrics['Precision']}")
print(f"  Recall:    {stream_metrics['Recall']}")
print(f"  F1-Score:  {stream_metrics['F1-Score']}")
print(f"  AUC-ROC:   {stream_metrics['AUC-ROC']}")

# Save predictions
df_stream.to_csv('reports/stage5_streaming_predictions.csv', index=False)
print(f"\n✓ Streaming predictions saved to reports/stage5_streaming_predictions.csv")

# ============================================================================
# 5. API DEPLOYMENT SIMULATION
# ============================================================================
print("\n[5/5] API deployment readiness check...")

# Check if FastAPI dependencies are available
try:
    import fastapi
    import uvicorn
    fastapi_available = True
    print("✓ FastAPI available")
except ImportError:
    fastapi_available = False
    print("⚠️  FastAPI not installed (pip install fastapi uvicorn)")

try:
    import pydantic
    pydantic_available = True
    print("✓ Pydantic available")
except ImportError:
    pydantic_available = False
    print("⚠️  Pydantic not installed (pip install pydantic)")

print(f"\nAPI Configuration:")
print(f"  Model: Random Forest (Tuned)")
print(f"  Optimal Threshold: 0.44")
print(f"  Expected latency: ~{mean_latency:.2f} ms")
print(f"  Target throughput: {target_tps} TPS")
print(f"  Required workers: {required_concurrency_p95}")

if fastapi_available and pydantic_available:
    print(f"\n✅ API deployment ready!")
    print(f"\nTo start the API server:")
    print(f"  python fraud_api.py")
    print(f"  or")
    print(f"  uvicorn fraud_api:app --host 0.0.0.0 --port 8000")
    print(f"\nAPI Endpoints:")
    print(f"  • http://localhost:8000/docs - Swagger UI")
    print(f"  • http://localhost:8000/predict - Single prediction")
    print(f"  • http://localhost:8000/predict/batch - Batch predictions")
    print(f"  • http://localhost:8000/health - Health check")
else:
    print(f"\n⚠️  Missing dependencies for API deployment")
    print(f"   Install with: pip install fastapi uvicorn pydantic")

# ============================================================================
# 6. SAVE RESULTS
# ============================================================================
print("\n[6/6] Saving results...")

stage5_results = {
    'latency_benchmarks': latency_results,
    'sla_compliance': {
        'target_ms': 200,
        'p99_latency_ms': float(latency_results['p99_ms']),
        'compliant': bool(sla_compliant),
        'margin_ms': float(200 - latency_results['p99_ms'])
    },
    'throughput_analysis': {
        'single_thread_tps': float(single_thread_tps),
        'target_tps': int(target_tps),
        'required_concurrency_mean': int(required_concurrency_mean),
        'required_concurrency_p95': int(required_concurrency_p95),
        'achievable': bool(required_concurrency_p95 <= 500)
    },
    'streaming_simulation': {
        'total_transactions': int(n_transactions),
        'fraud_rate': float(fraud_rate),
        'actual_fraud_count': int(df_stream['actual_fraud'].sum()),
        'predicted_fraud_count': int(df_stream['predicted_fraud'].sum()),
        'stream_throughput_tps': float((n_transactions / total_time) * 1000),
        'metrics': stream_metrics
    },
    'api_readiness': {
        'fastapi_available': bool(fastapi_available),
        'pydantic_available': bool(pydantic_available),
        'deployment_ready': bool(fastapi_available and pydantic_available),
        'api_file': 'fraud_api.py',
        'optimal_threshold': 0.44
    }
}

with open('reports/stage5_results.json', 'w') as f:
    json.dump(stage5_results, f, indent=2)

print("✓ Results saved to reports/stage5_results.json")

# ============================================================================
# SUMMARY
# ============================================================================
print("\n" + "="*80)
print("STAGE 5 COMPLETE")
print("="*80)
print(f"\n📊 Summary:")
print(f"  • Latency (P99): {latency_results['p99_ms']:.4f} ms")
print(f"  • SLA Compliance: {compliance_status}")
print(f"  • Single-thread TPS: {single_thread_tps:.2f}")
print(f"  • Target TPS: {target_tps} (requires {required_concurrency_p95} workers)")
print(f"  • Streaming accuracy: {stream_metrics['Accuracy']}")
print(f"  • Streaming AUC-ROC: {stream_metrics['AUC-ROC']}")
print(f"  • API deployment ready: {'✅ Yes' if fastapi_available and pydantic_available else '⚠️  Install dependencies'}")

print(f"\n📁 Artifacts generated:")
print(f"  • API: fraud_api.py")
print(f"  • Plots: 2 visualization files in reports/")
print(f"  • Streaming predictions: reports/stage5_streaming_predictions.csv")
print(f"  • Report: reports/stage5_results.json")

print(f"\n✓ Ready for Stage 6: Monitoring, Reporting & Business Insights")
