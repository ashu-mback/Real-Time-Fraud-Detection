"""
Streamlit Dashboard for Real-Time Fraud Detection System
Combines monitoring, model governance, and business insights
"""

import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import plotly.graph_objects as go
import plotly.express as px
from plotly.subplots import make_subplots
import json
from datetime import datetime, timedelta
import pickle
from pathlib import Path
import warnings
warnings.filterwarnings('ignore')

# Import utility functions
from utils import (
    load_model, get_feature_importance,
    detect_feature_drift, analyze_all_features_drift,
    generate_fraud_pattern_analysis
)
from sklearn.metrics import (
    confusion_matrix, classification_report, roc_auc_score,
    precision_score, recall_score, f1_score, roc_curve, precision_recall_curve
)

# ============================================================================
# PAGE CONFIGURATION
# ============================================================================

st.set_page_config(
    page_title="Fraud Detection Dashboard",
    page_icon="🛡️",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS
st.markdown("""
<style>
    .main-header {
        font-size: 3rem;
        font-weight: bold;
        color: #1f77b4;
        text-align: center;
        margin-bottom: 0.5rem;
    }
    .sub-header {
        font-size: 1.2rem;
        color: #666;
        text-align: center;
        margin-bottom: 2rem;
    }
    .metric-card {
        background-color: #f0f2f6;
        padding: 1rem;
        border-radius: 0.5rem;
        border-left: 4px solid #1f77b4;
    }
    .alert-danger {
        background-color: #ffebee;
        padding: 1rem;
        border-radius: 0.5rem;
        border-left: 4px solid #e74c3c;
        margin: 1rem 0;
    }
    .alert-warning {
        background-color: #fff3e0;
        padding: 1rem;
        border-radius: 0.5rem;
        border-left: 4px solid #ff9800;
        margin: 1rem 0;
    }
    .alert-success {
        background-color: #e8f5e9;
        padding: 1rem;
        border-radius: 0.5rem;
        border-left: 4px solid #4caf50;
        margin: 1rem 0;
    }
    .stTabs [data-baseweb="tab-list"] {
        gap: 24px;
    }
    .stTabs [data-baseweb="tab"] {
        height: 50px;
        padding: 0px 24px;
        background-color: #f0f2f6;
        border-radius: 4px 4px 0px 0px;
    }
</style>
""", unsafe_allow_html=True)

# ============================================================================
# DATA LOADING & CACHING
# ============================================================================

@st.cache_data
def load_streaming_data():
    """Load streaming predictions from Stage 5"""
    try:
        df = pd.read_csv('reports/stage5_streaming_predictions.csv')
        # Add synthetic timestamp if not present
        if 'timestamp' not in df.columns:
            df['timestamp'] = pd.date_range(end=pd.Timestamp.now(), periods=len(df), freq='1s')
        else:
            df['timestamp'] = pd.to_datetime(df['timestamp'])
        return df
    except FileNotFoundError:
        st.warning("Stage 5 streaming data not found. Generating sample data...")
        return generate_sample_streaming_data()

@st.cache_data
def load_stage_results():
    """Load results from all stages"""
    results = {}
    for stage in range(1, 7):
        try:
            with open(f'reports/stage{stage}_results.json', 'r') as f:
                results[f'stage{stage}'] = json.load(f)
        except FileNotFoundError:
            pass
    return results

@st.cache_resource
def load_trained_model():
    """Load the trained model and artifacts"""
    try:
        model = load_model('models/random_forest_tuned.pkl')
        with open('models/encoders.pkl', 'rb') as f:
            encoders = pickle.load(f)
        with open('models/feature_names.pkl', 'rb') as f:
            feature_names = pickle.load(f)
        return model, encoders, feature_names
    except Exception as e:
        st.error(f"Error loading model: {e}")
        return None, None, None

@st.cache_data
def load_test_data():
    """Load test data for drift analysis"""
    try:
        df = pd.read_csv('fraud_detection_dataset.csv')
        return df
    except FileNotFoundError:
        return None

def generate_sample_streaming_data(n_transactions=1000):
    """Generate sample streaming data if Stage 5 data not available"""
    np.random.seed(42)

    timestamps = [datetime.now() - timedelta(hours=i/100) for i in range(n_transactions)]

    data = {
        'timestamp': timestamps,
        'transaction_id': [f'TXN_{i:06d}' for i in range(n_transactions)],
        'actual_fraud': np.random.choice([0, 1], n_transactions, p=[0.9, 0.1]),
        'predicted_fraud': np.random.choice([0, 1], n_transactions, p=[0.88, 0.12]),
        'fraud_probability': np.random.beta(2, 5, n_transactions),
        'latency_ms': np.random.gamma(2, 0.5, n_transactions),
        'device_type': np.random.choice(['Mobile', 'Web', 'POS'], n_transactions),
        'country': np.random.choice(['USA', 'UK', 'India', 'China', 'Brazil'], n_transactions),
        'transaction_amount': np.random.lognormal(6, 1.5, n_transactions),
        'merchant_category': np.random.choice(['Retail', 'Food', 'Travel', 'Others'], n_transactions)
    }

    df = pd.DataFrame(data)
    df['latency_ms'] = df['latency_ms'].clip(0.1, 50)
    return df

def calculate_psi(expected, actual, buckets=10):
    """Calculate Population Stability Index (PSI)"""
    def scale_range(input_data, min_val, max_val):
        input_data = np.array(input_data)
        input_data[input_data == np.inf] = max_val
        input_data[input_data == -np.inf] = min_val
        return input_data

    expected = scale_range(expected, np.nanmin(expected), np.nanmax(expected))
    actual = scale_range(actual, np.nanmin(actual), np.nanmax(actual))

    breakpoints = np.linspace(np.min(expected), np.max(expected), buckets + 1)
    breakpoints[0] = -np.inf
    breakpoints[-1] = np.inf

    expected_percents = np.histogram(expected, breakpoints)[0] / len(expected)
    actual_percents = np.histogram(actual, breakpoints)[0] / len(actual)

    # Avoid division by zero
    expected_percents = np.where(expected_percents == 0, 0.0001, expected_percents)
    actual_percents = np.where(actual_percents == 0, 0.0001, actual_percents)

    psi_value = np.sum((actual_percents - expected_percents) * np.log(actual_percents / expected_percents))

    return psi_value

# ============================================================================
# SIDEBAR - FILTERS & SETTINGS
# ============================================================================

def render_sidebar():
    """Render sidebar with filters and settings"""
    st.sidebar.markdown("## 🎛️ Filters & Settings")

    # Time window filter
    st.sidebar.markdown("### 📅 Time Window")
    time_window = st.sidebar.selectbox(
        "Select Time Range",
        ["Last 1 Hour", "Last 6 Hours", "Last 24 Hours", "Last 7 Days", "All Time"],
        index=2
    )

    # Device type filter
    st.sidebar.markdown("### 📱 Device Type")
    device_types = st.sidebar.multiselect(
        "Filter by Device",
        ["Mobile", "Web", "POS"],
        default=["Mobile", "Web", "POS"]
    )

    # Region filter
    st.sidebar.markdown("### 🌍 Region")
    regions = st.sidebar.multiselect(
        "Filter by Country",
        ["USA", "UK", "India", "China", "Brazil", "All"],
        default=["All"]
    )

    # Merchant category filter
    st.sidebar.markdown("### 🏪 Merchant Category")
    categories = st.sidebar.multiselect(
        "Filter by Category",
        ["Retail", "Food", "Travel", "Others"],
        default=["Retail", "Food", "Travel", "Others"]
    )

    st.sidebar.markdown("---")

    # Alert thresholds
    st.sidebar.markdown("### 🚨 Alert Thresholds")

    fp_threshold = st.sidebar.slider(
        "False Positive Rate (%)",
        min_value=0,
        max_value=50,
        value=20,
        help="Alert if FP rate exceeds this threshold"
    )

    latency_threshold = st.sidebar.slider(
        "Latency P95 (ms)",
        min_value=0,
        max_value=200,
        value=100,
        help="Alert if P95 latency exceeds this threshold"
    )

    drift_threshold = st.sidebar.slider(
        "Drift PSI Threshold",
        min_value=0.0,
        max_value=0.5,
        value=0.2,
        step=0.05,
        help="Alert if PSI exceeds this threshold"
    )

    st.sidebar.markdown("---")

    # Refresh settings
    auto_refresh = st.sidebar.checkbox("Auto-refresh (every 30s)", value=False)

    if st.sidebar.button("🔄 Refresh Now"):
        st.cache_data.clear()
        st.rerun()

    return {
        'time_window': time_window,
        'device_types': device_types,
        'regions': regions,
        'categories': categories,
        'fp_threshold': fp_threshold,
        'latency_threshold': latency_threshold,
        'drift_threshold': drift_threshold,
        'auto_refresh': auto_refresh
    }

# ============================================================================
# MAIN DASHBOARD SECTIONS
# ============================================================================

def render_header():
    """Render dashboard header"""
    st.markdown('<div class="main-header">🛡️ Fraud Detection Dashboard</div>', unsafe_allow_html=True)
    st.markdown('<div class="sub-header">Real-Time Monitoring & Business Intelligence</div>', unsafe_allow_html=True)

    col1, col2, col3 = st.columns([2, 2, 1])
    with col1:
        st.info(f"📅 Last Updated: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    with col2:
        st.success("✅ Model Status: Active")
    with col3:
        st.metric("Model", "RF-Tuned v1.0")

def apply_filters(df, filters):
    """Apply filters to streaming data"""
    filtered_df = df.copy()

    # Time window filter
    time_map = {
        "Last 1 Hour": 1,
        "Last 6 Hours": 6,
        "Last 24 Hours": 24,
        "Last 7 Days": 168,
        "All Time": None
    }

    hours = time_map[filters['time_window']]
    if hours is not None:
        cutoff = datetime.now() - timedelta(hours=hours)
        filtered_df = filtered_df[filtered_df['timestamp'] >= cutoff]

    # Device type filter (only if column exists)
    if filters['device_types'] and 'device_type' in filtered_df.columns:
        filtered_df = filtered_df[filtered_df['device_type'].isin(filters['device_types'])]

    # Region filter (only if column exists)
    if 'All' not in filters['regions'] and filters['regions'] and 'country' in filtered_df.columns:
        filtered_df = filtered_df[filtered_df['country'].isin(filters['regions'])]

    # Merchant category filter (only if column exists)
    if filters['categories'] and 'merchant_category' in filtered_df.columns:
        filtered_df = filtered_df[filtered_df['merchant_category'].isin(filters['categories'])]

    return filtered_df

def render_real_time_metrics(df, filters):
    """Render real-time metrics section"""
    st.markdown("## 📊 Real-Time Metrics")

    # Calculate metrics
    total_txns = len(df)
    fraud_count = df['predicted_fraud'].sum()
    fraud_rate = (fraud_count / total_txns * 100) if total_txns > 0 else 0

    avg_latency = df['latency_ms'].mean()
    p95_latency = df['latency_ms'].quantile(0.95)

    # Calculate confusion matrix components
    if 'actual_fraud' in df.columns:
        tp = ((df['predicted_fraud'] == 1) & (df['actual_fraud'] == 1)).sum()
        fp = ((df['predicted_fraud'] == 1) & (df['actual_fraud'] == 0)).sum()
        tn = ((df['predicted_fraud'] == 0) & (df['actual_fraud'] == 0)).sum()
        fn = ((df['predicted_fraud'] == 0) & (df['actual_fraud'] == 1)).sum()

        precision = tp / (tp + fp) if (tp + fp) > 0 else 0
        recall = tp / (tp + fn) if (tp + fn) > 0 else 0
        fp_rate = fp / (fp + tn) if (fp + tn) > 0 else 0
        fn_rate = fn / (fn + tp) if (fn + tp) > 0 else 0
    else:
        tp, fp, tn, fn = 0, 0, 0, 0
        precision, recall, fp_rate, fn_rate = 0, 0, 0, 0

    # Display metrics in columns
    col1, col2, col3, col4, col5 = st.columns(5)

    with col1:
        st.metric(
            "Total Transactions",
            f"{total_txns:,}",
            delta=f"{len(df[df['timestamp'] >= datetime.now() - timedelta(hours=1)])} (1h)"
        )

    with col2:
        st.metric(
            "Fraud Detected",
            f"{fraud_count:,}",
            delta=f"{fraud_rate:.2f}%"
        )

    with col3:
        st.metric(
            "Avg Latency",
            f"{avg_latency:.2f} ms",
            delta=f"P95: {p95_latency:.2f} ms"
        )

    with col4:
        st.metric(
            "Precision",
            f"{precision:.2%}",
            delta=f"Recall: {recall:.2%}"
        )

    with col5:
        fp_rate_pct = fp_rate * 100
        delta_color = "inverse" if fp_rate_pct > filters['fp_threshold'] else "normal"
        st.metric(
            "False Positive Rate",
            f"{fp_rate_pct:.2f}%",
            delta=f"FN: {fn_rate*100:.2f}%"
        )

    # Alert checks
    alerts = []
    if fp_rate_pct > filters['fp_threshold']:
        alerts.append(("danger", f"⚠️ False Positive Rate ({fp_rate_pct:.2f}%) exceeds threshold ({filters['fp_threshold']}%)"))

    if p95_latency > filters['latency_threshold']:
        alerts.append(("danger", f"⚠️ P95 Latency ({p95_latency:.2f}ms) exceeds threshold ({filters['latency_threshold']}ms)"))

    if not alerts:
        st.markdown('<div class="alert-success">✅ All metrics within acceptable thresholds</div>', unsafe_allow_html=True)
    else:
        for alert_type, message in alerts:
            st.markdown(f'<div class="alert-{alert_type}">{message}</div>', unsafe_allow_html=True)

    # Detailed metrics table
    with st.expander("📋 Detailed Metrics Breakdown"):
        col1, col2 = st.columns(2)

        with col1:
            st.markdown("### Confusion Matrix")
            metrics_df = pd.DataFrame({
                'Metric': ['True Positives (TP)', 'False Positives (FP)',
                          'True Negatives (TN)', 'False Negatives (FN)'],
                'Count': [tp, fp, tn, fn]
            })
            st.dataframe(metrics_df, use_container_width=True)

        with col2:
            st.markdown("### Performance Rates")
            rates_df = pd.DataFrame({
                'Metric': ['Precision', 'Recall', 'FP Rate', 'FN Rate'],
                'Value': [f"{precision:.2%}", f"{recall:.2%}",
                         f"{fp_rate:.2%}", f"{fn_rate:.2%}"]
            })
            st.dataframe(rates_df, use_container_width=True)

def render_model_performance(df):
    """Render model performance visualizations"""
    st.markdown("## 🎯 Model Performance")

    if 'actual_fraud' not in df.columns:
        st.warning("Actual fraud labels not available for performance evaluation")
        return

    y_true = df['actual_fraud'].values
    y_pred = df['predicted_fraud'].values
    y_prob = df['fraud_probability'].values

    # Calculate metrics
    precision = precision_score(y_true, y_pred, zero_division=0)
    recall = recall_score(y_true, y_pred, zero_division=0)
    f1 = f1_score(y_true, y_pred, zero_division=0)

    try:
        auc_roc = roc_auc_score(y_true, y_prob)
    except:
        auc_roc = 0.0

    # Metrics summary
    col1, col2, col3, col4 = st.columns(4)
    with col1:
        st.metric("Precision", f"{precision:.4f}")
    with col2:
        st.metric("Recall", f"{recall:.4f}")
    with col3:
        st.metric("F1-Score", f"{f1:.4f}")
    with col4:
        st.metric("AUC-ROC", f"{auc_roc:.4f}")

    # Visualizations
    col1, col2 = st.columns(2)

    with col1:
        # Confusion Matrix
        cm = confusion_matrix(y_true, y_pred)

        fig = go.Figure(data=go.Heatmap(
            z=cm,
            x=['Predicted Genuine', 'Predicted Fraud'],
            y=['Actual Genuine', 'Actual Fraud'],
            text=cm,
            texttemplate='%{text}',
            textfont={"size": 20},
            colorscale='Blues'
        ))

        fig.update_layout(
            title='Confusion Matrix',
            xaxis_title='Predicted',
            yaxis_title='Actual',
            height=400
        )

        st.plotly_chart(fig, use_container_width=True)

    with col2:
        # ROC Curve
        fpr, tpr, _ = roc_curve(y_true, y_prob)

        fig = go.Figure()
        fig.add_trace(go.Scatter(
            x=fpr, y=tpr,
            mode='lines',
            name=f'ROC (AUC={auc_roc:.4f})',
            line=dict(color='#1f77b4', width=2)
        ))
        fig.add_trace(go.Scatter(
            x=[0, 1], y=[0, 1],
            mode='lines',
            name='Random Classifier',
            line=dict(color='gray', width=1, dash='dash')
        ))

        fig.update_layout(
            title='ROC Curve',
            xaxis_title='False Positive Rate',
            yaxis_title='True Positive Rate',
            height=400,
            showlegend=True
        )

        st.plotly_chart(fig, use_container_width=True)

    # Precision-Recall Curve
    precision_curve, recall_curve, _ = precision_recall_curve(y_true, y_prob)

    fig = go.Figure()
    fig.add_trace(go.Scatter(
        x=recall_curve, y=precision_curve,
        mode='lines',
        fill='tozeroy',
        name='Precision-Recall',
        line=dict(color='#2ca02c', width=2)
    ))

    fig.update_layout(
        title='Precision-Recall Curve',
        xaxis_title='Recall',
        yaxis_title='Precision',
        height=400
    )

    st.plotly_chart(fig, use_container_width=True)

def render_drift_detection(df, filters):
    """Render drift detection section"""
    st.markdown("## 🔍 Drift Detection & Monitoring")

    # Load test data for comparison
    test_data = load_test_data()

    if test_data is None:
        st.warning("Test data not available for drift analysis")
        return

    # Calculate PSI for key features
    numerical_features = ['transaction_amount', 'latency_ms']

    psi_results = []

    for feature in numerical_features:
        if feature in df.columns and feature in test_data.columns:
            expected = test_data[feature].dropna().values
            actual = df[feature].dropna().values

            if len(expected) > 0 and len(actual) > 0:
                psi = calculate_psi(expected, actual)

                # Determine drift status
                if psi < 0.1:
                    status = "✅ No Drift"
                    color = "green"
                elif psi < 0.2:
                    status = "⚠️ Minor Drift"
                    color = "orange"
                else:
                    status = "🚨 Major Drift"
                    color = "red"

                psi_results.append({
                    'Feature': feature,
                    'PSI': psi,
                    'Status': status,
                    'Color': color
                })

    # Check if we have any PSI results
    if not psi_results:
        st.info("No numerical features available for drift detection in the current data.")
        return

    # Display PSI results
    col1, col2 = st.columns([1, 2])

    with col1:
        st.markdown("### PSI Summary")
        for result in psi_results:
            st.metric(
                result['Feature'],
                f"{result['PSI']:.4f}",
                delta=result['Status']
            )

    with col2:
        # PSI bar chart
        psi_df = pd.DataFrame(psi_results)

        fig = go.Figure()

        fig.add_trace(go.Bar(
            x=psi_df['Feature'],
            y=psi_df['PSI'],
            marker_color=psi_df['Color'],
            text=psi_df['PSI'].round(4),
            textposition='auto'
        ))

        fig.add_hline(y=0.1, line_dash="dash", line_color="green",
                     annotation_text="Low Threshold (0.1)")
        fig.add_hline(y=0.2, line_dash="dash", line_color="orange",
                     annotation_text="High Threshold (0.2)")

        fig.update_layout(
            title='Population Stability Index (PSI)',
            xaxis_title='Feature',
            yaxis_title='PSI Value',
            height=400,
            showlegend=False
        )

        st.plotly_chart(fig, use_container_width=True)

    # Check for drift alerts
    drift_alerts = [r for r in psi_results if r['PSI'] > filters['drift_threshold']]

    if drift_alerts:
        alert_msg = f"⚠️ {len(drift_alerts)} feature(s) showing drift above threshold ({filters['drift_threshold']:.2f}): "
        alert_msg += ", ".join([r['Feature'] for r in drift_alerts])
        st.markdown(f'<div class="alert-warning">{alert_msg}</div>', unsafe_allow_html=True)
    else:
        st.markdown('<div class="alert-success">✅ No significant drift detected</div>', unsafe_allow_html=True)

    # Feature distribution comparison
    st.markdown("### Feature Distribution Comparison")

    selected_feature = st.selectbox(
        "Select feature to compare",
        numerical_features
    )

    if selected_feature in df.columns and selected_feature in test_data.columns:
        fig = go.Figure()

        fig.add_trace(go.Histogram(
            x=test_data[selected_feature],
            name='Reference (Training)',
            opacity=0.6,
            marker_color='blue',
            nbinsx=30
        ))

        fig.add_trace(go.Histogram(
            x=df[selected_feature],
            name='Current (Production)',
            opacity=0.6,
            marker_color='red',
            nbinsx=30
        ))

        fig.update_layout(
            title=f'Distribution Comparison: {selected_feature}',
            xaxis_title=selected_feature,
            yaxis_title='Frequency',
            barmode='overlay',
            height=400
        )

        st.plotly_chart(fig, use_container_width=True)

def render_business_insights(df, model, feature_names):
    """Render business insights section"""
    st.markdown("## 💼 Business Insights & Analytics")

    # Fraud trends over time
    st.markdown("### 📈 Fraud Trends Over Time")

    df_sorted = df.sort_values('timestamp')
    df_sorted['hour'] = df_sorted['timestamp'].dt.floor('H')

    hourly_stats = df_sorted.groupby('hour').agg({
        'predicted_fraud': ['sum', 'count'],
        'fraud_probability': 'mean'
    }).reset_index()

    hourly_stats.columns = ['hour', 'fraud_count', 'total_count', 'avg_probability']
    hourly_stats['fraud_rate'] = (hourly_stats['fraud_count'] / hourly_stats['total_count'] * 100)

    fig = make_subplots(
        rows=2, cols=1,
        subplot_titles=('Fraud Count Over Time', 'Fraud Rate Over Time'),
        vertical_spacing=0.15
    )

    fig.add_trace(
        go.Scatter(x=hourly_stats['hour'], y=hourly_stats['fraud_count'],
                  mode='lines+markers', name='Fraud Count',
                  line=dict(color='#e74c3c', width=2)),
        row=1, col=1
    )

    fig.add_trace(
        go.Scatter(x=hourly_stats['hour'], y=hourly_stats['fraud_rate'],
                  mode='lines+markers', name='Fraud Rate (%)',
                  line=dict(color='#ff9800', width=2)),
        row=2, col=1
    )

    fig.update_xaxes(title_text="Time", row=2, col=1)
    fig.update_yaxes(title_text="Count", row=1, col=1)
    fig.update_yaxes(title_text="Rate (%)", row=2, col=1)

    fig.update_layout(height=600, showlegend=False)

    st.plotly_chart(fig, use_container_width=True)

    # High-risk analysis
    col1, col2 = st.columns(2)

    with col1:
        st.markdown("### 🚨 High-Risk Devices")

        if 'device_type' in df.columns:
            device_risk = df.groupby('device_type').agg({
                'predicted_fraud': 'sum',
                'transaction_id': 'count'
            }).reset_index()

            device_risk.columns = ['Device', 'Fraud Count', 'Total Transactions']
            device_risk['Fraud Rate (%)'] = (device_risk['Fraud Count'] / device_risk['Total Transactions'] * 100).round(2)
            device_risk = device_risk.sort_values('Fraud Rate (%)', ascending=False)

            fig = go.Figure(data=[
                go.Bar(x=device_risk['Device'], y=device_risk['Fraud Rate (%)'],
                      marker_color=['#e74c3c' if x > 15 else '#3498db' for x in device_risk['Fraud Rate (%)']],
                      text=device_risk['Fraud Rate (%)'],
                      texttemplate='%{text:.1f}%',
                      textposition='outside')
            ])

            fig.update_layout(
                title='Fraud Rate by Device Type',
                xaxis_title='Device Type',
                yaxis_title='Fraud Rate (%)',
                height=350
            )

            st.plotly_chart(fig, use_container_width=True)
        else:
            st.info("Device type data not available in streaming predictions.")

    with col2:
        st.markdown("### 🌍 High-Risk Regions")

        if 'country' in df.columns:
            region_risk = df.groupby('country').agg({
                'predicted_fraud': 'sum',
                'transaction_id': 'count'
            }).reset_index()

            region_risk.columns = ['Country', 'Fraud Count', 'Total Transactions']
            region_risk['Fraud Rate (%)'] = (region_risk['Fraud Count'] / region_risk['Total Transactions'] * 100).round(2)
            region_risk = region_risk.sort_values('Fraud Rate (%)', ascending=False)

            fig = go.Figure(data=[
                go.Bar(x=region_risk['Country'], y=region_risk['Fraud Rate (%)'],
                      marker_color=['#e74c3c' if x > 15 else '#2ecc71' for x in region_risk['Fraud Rate (%)']],
                      text=region_risk['Fraud Rate (%)'],
                      texttemplate='%{text:.1f}%',
                      textposition='outside')
            ])

            fig.update_layout(
                title='Fraud Rate by Country',
                xaxis_title='Country',
                yaxis_title='Fraud Rate (%)',
                height=350
            )

            st.plotly_chart(fig, use_container_width=True)
        else:
            st.info("Country data not available in streaming predictions.")

    # Merchant category analysis
    st.markdown("### 🏪 Fraud by Merchant Category")

    if 'merchant_category' in df.columns:
        agg_dict = {
            'predicted_fraud': 'sum',
            'transaction_id': 'count'
        }
        if 'transaction_amount' in df.columns:
            agg_dict['transaction_amount'] = 'mean'

        merchant_risk = df.groupby('merchant_category').agg(agg_dict).reset_index()

        cols = ['Category', 'Fraud Count', 'Total Transactions']
        if 'transaction_amount' in df.columns:
            cols.append('Avg Amount')
        merchant_risk.columns = cols
        merchant_risk['Fraud Rate (%)'] = (merchant_risk['Fraud Count'] / merchant_risk['Total Transactions'] * 100).round(2)

        st.dataframe(
            merchant_risk.sort_values('Fraud Rate (%)', ascending=False).style.background_gradient(
                subset=['Fraud Rate (%)'], cmap='Reds'
            ),
            use_container_width=True
        )
    else:
        st.info("Merchant category data not available in streaming predictions.")

    # Feature importance
    if model is not None and feature_names is not None:
        st.markdown("### 🎯 Feature Importance")

        importance_df = get_feature_importance(model, feature_names, top_n=10)

        if importance_df is not None:
            if 'Importance' in importance_df.columns:
                fig = go.Figure(go.Bar(
                    x=importance_df['Importance'],
                    y=importance_df['Feature'],
                    orientation='h',
                    marker_color='#3498db'
                ))

                fig.update_layout(
                    title='Top 10 Most Important Features',
                    xaxis_title='Importance',
                    yaxis_title='Feature',
                    height=400,
                    yaxis={'categoryorder': 'total ascending'}
                )

                st.plotly_chart(fig, use_container_width=True)

def render_export_section(df, filters):
    """Render export functionality"""
    st.markdown("## 📥 Export & Reports")

    col1, col2, col3 = st.columns(3)

    with col1:
        st.markdown("### CSV Export")
        csv = df.to_csv(index=False)
        st.download_button(
            label="📄 Download Transaction Data (CSV)",
            data=csv,
            file_name=f"fraud_transactions_{datetime.now().strftime('%Y%m%d_%H%M%S')}.csv",
            mime="text/csv"
        )

    with col2:
        st.markdown("### JSON Export")

        summary_data = {
            'generated_at': datetime.now().isoformat(),
            'time_window': filters['time_window'],
            'total_transactions': len(df),
            'fraud_detected': int(df['predicted_fraud'].sum()),
            'fraud_rate': float(df['predicted_fraud'].sum() / len(df) * 100) if len(df) > 0 else 0,
            'avg_latency_ms': float(df['latency_ms'].mean()),
            'p95_latency_ms': float(df['latency_ms'].quantile(0.95)),
        }

        json_str = json.dumps(summary_data, indent=2)
        st.download_button(
            label="📊 Download Summary (JSON)",
            data=json_str,
            file_name=f"fraud_summary_{datetime.now().strftime('%Y%m%d_%H%M%S')}.json",
            mime="application/json"
        )

    with col3:
        st.markdown("### Executive Summary")

        if st.button("📑 Generate Executive Summary"):
            generate_executive_summary(df, filters)

def generate_executive_summary(df, filters):
    """Generate executive summary"""
    st.markdown("---")
    st.markdown("## 📋 Executive Summary - Fraud Detection System")
    st.markdown(f"**Report Generated:** {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    st.markdown(f"**Time Period:** {filters['time_window']}")

    # Key metrics
    total_txns = len(df)
    fraud_count = df['predicted_fraud'].sum()
    fraud_rate = (fraud_count / total_txns * 100) if total_txns > 0 else 0

    col1, col2, col3 = st.columns(3)

    with col1:
        st.markdown("### 📊 Volume Metrics")
        st.markdown(f"- **Total Transactions:** {total_txns:,}")
        st.markdown(f"- **Fraudulent Transactions:** {fraud_count:,}")
        st.markdown(f"- **Fraud Rate:** {fraud_rate:.2f}%")

    with col2:
        st.markdown("### ⚡ Performance Metrics")
        st.markdown(f"- **Avg Latency:** {df['latency_ms'].mean():.2f}ms")
        st.markdown(f"- **P95 Latency:** {df['latency_ms'].quantile(0.95):.2f}ms")
        st.markdown(f"- **P99 Latency:** {df['latency_ms'].quantile(0.99):.2f}ms")

    with col3:
        if 'actual_fraud' in df.columns:
            precision = precision_score(df['actual_fraud'], df['predicted_fraud'], zero_division=0)
            recall = recall_score(df['actual_fraud'], df['predicted_fraud'], zero_division=0)

            st.markdown("### 🎯 Model Quality")
            st.markdown(f"- **Precision:** {precision:.2%}")
            st.markdown(f"- **Recall:** {recall:.2%}")
            st.markdown(f"- **F1-Score:** {f1_score(df['actual_fraud'], df['predicted_fraud'], zero_division=0):.2%}")

    # Recommendations
    st.markdown("### 💡 Key Recommendations")

    # High-risk devices
    device_risk = df.groupby('device_type')['predicted_fraud'].mean().sort_values(ascending=False)
    if len(device_risk) > 0:
        highest_risk_device = device_risk.index[0]
        st.markdown(f"1. **Enhanced monitoring recommended for {highest_risk_device} devices** (highest fraud rate: {device_risk.iloc[0]*100:.1f}%)")

    # High-risk regions
    region_risk = df.groupby('country')['predicted_fraud'].mean().sort_values(ascending=False)
    if len(region_risk) > 0:
        highest_risk_region = region_risk.index[0]
        st.markdown(f"2. **Increased scrutiny for transactions from {highest_risk_region}** (fraud rate: {region_risk.iloc[0]*100:.1f}%)")

    # Performance check
    p95_latency = df['latency_ms'].quantile(0.95)
    if p95_latency < 200:
        st.markdown(f"3. **System performance is excellent** (P95 latency: {p95_latency:.2f}ms, well below 200ms SLA)")
    else:
        st.markdown(f"3. **⚠️ System latency requires attention** (P95 latency: {p95_latency:.2f}ms, exceeds 200ms SLA)")

    st.markdown("---")

# ============================================================================
# MAIN APPLICATION
# ============================================================================

def main():
    """Main application logic"""

    # Render header
    render_header()

    # Render sidebar and get filters
    filters = render_sidebar()

    # Load data
    with st.spinner("Loading data..."):
        streaming_df = load_streaming_data()
        stage_results = load_stage_results()
        model, encoders, feature_names = load_trained_model()

    # Apply filters
    filtered_df = apply_filters(streaming_df, filters)

    if len(filtered_df) == 0:
        st.warning("No transactions match the selected filters. Please adjust your filter criteria.")
        return

    # Create tabs
    tab1, tab2, tab3, tab4, tab5 = st.tabs([
        "📊 Real-Time Metrics",
        "🎯 Model Performance",
        "🔍 Drift Detection",
        "💼 Business Insights",
        "📥 Export & Reports"
    ])

    with tab1:
        render_real_time_metrics(filtered_df, filters)

    with tab2:
        render_model_performance(filtered_df)

    with tab3:
        render_drift_detection(filtered_df, filters)

    with tab4:
        render_business_insights(filtered_df, model, feature_names)

    with tab5:
        render_export_section(filtered_df, filters)

    # Auto-refresh
    if filters['auto_refresh']:
        import time
        time.sleep(30)
        st.rerun()

if __name__ == "__main__":
    main()
