# Fraud Detection Dashboard - User Guide

## Overview

The Fraud Detection Dashboard is a comprehensive Streamlit application that provides real-time monitoring, model governance, and business intelligence for the fraud detection system. It combines Stage 5 (Monitoring & Model Governance) and Stage 6 (Business Insights & Reporting) requirements into a single interactive interface.

## Features

### 1. **Real-Time Metrics** 📊
- Total transaction count with 1-hour delta
- Fraud detection count and rate
- Average and P95 latency metrics
- Precision, Recall, F1-Score
- False Positive and False Negative rates
- Confusion matrix breakdown (TP, FP, TN, FN)
- Automatic threshold alerts

### 2. **Model Performance** 🎯
- Interactive confusion matrix heatmap
- ROC curve with AUC score
- Precision-Recall curve
- Real-time performance metrics
- Model quality assessment

### 3. **Drift Detection** 🔍
- Population Stability Index (PSI) calculation
- Feature distribution comparison
- Drift status indicators (No Drift / Minor Drift / Major Drift)
- Visual distribution overlays (Reference vs Current)
- Configurable drift thresholds
- Automatic drift alerts

### 4. **Business Insights** 💼
- Fraud trends over time (hourly aggregation)
- High-risk device analysis
- High-risk region/country analysis
- Merchant category risk assessment
- Feature importance visualization
- Actionable business recommendations

### 5. **Export & Reports** 📥
- CSV export of transaction data
- JSON export of summary metrics
- Executive summary generation
- One-page business report
- Timestamp-based file naming

### 6. **Advanced Filtering** 🎛️
- Time window selection (1h / 6h / 24h / 7d / All Time)
- Device type filtering (Mobile / Web / POS)
- Region/country filtering
- Merchant category filtering
- Real-time filter application

### 7. **Alert System** 🚨
- Configurable False Positive Rate threshold
- Configurable P95 Latency threshold
- Configurable Drift PSI threshold
- Visual alert indicators (Success / Warning / Danger)
- Alert message display

## Installation

### Prerequisites
- Python 3.8+
- Virtual environment (recommended)
- Completed Stage 4 (trained model required)
- Completed Stage 5 (streaming data recommended)

### Install Dependencies

```bash
# Using uv (recommended)
uv pip install -r requirements.txt

# Or using pip
pip install -r requirements.txt
```

The dashboard requires these additional packages (already in requirements.txt):
- `streamlit>=1.25.0`
- `plotly>=5.14.0`
- `seaborn>=0.12.0`
- `scipy>=1.11.0`

## Running the Dashboard

### Basic Usage

```bash
streamlit run fraud_dashboard.py
```

The dashboard will open in your default web browser at `http://localhost:8501`

### Custom Port

```bash
streamlit run fraud_dashboard.py --server.port 8080
```

### Run in Background

```bash
nohup streamlit run fraud_dashboard.py > dashboard.log 2>&1 &
```

### Configuration Options

Create `.streamlit/config.toml` for custom settings:

```toml
[server]
port = 8501
headless = true
enableCORS = false

[theme]
primaryColor = "#1f77b4"
backgroundColor = "#ffffff"
secondaryBackgroundColor = "#f0f2f6"
textColor = "#262730"
font = "sans serif"
```

## Data Sources

### Primary Data Source
The dashboard loads streaming predictions from:
```
reports/stage5_streaming_predictions.csv
```

**Required columns:**
- `timestamp` - Transaction timestamp
- `transaction_id` - Unique transaction identifier
- `actual_fraud` - Ground truth label (0/1)
- `predicted_fraud` - Model prediction (0/1)
- `fraud_probability` - Prediction probability (0-1)
- `latency_ms` - Prediction latency in milliseconds
- `device_type` - Device type (Mobile/Web/POS)
- `country` - Transaction country
- `transaction_amount` - Transaction value
- `merchant_category` - Merchant category

### Fallback Data
If Stage 5 data is not available, the dashboard generates sample synthetic data for demonstration purposes.

### Model Artifacts
The dashboard loads trained model and preprocessing artifacts:
- `models/random_forest_tuned.pkl` - Trained model
- `models/encoders.pkl` - Label encoders and scaler
- `models/feature_names.pkl` - Feature names list

### Stage Results
Historical results from all stages:
- `reports/stage{1-6}_results.json` - Stage metrics

## Dashboard Sections

### Tab 1: Real-Time Metrics
**Purpose:** Monitor system health and performance in real-time

**Key Metrics:**
- Transaction volume and velocity
- Fraud detection rate
- System latency (avg, P95, P99)
- Model accuracy metrics
- Error rate breakdown

**Alerts:**
- Red alert when FP rate exceeds threshold
- Red alert when P95 latency exceeds SLA
- Green indicator when all metrics healthy

### Tab 2: Model Performance
**Purpose:** Evaluate model quality and classification performance

**Visualizations:**
- Confusion Matrix - Shows TP, FP, TN, FN distribution
- ROC Curve - Visualizes TPR vs FPR tradeoff
- Precision-Recall Curve - Shows precision-recall tradeoff

**Metrics:**
- Precision (how many predicted frauds are actual frauds)
- Recall (how many actual frauds were detected)
- F1-Score (harmonic mean of precision and recall)
- AUC-ROC (area under ROC curve)

### Tab 3: Drift Detection
**Purpose:** Monitor data distribution changes and model degradation

**PSI Interpretation:**
- PSI < 0.1: No significant drift ✅
- PSI 0.1-0.2: Minor drift, monitor closely ⚠️
- PSI > 0.2: Major drift, retrain recommended 🚨

**Features:**
- PSI calculation for numerical features
- Distribution comparison plots
- Drift alerts with actionable thresholds
- Historical vs current distribution overlay

### Tab 4: Business Insights
**Purpose:** Provide actionable intelligence for business stakeholders

**Analysis:**
1. **Fraud Trends** - Hourly fraud count and rate over time
2. **Device Risk** - Fraud rate by device type (Mobile/Web/POS)
3. **Regional Risk** - Fraud rate by country/region
4. **Merchant Risk** - Fraud rate and volume by category
5. **Feature Importance** - Top 10 predictive features

**Use Cases:**
- Identify high-risk transaction patterns
- Allocate fraud prevention resources
- Develop targeted risk mitigation strategies
- Monitor emerging fraud vectors

### Tab 5: Export & Reports
**Purpose:** Generate reports and export data for offline analysis

**Options:**

1. **CSV Export**
   - Full transaction-level data
   - Timestamp-based filename
   - Import into Excel, PowerBI, Tableau

2. **JSON Export**
   - Summary metrics and KPIs
   - Machine-readable format
   - API integration ready

3. **Executive Summary**
   - One-page business overview
   - Key metrics and trends
   - Actionable recommendations
   - Printable/shareable format

## Filter Usage

### Time Window Filter
Controls the time range of displayed data:
- **Last 1 Hour** - Most recent transactions only
- **Last 6 Hours** - Recent trend analysis
- **Last 24 Hours** - Daily patterns
- **Last 7 Days** - Weekly trends
- **All Time** - Complete historical view

### Device Type Filter
Filter transactions by device:
- **Mobile** - Smartphone/tablet transactions
- **Web** - Browser-based transactions
- **POS** - Point-of-sale terminal transactions
- Select multiple for comparison

### Region Filter
Filter by country/region:
- Select specific countries for regional analysis
- Choose "All" for global view
- Useful for geographic fraud pattern analysis

### Merchant Category Filter
Filter by business type:
- **Retail** - Retail store transactions
- **Food** - Restaurant/food service
- **Travel** - Hotels, airlines, tourism
- **Others** - Other merchant types

## Alert Configuration

### False Positive Rate Threshold
**Default:** 20%

**Impact:** Alerts when too many legitimate transactions flagged as fraud

**Recommendation:**
- Start with 20%
- Lower to 15% after model stabilization
- Consider business tolerance for customer friction

### Latency Threshold (P95)
**Default:** 100ms

**Impact:** Alerts when 95th percentile latency exceeds threshold

**Recommendation:**
- System SLA is 200ms
- Alert at 100ms gives early warning
- Adjust based on infrastructure capacity

### Drift PSI Threshold
**Default:** 0.2

**Impact:** Alerts when feature distributions change significantly

**Recommendation:**
- 0.2 catches major drift (model retrain needed)
- Lower to 0.1 for more sensitive monitoring
- Higher to 0.3 reduces false alerts

## Troubleshooting

### Dashboard Won't Start

**Error:** `ModuleNotFoundError: No module named 'streamlit'`

**Solution:**
```bash
pip install streamlit plotly seaborn scipy
```

### No Data Displayed

**Error:** "Stage 5 streaming data not found"

**Solution:**
1. Run Stage 5 first: `python run_stage5.py`
2. Or use synthetic data (automatically generated)
3. Check that `reports/stage5_streaming_predictions.csv` exists

### Model Loading Error

**Error:** "Error loading model: [Errno 2] No such file or directory"

**Solution:**
1. Run Stage 4 first: `python run_stage4.py`
2. Verify `models/random_forest_tuned.pkl` exists
3. Check `models/encoders.pkl` and `models/feature_names.pkl` exist

### Drift Detection Not Working

**Issue:** Drift analysis shows warning about test data

**Solution:**
1. Ensure `fraud_detection_dataset.csv` exists in root directory
2. Check CSV has required columns
3. Verify file permissions are readable

### Empty Visualizations

**Issue:** Charts show no data or errors

**Solution:**
1. Check filter settings (may be too restrictive)
2. Verify data has required columns
3. Check for NaN values in critical columns
4. Review browser console for JavaScript errors

## Performance Tips

### For Large Datasets (>100K transactions)

1. **Use Time Window Filters**
   - Avoid "All Time" for large datasets
   - Use 24h or 7d windows for better performance

2. **Enable Caching**
   - Dashboard uses `@st.cache_data` decorators
   - First load may be slow, subsequent loads fast

3. **Optimize Data Loading**
   - Consider database backend instead of CSV
   - Use chunked reading for very large files
   - Implement pagination for exports

4. **Resource Allocation**
   ```bash
   # Increase memory limit
   streamlit run fraud_dashboard.py --server.maxUploadSize 1000
   ```

## Integration with Production Systems

### API Logs Integration

To use real API logs instead of Stage 5 data, modify `load_streaming_data()`:

```python
@st.cache_data
def load_streaming_data():
    # Load from database or API logs
    import psycopg2
    conn = psycopg2.connect("dbname=fraud_db user=admin")
    query = """
        SELECT timestamp, transaction_id, actual_fraud, predicted_fraud,
               fraud_probability, latency_ms, device_type, country,
               transaction_amount, merchant_category
        FROM fraud_predictions
        WHERE timestamp >= NOW() - INTERVAL '7 days'
    """
    df = pd.read_sql(query, conn)
    df['timestamp'] = pd.to_datetime(df['timestamp'])
    return df
```

### Real-Time Data Streaming

For live streaming updates:

1. **Use Streamlit auto-refresh:**
   - Enable "Auto-refresh" in sidebar
   - Sets 30-second refresh interval

2. **Integrate with Kafka:**
   ```python
   from kafka import KafkaConsumer

   consumer = KafkaConsumer('fraud-predictions',
                           bootstrap_servers=['localhost:9092'])

   for message in consumer:
       # Process and update dashboard
       pass
   ```

3. **Use WebSockets:**
   - Implement real-time push updates
   - Requires custom Streamlit component

## Best Practices

### 1. Regular Monitoring Schedule
- **Hourly:** Check real-time metrics for anomalies
- **Daily:** Review fraud trends and drift indicators
- **Weekly:** Generate executive summary reports
- **Monthly:** Deep dive into feature importance changes

### 2. Alert Response Workflow
- **High FP Rate:** Review classification threshold, check for model drift
- **High Latency:** Investigate infrastructure, optimize model
- **Major Drift:** Retrain model with recent data, validate performance

### 3. Business Stakeholder Communication
- **Daily Report:** Email PDF of executive summary
- **Weekly Review:** Share fraud trend analysis
- **Monthly Dashboard Demo:** Walkthrough with business teams
- **Quarterly Planning:** Use insights for strategy updates

### 4. Data Quality Checks
- Monitor for missing values in key columns
- Validate timestamp continuity (no gaps)
- Check for duplicate transaction IDs
- Verify fraud label consistency

## Advanced Customization

### Custom Themes

Create `.streamlit/config.toml`:

```toml
[theme]
primaryColor = "#FF6B6B"
backgroundColor = "#FFFFFF"
secondaryBackgroundColor = "#F0F0F0"
textColor = "#262730"
font = "monospace"
```

### Add Custom Metrics

Edit `fraud_dashboard.py` and add to `render_real_time_metrics()`:

```python
# Add new metric
with col6:
    avg_transaction_value = df['transaction_amount'].mean()
    st.metric("Avg Transaction Value", f"${avg_transaction_value:,.2f}")
```

### Add New Visualizations

```python
# Add to render_business_insights()
st.markdown("### Fraud by Time of Day")
df['hour'] = df['timestamp'].dt.hour
hourly_fraud = df.groupby('hour')['predicted_fraud'].mean() * 100

fig = px.line(x=hourly_fraud.index, y=hourly_fraud.values,
             labels={'x': 'Hour', 'y': 'Fraud Rate (%)'})
st.plotly_chart(fig)
```

## Security Considerations

### Authentication
For production deployment, add authentication:

```python
import streamlit_authenticator as stauth

authenticator = stauth.Authenticate(...)
name, authentication_status, username = authenticator.login('Login', 'main')

if authentication_status:
    # Show dashboard
    main()
elif authentication_status == False:
    st.error('Username/password is incorrect')
```

### Data Privacy
- Mask sensitive transaction IDs in exports
- Aggregate data before sharing externally
- Implement role-based access control
- Audit dashboard access logs

### Network Security
- Deploy behind VPN or firewall
- Use HTTPS with SSL certificates
- Implement rate limiting
- Regular security audits

## Deployment Options

### 1. Local Development
```bash
streamlit run fraud_dashboard.py
```

### 2. Streamlit Cloud
```bash
# Push to GitHub
git add fraud_dashboard.py
git commit -m "Add fraud dashboard"
git push

# Deploy at share.streamlit.io
# Connect GitHub repo and deploy
```

### 3. Docker Container
```dockerfile
FROM python:3.9-slim

WORKDIR /app
COPY requirements.txt .
RUN pip install -r requirements.txt

COPY . .

EXPOSE 8501

CMD ["streamlit", "run", "fraud_dashboard.py", "--server.port=8501", "--server.address=0.0.0.0"]
```

Build and run:
```bash
docker build -t fraud-dashboard .
docker run -p 8501:8501 fraud-dashboard
```

### 4. Kubernetes Deployment
```yaml
apiVersion: apps/v1
kind: Deployment
metadata:
  name: fraud-dashboard
spec:
  replicas: 2
  selector:
    matchLabels:
      app: fraud-dashboard
  template:
    metadata:
      labels:
        app: fraud-dashboard
    spec:
      containers:
      - name: dashboard
        image: fraud-dashboard:latest
        ports:
        - containerPort: 8501
```

## Support and Maintenance

### Logging
Enable detailed logging:

```python
import logging

logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s',
    filename='dashboard.log'
)
```

### Monitoring Dashboard Health
Check dashboard status:
```bash
curl http://localhost:8501/_stcore/health
```

### Update Strategy
1. Test changes locally
2. Deploy to staging environment
3. Run smoke tests
4. Deploy to production during low-traffic window
5. Monitor for errors

## FAQs

**Q: Can I use this dashboard with different models?**

A: Yes, just update the model loading path in `load_trained_model()`. The dashboard works with any scikit-learn compatible model.

**Q: How do I add more features to monitor?**

A: Edit the `numerical_features` list in `render_drift_detection()` to include additional features.

**Q: Can I export to PDF?**

A: Currently supports CSV and JSON. For PDF, use browser "Print to PDF" on the Executive Summary section, or integrate libraries like `reportlab`.

**Q: Is real-time streaming supported?**

A: Yes, enable "Auto-refresh" for 30s updates. For true real-time, integrate with Kafka/WebSockets.

**Q: How do I customize alert thresholds?**

A: Use the sliders in the sidebar under "Alert Thresholds" section.

## Version History

- **v1.0** (2025-10) - Initial release with all core features
- Real-time metrics, model performance, drift detection
- Business insights, export functionality
- Advanced filtering and alert system

## License

This dashboard is part of the Fraud Detection System project.

## Contact

For issues, questions, or contributions, please refer to the main project repository.
