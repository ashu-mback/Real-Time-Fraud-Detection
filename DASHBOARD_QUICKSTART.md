# Fraud Detection Dashboard - Quick Start Guide

## 🚀 Launch in 3 Steps

### Step 1: Install Dependencies
```bash
# Option A: Using uv (recommended)
uv pip install -r requirements.txt

# Option B: Using pip
pip install -r requirements.txt
```

### Step 2: Run the Dashboard
```bash
# Linux/Mac
./run_dashboard.sh

# Or manually
streamlit run fraud_dashboard.py

# Windows
run_dashboard.bat

# Or manually
streamlit run fraud_dashboard.py
```

### Step 3: Open Browser
Navigate to: **http://localhost:8501**

---

## 📋 Dashboard Overview

### 5 Main Tabs

| Tab | Purpose | Key Features |
|-----|---------|--------------|
| 📊 **Real-Time Metrics** | Monitor system health | Transaction count, fraud rate, latency, FP/TP rates, alerts |
| 🎯 **Model Performance** | Evaluate model quality | Confusion matrix, ROC curve, Precision-Recall, AUC-ROC |
| 🔍 **Drift Detection** | Monitor data changes | PSI calculation, distribution comparison, drift alerts |
| 💼 **Business Insights** | Analyze fraud patterns | Trends, high-risk devices/regions, feature importance |
| 📥 **Export & Reports** | Generate reports | CSV export, JSON summary, executive summary |

---

## 🎛️ Sidebar Controls

### Filters
- **Time Window**: Last 1h / 6h / 24h / 7d / All Time
- **Device Type**: Mobile, Web, POS
- **Region**: Filter by country
- **Merchant Category**: Retail, Food, Travel, Others

### Alert Thresholds
- **False Positive Rate**: Default 20% (adjust 0-50%)
- **Latency P95**: Default 100ms (adjust 0-200ms)
- **Drift PSI**: Default 0.2 (adjust 0.0-0.5)

### Settings
- ✅ **Auto-refresh**: Updates every 30 seconds
- 🔄 **Refresh Now**: Manual refresh button

---

## 📊 Key Metrics Explained

### Real-Time Metrics
- **Total Transactions**: Count of all transactions in selected time window
- **Fraud Detected**: Number of transactions flagged as fraudulent
- **Avg Latency**: Mean prediction time in milliseconds
- **Precision**: % of flagged transactions that are actually fraud
- **False Positive Rate**: % of legitimate transactions incorrectly flagged

### Model Performance
- **Precision**: TP / (TP + FP) - How accurate are fraud predictions?
- **Recall**: TP / (TP + FN) - How many frauds are we catching?
- **F1-Score**: Harmonic mean of precision and recall
- **AUC-ROC**: Overall model discrimination ability (0.5-1.0)

### Drift Detection
- **PSI < 0.1**: ✅ No drift (stable)
- **PSI 0.1-0.2**: ⚠️ Minor drift (monitor)
- **PSI > 0.2**: 🚨 Major drift (retrain needed)

---

## 🚨 Alert Interpretation

### Green Alert
```
✅ All metrics within acceptable thresholds
```
**Action**: Continue monitoring

### Yellow/Orange Alert
```
⚠️ Minor Drift detected in 1 feature(s)
```
**Action**: Monitor closely, prepare for potential retrain

### Red Alert
```
⚠️ False Positive Rate (25.5%) exceeds threshold (20%)
```
**Action**: Immediate attention required
- Review classification threshold
- Check for model drift
- Investigate data quality issues

---

## 💼 Business Use Cases

### Daily Operations
1. Open **Real-Time Metrics** tab
2. Check total fraud rate and trends
3. Verify latency is under SLA (200ms)
4. Review any active alerts

### Weekly Review
1. Open **Business Insights** tab
2. Analyze fraud trends over past 7 days
3. Identify high-risk devices/regions
4. Export CSV for detailed analysis

### Monthly Planning
1. Generate **Executive Summary**
2. Review feature importance changes
3. Check drift detection results
4. Plan model retraining if needed

### Incident Response
1. Check **Real-Time Metrics** for anomalies
2. Review **Model Performance** for degradation
3. Examine **Drift Detection** for distribution changes
4. Filter by device/region to isolate issue

---

## 📥 Export Options

### CSV Export
- Full transaction-level data
- All columns including predictions
- Import to Excel, Tableau, PowerBI
- File: `fraud_transactions_YYYYMMDD_HHMMSS.csv`

### JSON Summary
- High-level metrics and KPIs
- Machine-readable format
- API integration ready
- File: `fraud_summary_YYYYMMDD_HHMMSS.json`

### Executive Summary
- One-page business overview
- Key findings and recommendations
- Print or share with stakeholders
- Generated on-demand

---

## 🔧 Common Tasks

### Change Time Window
1. Go to sidebar
2. Select "Time Window" dropdown
3. Choose: Last 1h / 6h / 24h / 7d / All Time
4. Dashboard auto-updates

### Filter by Device
1. Go to sidebar
2. Under "Device Type", select/deselect devices
3. Choose: Mobile, Web, POS (multi-select)
4. Dashboard shows filtered data

### Adjust Alert Thresholds
1. Go to sidebar
2. Scroll to "Alert Thresholds"
3. Use sliders to adjust:
   - False Positive Rate
   - Latency P95
   - Drift PSI
4. Alerts update immediately

### Export Data
1. Go to "Export & Reports" tab
2. Click desired export button:
   - 📄 CSV
   - 📊 JSON
   - 📑 Executive Summary
3. File downloads automatically

### Refresh Data
1. Manual: Click "🔄 Refresh Now" in sidebar
2. Auto: Enable "Auto-refresh" checkbox
3. Data updates every 30 seconds

---

## 🐛 Quick Troubleshooting

### Dashboard won't start
```bash
# Install missing dependencies
pip install streamlit plotly seaborn scipy

# Check Python version (3.8+ required)
python --version
```

### No data showing
```bash
# Generate streaming data
python run_stage5.py

# Or dashboard will use synthetic data automatically
```

### Model not found
```bash
# Train the model
python run_stage4.py

# Verify model exists
ls -la models/random_forest_tuned.pkl
```

### Slow performance
- Use shorter time windows (Last 1h or 6h)
- Reduce number of active filters
- Clear browser cache
- Restart dashboard

---

## 📱 Mobile Access

The dashboard is responsive and works on mobile devices:

1. Find your local IP address:
   ```bash
   # Linux/Mac
   ifconfig | grep "inet "

   # Windows
   ipconfig
   ```

2. Start dashboard with network access:
   ```bash
   streamlit run fraud_dashboard.py --server.address=0.0.0.0
   ```

3. Access from mobile:
   ```
   http://YOUR_IP_ADDRESS:8501
   ```

---

## 🔐 Security Notes

- Dashboard shows sensitive fraud data
- **Do not expose to public internet**
- Use VPN or firewall for remote access
- Consider adding authentication for production
- Regularly audit access logs

---

## 📊 Dashboard Metrics at a Glance

| Metric | Good Range | Warning Range | Critical Range |
|--------|------------|---------------|----------------|
| **Fraud Rate** | < 5% | 5-10% | > 10% |
| **False Positive Rate** | < 10% | 10-20% | > 20% |
| **Precision** | > 80% | 60-80% | < 60% |
| **Recall** | > 70% | 50-70% | < 50% |
| **Avg Latency** | < 50ms | 50-100ms | > 100ms |
| **P95 Latency** | < 100ms | 100-200ms | > 200ms |
| **PSI** | < 0.1 | 0.1-0.2 | > 0.2 |

---

## 🎯 Pro Tips

### Tip 1: Use Time Windows Effectively
- **Last 1h** for real-time monitoring
- **Last 24h** for daily patterns
- **Last 7d** for weekly trends
- **All Time** for historical analysis

### Tip 2: Combine Filters
- Filter by high-risk region + device type
- Filter by merchant category + time window
- Isolate specific patterns for investigation

### Tip 3: Monitor Drift Weekly
- Check PSI every Monday
- Compare current vs last week
- Act early on minor drift (0.1-0.2)

### Tip 4: Export Regularly
- Daily CSV exports for record keeping
- Weekly executive summaries for management
- Monthly JSON for data science team

### Tip 5: Customize Thresholds
- Start with defaults
- Adjust based on business needs
- Document threshold changes
- Review quarterly

---

## 📞 Need Help?

- **Documentation**: See `DASHBOARD_README.md` for detailed guide
- **Project README**: See `README.md` for project overview
- **Code Reference**: See `CLAUDE.md` for technical details
- **Issues**: Check git repository issues

---

## 🎓 Learning Resources

### Understanding Metrics
- **Precision vs Recall**: [Wikipedia - Precision and Recall](https://en.wikipedia.org/wiki/Precision_and_recall)
- **ROC Curve**: [Wikipedia - ROC Curve](https://en.wikipedia.org/wiki/Receiver_operating_characteristic)
- **PSI**: [Population Stability Index](https://www.listendata.com/2015/05/population-stability-index.html)

### Streamlit Documentation
- **Official Docs**: https://docs.streamlit.io
- **Plotly Charts**: https://plotly.com/python/
- **Deployment**: https://docs.streamlit.io/streamlit-community-cloud

---

## ✅ Quick Checklist

Before running the dashboard, ensure:

- [ ] Python 3.8+ installed
- [ ] Dependencies installed (`pip install -r requirements.txt`)
- [ ] Stage 4 completed (trained model exists)
- [ ] Stage 5 completed (streaming data exists) - optional
- [ ] Port 8501 is available
- [ ] Browser is ready

Then:

- [ ] Run `./run_dashboard.sh` (or `.bat` on Windows)
- [ ] Open http://localhost:8501
- [ ] Verify data loads correctly
- [ ] Check all tabs work
- [ ] Test filters and exports
- [ ] Review alerts and thresholds

---

**Dashboard Version**: 1.0
**Last Updated**: October 2025
**Compatibility**: Python 3.8+, Streamlit 1.25+
