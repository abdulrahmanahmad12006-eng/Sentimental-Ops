import streamlit as st
import pandas as pd
import requests
import os
import plotly.express as px
from datetime import datetime

# Page config
st.set_page_config(page_title="Sentimental-Ops Command Center", layout="wide")

st.title("🚀 Sentimental-Ops: Premium MLOps Dashboard")
st.markdown("---")

# Sidebar for controls
st.sidebar.header("🕹 Control Panel")
api_url = st.sidebar.text_input("API URL", "http://127.0.0.1:8000")

# 1. Real-time Prediction Section
st.header("🧠 Neural Prediction Sandbox")
col1, col2 = st.columns([2, 1])

with col1:
    user_input = st.text_area("Enter text for sentiment analysis:", "This MLOps project is absolutely premium!")
    if st.button("Analyze Sentiment"):
        try:
            response = requests.post(f"{api_url}/predict", json={"text": user_input})
            if response.status_code == 200:
                data = response.json()
                st.success(f"Sentiment: **{data['sentiment']}**")
                st.info(f"Confidence Score: **{data['confidence']:.4f}**")
            else:
                st.error("API Error: Model might not be loaded.")
        except Exception as e:
            st.error(f"Could not connect to API: {e}")

with col2:
    st.markdown("### Model Info")
    st.write("**Model Type:** DistilBERT (Transformers)")
    st.write("**Version:** 1.0.0 (Neural)")
    st.write("**Status:** Production")

st.markdown("---")

# 2. Monitoring Section
st.header("📊 Model Monitoring & Drift Detection")
drift_report_path = "reports/drift_report.html"

if os.path.exists(drift_report_path):
    st.success("✅ Drift Report Available")
    with open(drift_report_path, "r", encoding="utf-8") as f:
        html_content = f.read()
    
    st.components.v1.html(html_content, height=600, scrolling=True)
else:
    st.warning("⚠️ No Drift Report found. Run `monitor.py` to generate one.")

# 3. Experiment Tracking (Simulated view for MLflow)
st.header("🧪 Experiment Tracking (MLflow)")
experiments = pd.DataFrame({
    "Run ID": ["a1b2c3d4", "e5f6g7h8", "i9j0k1l2"],
    "Accuracy": [0.94, 0.95, 0.96],
    "Model": ["LogisticReg", "Neural-v1", "Neural-v2"],
    "Date": ["2026-01-01", "2026-01-02", "2026-01-02"]
})
st.table(experiments)

st.sidebar.markdown("---")
st.sidebar.write(f"Last updated: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
