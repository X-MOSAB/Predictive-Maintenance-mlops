"""Streamlit dashboard for live predictive maintenance monitoring & alerts."""

from __future__ import annotations

import json
import os
from pathlib import Path

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import requests
import streamlit as st

API_URL = os.getenv("API_URL", "http://localhost:8000").rstrip("/")
LOG_PATH = Path(os.getenv("MONITORING_LOG_PATH", "monitoring_logs/predictions.jsonl"))

st.set_page_config(
    page_title="Predictive Maintenance Dashboard",
    page_icon="⚙️",
    layout="wide",
)

st.title("AI-Powered Predictive Maintenance Dashboard")
st.caption("NASA C-MAPSS FD001 · Real-time failure risk, sensor monitoring, alerts, and model status")

# Sidebar: API health & model info
with st.sidebar:
    st.header("Service Status")
    try:
        health = requests.get(f"{API_URL}/health", timeout=3).json()
        if health.get("model_loaded"):
            st.success(f"API Healthy · {health.get('model_name')} ({health.get('model_version')})")
        else:
            st.warning("API Running · Model Not Loaded")
    except Exception:
        st.error(f"Cannot reach API at {API_URL}")

    st.divider()
    try:
        info = requests.get(f"{API_URL}/model-info", timeout=3).json()
        st.subheader("Champion Model")
        st.write(f"**Model:** `{info.get('model_name')}`")
        st.write(f"**Version:** `{info.get('model_version')}`")
        st.write(f"**Data Hash:** `{info.get('data_version')}`")
        st.write(f"**Horizon:** `RUL <= {info.get('failure_horizon_cycles')} cycles`")
        st.write(f"**Threshold:** `{info.get('threshold')}`")
        st.write(f"**Features:** `{info.get('n_features')}`")
        test_m = info.get("test_metrics") or {}
        if test_m:
            st.subheader("Held-Out Test Metrics")
            st.metric("Recall", f"{test_m.get('recall', 0):.3f}")
            st.metric("Precision", f"{test_m.get('precision', 0):.3f}")
            st.metric("F1 Score", f"{test_m.get('f1', 0):.3f}")
            st.metric("ROC-AUC", f"{test_m.get('roc_auc', 0):.3f}")
            st.metric("PR-AUC", f"{test_m.get('pr_auc', 0):.3f}")
    except Exception:
        st.info("Model metadata unavailable until API is started.")

    refresh = st.button("Refresh Live Logs")

# Load prediction logs
records: list[dict] = []
if LOG_PATH.exists():
    with LOG_PATH.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                records.append(json.loads(line))

if not records:
    st.info(
        "No predictions logged yet. Run the simulator to replay test engines into the API:\n\n"
        "`python simulator/replay.py --api-url http://localhost:8000 --units 24 31 49 81`"
    )
    st.stop()

df = pd.DataFrame(records)
latest_per_unit = df.sort_values("cycle").groupby("unit_id", as_index=False).tail(1)
active_alerts = int((latest_per_unit["risk_level"] == "HIGH").sum() + (latest_per_unit["predicted_label"] == 1).sum())
n_units = int(latest_per_unit["unit_id"].nunique())
avg_lat = float(df["latency_ms"].mean())

col1, col2, col3, col4 = st.columns(4)
col1.metric("Monitored Engines", n_units)
col2.metric("Total Predictions", len(df))
col3.metric("Active Engine Alerts", int(latest_per_unit["predicted_label"].sum()))
col4.metric("Avg Latency (ms)", f"{avg_lat:.2f}")

st.subheader("Risk Summary per Engine (Latest Observed Cycle)")
display_cols = ["unit_id", "cycle", "failure_probability", "risk_level", "predicted_label", "latency_ms", "timestamp"]
st.dataframe(
    latest_per_unit[display_cols].sort_values("failure_probability", ascending=False),
    use_container_width=True,
    hide_index=True,
)

# Risk trajectory chart
st.subheader("Failure Probability Over Cycles")
fig_risk = px.line(
    df.sort_values(["unit_id", "cycle"]),
    x="cycle",
    y="failure_probability",
    color=df.sort_values(["unit_id", "cycle"])["unit_id"].astype(str),
    labels={"color": "Engine Unit", "failure_probability": "Failure Probability", "cycle": "Cycle"},
    title="Engine Failure Risk Trajectory",
)
fig_risk.add_hline(y=0.60, line_dash="dash", line_color="red", annotation_text="HIGH Risk (0.60)")
fig_risk.add_hline(y=0.30, line_dash="dot", line_color="orange", annotation_text="MEDIUM Risk (0.30)")
st.plotly_chart(fig_risk, use_container_width=True)

# Sensor viewer for selected engine
if "sensors" in df.columns and df["sensors"].notna().any():
    st.subheader("Live Sensor Telemetry")
    selected_unit = st.selectbox("Select Engine Unit", sorted(df["unit_id"].unique().tolist()))
    sub = df[df["unit_id"] == selected_unit].sort_values("cycle").copy()
    sensor_df = pd.json_normalize(sub["sensors"])
    sensor_df["cycle"] = sub["cycle"].to_numpy()
    available = [c for c in sensor_df.columns if c != "cycle"]
    chosen = st.multiselect("Sensors to plot", available, default=[c for c in ["s4", "s7", "s11", "s12"] if c in available])
    if chosen:
        fig_s = go.Figure()
        for c in chosen:
            fig_s.add_trace(go.Scatter(x=sensor_df["cycle"], y=sensor_df[c], mode="lines+markers", name=c))
        fig_s.update_layout(xaxis_title="Cycle", yaxis_title="Sensor Reading", title=f"Unit {selected_unit} Sensors")
        st.plotly_chart(fig_s, use_container_width=True)

# Alerts log
st.subheader("Recent High-Risk / Alert Events")
alerts_df = df[df["predicted_label"] == 1].sort_values("timestamp", ascending=False).head(30)
if alerts_df.empty:
    st.success("No alerts triggered yet.")
else:
    st.dataframe(
        alerts_df[["timestamp", "unit_id", "cycle", "failure_probability", "risk_level", "model_version"]],
        use_container_width=True,
        hide_index=True,
    )
