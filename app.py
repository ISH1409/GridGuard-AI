import streamlit as st
import pandas as pd
import numpy as np
import joblib
from xgboost import XGBClassifier

from pathlib import Path

st.set_page_config(
    page_title="GridGuard AI",
    page_icon="⚡",
    layout="wide"
)

# Load ML models
# Load ML models
@st.cache_resource
def load_models():
    base_dir = Path(__file__).resolve().parent

    xgb = XGBClassifier()
    xgb.load_model(str(base_dir / "xgboost_theft_model.json"))

    iso = joblib.load(base_dir / "isolation_forest_model.pkl")
    scaler = joblib.load(base_dir / "minmax_scaler.pkl")

    return xgb, iso, scaler

st.title("⚡ GridGuard AI")
st.subheader("Smart Electricity Theft Detection & Monitoring")
st.caption("AI-powered electricity consumption analysis")

try:
    xgb_model, iso_model, scaler = load_models()
    st.success("All machine-learning models loaded successfully!")
except Exception as e:
    st.error(f"Model loading error: {e}")
    st.stop()

uploaded_file = st.file_uploader(
    "Upload Electricity Consumption CSV",
    type=["csv"]
)

if uploaded_file:

    df = pd.read_csv(uploaded_file)

    st.info(f"Dataset uploaded: {df.shape[0]:,} consumers")

    if "CONS_NO" not in df.columns:
        st.error("CSV must contain a CONS_NO column.")
        st.stop()

    date_cols = [
        c for c in df.columns
        if c not in ["CONS_NO", "FLAG"]
    ]

    if len(date_cols) != 26:
        st.error(f"Expected 26 reading columns. Found {len(date_cols)}.")
        st.stop()

    X = df[date_cols].apply(pd.to_numeric, errors="coerce")
    X = X.interpolate(axis=1, limit_direction="both")
    X = X.fillna(0)

    try:
        X_scaled = scaler.transform(X.to_numpy())

        xgb_predictions = xgb_model.predict(X_scaled)
        iso_predictions = iso_model.predict(X_scaled)

    except Exception as e:
        st.error(f"Prediction error: {e}")
        st.stop()

    # Prepare results
    results = pd.DataFrame({
        "Consumer ID": df["CONS_NO"],
        "XGBoost Prediction": [
            "Suspicious" if p == 1 else "Normal"
            for p in xgb_predictions
        ],
        "Anomaly Detection": [
            "Anomaly" if p == -1 else "Normal"
            for p in iso_predictions
        ]
    })

    results["Risk Status"] = np.select(
        [
            (xgb_predictions == 1) & (iso_predictions == -1),
            (xgb_predictions == 1) | (iso_predictions == -1)
        ],
        [
            "High Priority - Both Models",
            "Needs Review"
        ],
        default="Normal"
    )

    suspicious_count = int((xgb_predictions == 1).sum())
    anomaly_count = int((iso_predictions == -1).sum())
    high_risk_count = int(
        ((xgb_predictions == 1) & (iso_predictions == -1)).sum()
    )

    # Dashboard
    st.divider()
    st.header("📊 Energy Monitoring Dashboard")

    c1, c2, c3, c4 = st.columns(4)

    c1.metric("Total Consumers", f"{len(results):,}")
    c2.metric("Suspicious Predictions", f"{suspicious_count:,}")
    c3.metric("Anomalies Detected", f"{anomaly_count:,}")
    c4.metric("Both Models Flagged", f"{high_risk_count:,}")

    # Charts
    st.divider()
    st.header("📈 Detection Analytics")

    left, right = st.columns(2)

    with left:
        st.subheader("XGBoost Predictions")
        xgb_chart = pd.DataFrame({
            "Consumers": [
                len(results) - suspicious_count,
                suspicious_count
            ]
        }, index=["Normal", "Suspicious"])

        st.bar_chart(xgb_chart)

    with right:
        st.subheader("Isolation Forest Results")
        iso_chart = pd.DataFrame({
            "Consumers": [
                len(results) - anomaly_count,
                anomaly_count
            ]
        }, index=["Normal", "Anomaly"])

        st.bar_chart(iso_chart)

    # Alerts
    st.divider()
    st.header("🚨 Suspicious Consumer Alerts")

    high_risk = results[
        results["Risk Status"] == "High Priority - Both Models"
    ]

    if len(high_risk) > 0:
        st.warning(
            f"{len(high_risk)} consumers were flagged by both models. "
            "These require further investigation."
        )

        st.dataframe(
            high_risk,
            use_container_width=True,
            hide_index=True
        )
    else:
        st.success("No consumers were flagged by both models.")

    # Search consumer
    st.divider()
    st.header("🔍 Search Consumer")

    search_id = st.text_input("Enter Consumer ID")

    if search_id:
        matched = results[
            results["Consumer ID"].astype(str).str.contains(
                search_id, case=False, na=False
            )
        ]

        if len(matched) > 0:
            st.dataframe(matched, use_container_width=True)
        else:
            st.warning("Consumer ID not found.")

    # Complete report
    st.divider()
    st.header("📥 Download Detection Report")

    st.dataframe(results, use_container_width=True, hide_index=True)

    report = results.to_csv(index=False).encode("utf-8")

    st.download_button(
        "Download Full CSV Report",
        data=report,
        file_name="GridGuard_AI_Detection_Report.csv",
        mime="text/csv"
    )

    st.caption(
        "Note: Model predictions are screening indicators, "
        "not confirmation of electricity theft."
    )

else:
    st.info("Upload an electricity consumption CSV file to start.")

    st.markdown("""
    ### Project capabilities
    - ⚡ Electricity theft screening
    - 🔍 Unusual consumption detection
    - 📊 Energy monitoring analytics
    - 🚨 Suspicious consumer alerts
    - 📥 Downloadable detection reports
    """)
