import streamlit as st
import pandas as pd
import numpy as np
import joblib
import os

# ── Page config ──────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="Global Superstore – Sales Forecaster",
    page_icon="🛒",
    layout="centered",
)

# ── Load model artifacts ──────────────────────────────────────────────────────
MODEL_PATH      = "best_model.pkl"
FEATURES_PATH   = "features.pkl"
MODELNAME_PATH  = "best_model_name.pkl"

@st.cache_resource
def load_artifacts():
    if not all(os.path.exists(p) for p in [MODEL_PATH, FEATURES_PATH, MODELNAME_PATH]):
        return None, None, None
    model      = joblib.load(MODEL_PATH)
    features   = joblib.load(FEATURES_PATH)
    model_name = joblib.load(MODELNAME_PATH)
    return model, features, model_name

model, FEATURES, best_model_name = load_artifacts()

# ── Header ────────────────────────────────────────────────────────────────────
st.title("🛒 Global Superstore Sales Forecaster")
st.markdown("Predict **monthly sales** using time-series features powered by the best-performing ML model.")

if model is None:
    st.error(
        "⚠️ Model files not found. Please run the notebook first to generate:\n"
        "- `best_model.pkl`\n- `features.pkl`\n- `best_model_name.pkl`"
    )
    st.stop()

# ── Model info banner ─────────────────────────────────────────────────────────
st.success(f"✅ Active Model: **{best_model_name}**")

st.divider()

# ── Input form ────────────────────────────────────────────────────────────────
st.subheader("📥 Enter Prediction Inputs")

col1, col2 = st.columns(2)

with col1:
    order_year = st.selectbox(
        "Order Year",
        options=[2014, 2015, 2016, 2017, 2018, 2019, 2020, 2021, 2022, 2023, 2024, 2025],
        index=3,
        help="Year of the orders to forecast."
    )

    month_num = st.slider(
        "Month Number",
        min_value=1, max_value=12, value=1,
        help="Month (1 = January, 12 = December)."
    )

    time_index = st.number_input(
        "Time Index",
        min_value=0, max_value=1000, value=36, step=1,
        help="Sequential index of the month in the dataset (0 = first month in data)."
    )

with col2:
    lag_1 = st.number_input(
        "Lag 1 – Previous Month Sales ($)",
        min_value=0.0, value=45000.0, step=500.0,
        help="Total sales of the immediately preceding month."
    )

    lag_2 = st.number_input(
        "Lag 2 – 2 Months Ago Sales ($)",
        min_value=0.0, value=42000.0, step=500.0,
        help="Total sales from 2 months ago."
    )

    lag_3 = st.number_input(
        "Lag 3 – 3 Months Ago Sales ($)",
        min_value=0.0, value=39000.0, step=500.0,
        help="Total sales from 3 months ago."
    )

st.divider()

# ── Feature vector builder ────────────────────────────────────────────────────
def build_input():
    row = {
        "time_index" : time_index,
        "Month_Num"  : month_num,
        "Order_Year" : order_year,
        "lag_1"      : lag_1,
        "lag_2"      : lag_2,
        "lag_3"      : lag_3,
    }
    # Only include features the model was trained on
    return pd.DataFrame([[row[f] for f in FEATURES]], columns=FEATURES)

# ── Predict button ────────────────────────────────────────────────────────────
if st.button("🔮 Predict Sales", use_container_width=True, type="primary"):
    X_input = build_input()

    prediction = model.predict(X_input)[0]
    prediction = max(prediction, 0)          # clip negatives

    st.markdown("### 📊 Prediction Result")

    result_col1, result_col2, result_col3 = st.columns(3)
    result_col1.metric("Predicted Sales", f"${prediction:,.0f}")
    result_col2.metric("Model Used", best_model_name)
    result_col3.metric(
        "Month",
        pd.Timestamp(year=order_year, month=month_num, day=1).strftime("%b %Y")
    )

    # Confidence range (±10%)
    low  = prediction * 0.90
    high = prediction * 1.10
    st.info(f"📉 Estimated Range: **${low:,.0f}** – **${high:,.0f}** (±10% confidence band)")

    # Input summary
    with st.expander("🔍 Input Feature Summary"):
        st.dataframe(X_input.style.format("{:.2f}"), use_container_width=True)

st.divider()

# ── Batch prediction section ──────────────────────────────────────────────────
st.subheader("📂 Batch Prediction (Optional)")
st.markdown(
    "Upload a CSV with columns: `time_index`, `Month_Num`, `Order_Year`, `lag_1`, `lag_2`, `lag_3`"
)

uploaded = st.file_uploader("Upload CSV", type=["csv"])

if uploaded:
    try:
        batch_df = pd.read_csv(uploaded)
        missing  = [c for c in FEATURES if c not in batch_df.columns]
        if missing:
            st.error(f"Missing columns: {missing}")
        else:
            batch_preds = model.predict(batch_df[FEATURES])
            batch_df["Predicted_Sales"] = np.maximum(batch_preds, 0)
            st.success(f"✅ Predictions made for {len(batch_df)} rows.")
            st.dataframe(batch_df.style.format({"Predicted_Sales": "${:,.0f}"}), use_container_width=True)

            csv_out = batch_df.to_csv(index=False).encode("utf-8")
            st.download_button(
                "⬇️ Download Predictions CSV",
                data=csv_out,
                file_name="batch_predictions.csv",
                mime="text/csv",
            )
    except Exception as e:
        st.error(f"Error processing file: {e}")

# ── Footer ────────────────────────────────────────────────────────────────────
st.divider()
st.caption(
    "Global Superstore Sales Forecaster · Powered by Scikit-Learn · "
    "Features: time_index, Month_Num, Order_Year, lag_1, lag_2, lag_3"
)
