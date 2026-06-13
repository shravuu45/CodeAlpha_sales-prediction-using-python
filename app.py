"""
SALES PREDICTION DASHBOARD (Streamlit)
=======================================
Run with:
    streamlit run app.py

Tabs:
1. Overview & EDA       - dataset summary + charts
2. Predict Sales        - interactive "what-if" sales predictor
3. Ad Spend Impact      - simulate budget changes per channel
4. Insights & Recommendations
"""

import os
import warnings
warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
import joblib
import streamlit as st
import plotly.express as px

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_PATH = os.path.join(BASE_DIR, "outputs", "cleaned_sales_data.csv")
MODEL_PATH = os.path.join(BASE_DIR, "models", "best_model.pkl")
META_PATH = os.path.join(BASE_DIR, "models", "model_meta.pkl")
INSIGHTS_PATH = os.path.join(BASE_DIR, "outputs", "insights_report.md")

SPEND_COLS = ["TV_Spend", "Radio_Spend", "Social_Media_Spend"]

st.set_page_config(page_title="Sales Prediction Dashboard", layout="wide", page_icon="📈")

# ---------------------------------------------------------------
# Load data & model
# ---------------------------------------------------------------
@st.cache_data
def load_data():
    return pd.read_csv(DATA_PATH, parse_dates=["Date"])

@st.cache_resource
def load_model():
    model = joblib.load(MODEL_PATH)
    meta = joblib.load(META_PATH)
    return model, meta

try:
    df = load_data()
    model, meta = load_model()
    data_ready = True
except FileNotFoundError:
    data_ready = False

st.title("📈 Sales Prediction Dashboard")
st.caption("Predict sales from advertising spend, platform & target segment — and explore actionable marketing insights.")

if not data_ready:
    st.error(
        "Required files not found. Please run these first from the project folder:\n\n"
        "1. `python scripts/main_analysis.py`\n"
        "2. `python scripts/train_model.py`\n\n"
        "Then restart the dashboard with `streamlit run app.py`."
    )
    st.stop()

# ---------------------------------------------------------------
# Helper: build a feature row for prediction
# ---------------------------------------------------------------
def build_feature_row(tv, radio, social, platform, segment, month, dow):
    total = tv + radio + social
    tv_share = tv / total if total > 0 else 0
    radio_share = radio / total if total > 0 else 0
    social_share = social / total if total > 0 else 0
    is_weekend = 1 if dow in [5, 6] else 0
    return pd.DataFrame([{
        "TV_Spend": tv,
        "Radio_Spend": radio,
        "Social_Media_Spend": social,
        "Total_Ad_Spend": total,
        "TV_Share": tv_share,
        "Radio_Share": radio_share,
        "Social_Share": social_share,
        "Platform": platform,
        "Target_Segment": segment,
        "Month": month,
        "DayOfWeek": dow,
        "IsWeekend": is_weekend,
    }])

# ---------------------------------------------------------------
# Sidebar filters (applied to Overview tab)
# ---------------------------------------------------------------
st.sidebar.header("Filters (Overview tab)")
platforms_sel = st.sidebar.multiselect("Platform", sorted(df["Platform"].unique()), default=list(df["Platform"].unique()))
segments_sel = st.sidebar.multiselect("Target Segment", sorted(df["Target_Segment"].unique()), default=list(df["Target_Segment"].unique()))

filtered_df = df[df["Platform"].isin(platforms_sel) & df["Target_Segment"].isin(segments_sel)]

# ---------------------------------------------------------------
# Tabs
# ---------------------------------------------------------------
tab1, tab2, tab3, tab4 = st.tabs(["📊 Overview & EDA", "🔮 Predict Sales", "💰 Ad Spend Impact", "💡 Insights"])

# ====================== TAB 1: OVERVIEW & EDA ======================
with tab1:
    col1, col2, col3, col4 = st.columns(4)
    col1.metric("Total Records", f"{len(filtered_df):,}")
    col2.metric("Avg Sales", f"${filtered_df['Sales'].mean():,.2f}")
    col3.metric("Avg Total Ad Spend", f"${filtered_df['Total_Ad_Spend'].mean():,.2f}")
    col4.metric("Best Model", f"{meta['name']} (R²={meta['metrics'][meta['name']]['R2']:.2f})")

    st.markdown("### Sales Trend Over Time")
    trend = filtered_df.groupby("Date")["Sales"].sum().reset_index()
    trend["7-day Avg"] = trend["Sales"].rolling(7).mean()
    fig = px.line(trend, x="Date", y="7-day Avg", title="7-Day Rolling Average Sales")
    st.plotly_chart(fig, use_container_width=True)

    c1, c2 = st.columns(2)
    with c1:
        st.markdown("### Sales by Platform")
        fig = px.box(filtered_df, x="Platform", y="Sales", color="Platform")
        st.plotly_chart(fig, use_container_width=True)
    with c2:
        st.markdown("### Sales by Target Segment")
        fig = px.box(filtered_df, x="Target_Segment", y="Sales", color="Target_Segment")
        st.plotly_chart(fig, use_container_width=True)

    st.markdown("### Advertising Spend vs Sales")
    spend_choice = st.selectbox("Choose ad channel", SPEND_COLS)
    fig = px.scatter(filtered_df, x=spend_choice, y="Sales", color="Platform", trendline="ols",
                      title=f"{spend_choice} vs Sales")
    st.plotly_chart(fig, use_container_width=True)

    st.markdown("### Correlation Heatmap")
    corr_cols = SPEND_COLS + ["Total_Ad_Spend", "Sales"]
    corr = filtered_df[corr_cols].corr()
    fig = px.imshow(corr, text_auto=".2f", color_continuous_scale="RdBu_r", title="Correlation Matrix")
    st.plotly_chart(fig, use_container_width=True)

    with st.expander("View raw / cleaned data"):
        st.dataframe(filtered_df, use_container_width=True)

# ====================== TAB 2: PREDICT SALES ======================
with tab2:
    st.markdown("### Enter campaign details to predict expected sales")

    c1, c2, c3 = st.columns(3)
    with c1:
        tv = st.number_input("TV Spend ($)", min_value=0.0, value=150.0, step=10.0)
        radio = st.number_input("Radio Spend ($)", min_value=0.0, value=50.0, step=5.0)
    with c2:
        social = st.number_input("Social Media Spend ($)", min_value=0.0, value=100.0, step=10.0)
        platform = st.selectbox("Platform", sorted(df["Platform"].unique()))
    with c3:
        segment = st.selectbox("Target Segment", sorted(df["Target_Segment"].unique()))
        month = st.selectbox("Month", list(range(1, 13)), index=5)
        dow_label = st.selectbox(
            "Day of Week",
            ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"],
        )
        dow = ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"].index(dow_label)

    if st.button("Predict Sales", type="primary"):
        row = build_feature_row(tv, radio, social, platform, segment, month, dow)
        pred = model.predict(row)[0]
        st.success(f"### 💵 Predicted Sales: **${pred:,.2f}**")

        total_spend = tv + radio + social
        if total_spend > 0:
            st.info(f"Estimated efficiency: **${pred/total_spend:,.2f} in sales per $1 of ad spend**")

# ====================== TAB 3: AD SPEND IMPACT ======================
with tab3:
    st.markdown("### Simulate the impact of changing advertising spend")
    st.caption("See how predicted sales change if you increase/decrease spend on each channel, "
               "based on the current dataset's average campaign.")

    pct_change = st.slider("Change in ad spend (%)", min_value=-50, max_value=100, value=20, step=5)

    base_row = {
        "TV_Spend": df["TV_Spend"].mean(),
        "Radio_Spend": df["Radio_Spend"].mean(),
        "Social_Media_Spend": df["Social_Media_Spend"].mean(),
        "Platform": df["Platform"].mode()[0],
        "Target_Segment": df["Target_Segment"].mode()[0],
        "Month": int(df["Month"].mode()[0]),
        "DayOfWeek": int(df["DayOfWeek"].mode()[0]),
    }

    base_pred = model.predict(build_feature_row(
        base_row["TV_Spend"], base_row["Radio_Spend"], base_row["Social_Media_Spend"],
        base_row["Platform"], base_row["Target_Segment"], base_row["Month"], base_row["DayOfWeek"]
    ))[0]

    impact_rows = []
    for col, label in zip(SPEND_COLS, ["TV", "Radio", "Social Media"]):
        spends = {"TV_Spend": base_row["TV_Spend"], "Radio_Spend": base_row["Radio_Spend"],
                  "Social_Media_Spend": base_row["Social_Media_Spend"]}
        spends[col] = spends[col] * (1 + pct_change / 100)
        pred = model.predict(build_feature_row(
            spends["TV_Spend"], spends["Radio_Spend"], spends["Social_Media_Spend"],
            base_row["Platform"], base_row["Target_Segment"], base_row["Month"], base_row["DayOfWeek"]
        ))[0]
        change = (pred - base_pred) / base_pred * 100
        impact_rows.append({"Channel": label, "Predicted Sales": pred, "% Change vs Baseline": change})

    impact_df = pd.DataFrame(impact_rows)

    st.metric("Baseline Predicted Sales (avg campaign)", f"${base_pred:,.2f}")

    fig = px.bar(impact_df, x="Channel", y="% Change vs Baseline", color="Channel",
                  title=f"Predicted Sales Change from {pct_change:+d}% Spend Increase (per channel)",
                  text="% Change vs Baseline")
    fig.update_traces(texttemplate="%{text:.2f}%", textposition="outside")
    st.plotly_chart(fig, use_container_width=True)

    st.dataframe(impact_df.style.format({"Predicted Sales": "${:,.2f}", "% Change vs Baseline": "{:+.2f}%"}),
                  use_container_width=True)

    best_channel = impact_df.loc[impact_df["% Change vs Baseline"].idxmax(), "Channel"]
    st.success(f"📌 Based on this simulation, **{best_channel}** gives the highest marginal sales lift "
               f"for a {pct_change:+d}% spend change.")

# ====================== TAB 4: INSIGHTS ======================
with tab4:
    if os.path.exists(INSIGHTS_PATH):
        with open(INSIGHTS_PATH, "r", encoding="utf-8") as f:
            st.markdown(f.read())
    else:
        st.warning("insights_report.md not found. Run scripts/main_analysis.py first.")
