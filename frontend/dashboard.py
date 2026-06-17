"""
AgriCast Streamlit Dashboard
Visual interface for seed demand forecasting and stock recommendations
"""

import streamlit as st
import pandas as pd
import numpy as np
import requests
import plotly.graph_objects as go
import plotly.express as px
from datetime import datetime
import os

API_URL = os.getenv("API_URL", "http://localhost:8000")

st.set_page_config(
    page_title="AgriCast — Seed Demand Forecasting",
    page_icon="🌱",
    layout="wide",
    initial_sidebar_state="expanded"
)

# --- Styling ---
st.markdown("""
<style>
    .main-header {font-size: 2rem; font-weight: bold; color: #2d6a4f;}
    .metric-card {background: #f0faf0; padding: 1rem; border-radius: 8px; border-left: 4px solid #2d6a4f;}
    .brand-badge {background: #40916c; color: white; padding: 2px 8px; border-radius: 4px; font-size: 0.8rem;}
    .stMetric label {font-size: 0.85rem !important;}
</style>
""", unsafe_allow_html=True)

# --- API helpers ---
def api_get(endpoint, params=None):
    try:
        r = requests.get(f"{API_URL}{endpoint}", params=params, timeout=10)
        r.raise_for_status()
        return r.json()
    except Exception as e:
        st.error(f"API Error: {e}")
        return None

def api_post(endpoint, data):
    try:
        r = requests.post(f"{API_URL}{endpoint}", json=data, timeout=30)
        r.raise_for_status()
        return r.json()
    except Exception as e:
        st.error(f"API Error: {e}")
        return None

# --- Header ---
st.markdown('<div class="main-header">🌱 AgriCast — Seed Demand Forecasting</div>', unsafe_allow_html=True)
st.markdown("*AI-powered demand forecasting for **NO.5 Seeds** and **Bejo Seeds** distribution network*")
st.divider()

# --- Sidebar ---
with st.sidebar:
    st.image("https://img.icons8.com/color/96/plant-under-sun.png", width=80)
    st.title("Controls")

    skus_data = api_get("/skus") or []
    sku_options = {f"{s['sku']} ({s['brand']})": s['sku'] for s in skus_data}
    regions = api_get("/regions") or ["Guntur", "Krishna", "Prakasam"]

    selected_display = st.selectbox("Select SKU", list(sku_options.keys()) if sku_options else ["NO5-CHILLI-HOT (NO.5 Seeds)"])
    selected_sku = sku_options.get(selected_display, "NO5-CHILLI-HOT")
    selected_region = st.selectbox("Select Region", regions)
    weeks_ahead = st.slider("Forecast Horizon (weeks)", 1, 8, 4)
    last_n_weeks = st.slider("Historical weeks to show", 12, 52, 26)

    st.divider()
    brand_filter = st.radio("Brand Filter", ["All", "NO.5 Seeds", "Bejo Seeds"])
    run_forecast = st.button("🔮 Generate Forecast", type="primary", use_container_width=True)

# --- Main content ---
tab1, tab2, tab3, tab4 = st.tabs(["📊 Overview", "🔮 Forecast", "🗺️ Regional Analysis", "📈 Model Performance"])

# ── TAB 1: OVERVIEW ──
with tab1:
    st.subheader("Business Overview")

    brand_param = None if brand_filter == "All" else brand_filter
    summary = api_get("/sales/summary", params={"brand": brand_param} if brand_param else {})

    if summary:
        col1, col2, col3, col4 = st.columns(4)
        with col1:
            st.metric("Total Units Sold", f"{summary['total_quantity_sold']:,}")
        with col2:
            st.metric("Total Revenue", f"₹{summary['total_revenue']:,.0f}")
        with col3:
            st.metric("Avg Weekly Demand", f"{summary['avg_weekly_demand']:.0f} packets")
        with col4:
            st.metric("Top Region", summary['top_region'])

        col5, col6 = st.columns(2)
        with col5:
            brand_data = summary.get("by_brand", {})
            fig_brand = px.pie(
                values=list(brand_data.values()),
                names=list(brand_data.keys()),
                title="Sales by Brand",
                color_discrete_sequence=["#2d6a4f", "#74c69d"]
            )
            st.plotly_chart(fig_brand, use_container_width=True)

        with col6:
            season_data = summary.get("by_season", {})
            fig_season = px.bar(
                x=list(season_data.keys()),
                y=list(season_data.values()),
                title="Demand by Season",
                color=list(season_data.keys()),
                color_discrete_map={"Kharif": "#52b788", "Rabi": "#2d6a4f", "Summer": "#b7e4c7"},
                labels={"x": "Season", "y": "Total Units"}
            )
            fig_season.update_layout(showlegend=False)
            st.plotly_chart(fig_season, use_container_width=True)

    # Seasonal heatmap
    st.subheader("Seasonal Demand Heatmap by Crop Type")
    seasonal = api_get("/demand/seasonal", params={"brand": brand_param} if brand_param else {})
    if seasonal:
        seasonal_df = pd.DataFrame(seasonal)
        pivot = seasonal_df.pivot(index="crop_type", columns="season", values="avg_weekly_demand").fillna(0)
        fig_heat = px.imshow(
            pivot, text_auto=".0f",
            color_continuous_scale="Greens",
            title="Avg Weekly Demand (packets) by Crop × Season",
            labels={"color": "Avg Demand"}
        )
        st.plotly_chart(fig_heat, use_container_width=True)

# ── TAB 2: FORECAST ──
with tab2:
    st.subheader(f"Demand Forecast — {selected_sku} | {selected_region}")

    # Historical chart
    hist_data = api_get("/sales/timeseries", params={
        "sku": selected_sku, "region": selected_region, "last_n_weeks": last_n_weeks
    })

    if hist_data and hist_data.get("data"):
        hist_df = pd.DataFrame(hist_data["data"])
        hist_df["date"] = pd.to_datetime(hist_df["date"])

        fig = go.Figure()
        fig.add_trace(go.Scatter(
            x=hist_df["date"], y=hist_df["quantity_sold"],
            mode="lines+markers", name="Historical Sales",
            line=dict(color="#2d6a4f", width=2),
            marker=dict(size=4)
        ))

        if run_forecast:
            with st.spinner("Running XGBoost forecast..."):
                forecast_result = api_post("/forecast", {
                    "sku": selected_sku, "region": selected_region, "weeks_ahead": weeks_ahead
                })

            if forecast_result and forecast_result.get("forecasts"):
                fc_df = pd.DataFrame(forecast_result["forecasts"])
                fc_df["forecast_date"] = pd.to_datetime(fc_df["forecast_date"])

                # Confidence band
                fig.add_trace(go.Scatter(
                    x=pd.concat([fc_df["forecast_date"], fc_df["forecast_date"].iloc[::-1]]),
                    y=pd.concat([fc_df["upper_bound"], fc_df["lower_bound"].iloc[::-1]]),
                    fill="toself", fillcolor="rgba(116,198,157,0.2)",
                    line=dict(color="rgba(255,255,255,0)"),
                    name="80% Confidence Interval"
                ))
                fig.add_trace(go.Scatter(
                    x=fc_df["forecast_date"], y=fc_df["predicted_quantity"],
                    mode="lines+markers", name="Forecast",
                    line=dict(color="#d62728", width=2, dash="dash"),
                    marker=dict(size=8, symbol="diamond")
                ))

                # forecast start marker removed (plotly version incompatibility)

                # Stock recommendation table
                st.subheader("📦 Stock Recommendations")
                rec_df = fc_df[["forecast_date", "predicted_quantity", "lower_bound", "upper_bound", "confidence_score"]].copy()
                rec_df["forecast_date"] = rec_df["forecast_date"].dt.strftime("%Y-%m-%d")
                rec_df["recommended_stock"] = (rec_df["upper_bound"] * 1.1).astype(int)
                rec_df["confidence_score"] = (rec_df["confidence_score"] * 100).round(1).astype(str) + "%"
                rec_df.columns = ["Week", "Expected Demand", "Low", "High", "Confidence", "Recommended Stock"]
                st.table(rec_df)

        fig.update_layout(
            title=f"{selected_sku} Weekly Demand — {selected_region}",
            xaxis_title="Week",
            yaxis_title="Packets",
            hovermode="x unified",
            height=450,
            legend=dict(yanchor="top", y=0.99, xanchor="left", x=0.01)
        )
        st.plotly_chart(fig, use_container_width=True)

# ── TAB 3: REGIONAL ──
with tab3:
    st.subheader("Regional Demand Distribution")
    regional = api_get("/demand/regional", params={"sku": selected_sku})
    if regional:
        reg_df = pd.DataFrame(regional).sort_values("total_quantity", ascending=False)
        fig_reg = px.bar(
            reg_df, x="region", y="total_quantity",
            color="avg_weekly", color_continuous_scale="Greens",
            title=f"Total Demand by Region — {selected_sku}",
            labels={"total_quantity": "Total Units", "avg_weekly": "Avg Weekly"}
        )
        st.plotly_chart(fig_reg, use_container_width=True)

        col1, col2 = st.columns(2)
        with col1:
            fig_rev = px.pie(reg_df, values="total_revenue", names="region",
                           title="Revenue Share by Region", color_discrete_sequence=px.colors.sequential.Greens_r)
            st.plotly_chart(fig_rev, use_container_width=True)
        with col2:
            st.dataframe(reg_df[["region", "total_quantity", "avg_weekly", "total_revenue"]]
                        .rename(columns={"total_quantity": "Total Units", "avg_weekly": "Avg Weekly",
                                        "total_revenue": "Revenue (₹)"}),
                        use_container_width=True, hide_index=True)

# ── TAB 4: MODEL METRICS ──
with tab4:
    st.subheader("Model Performance Metrics")
    metrics = api_get("/metrics")
    if metrics:
        col1, col2, col3 = st.columns(3)
        with col1:
            st.metric("Models Trained", metrics["model_count"])
        with col2:
            st.metric("Average MAE", f"{metrics['avg_mae']:.1f} packets")
        with col3:
            st.metric("Best Model MAE", f"{metrics['best_mae']:.1f} packets")

        per_sku = metrics.get("per_sku", {})
        if per_sku:
            metrics_df = pd.DataFrame([
                {"SKU": k, "MAE": v["mae"], "RMSE": v["rmse"], "R²": v["r2"], "MAPE (%)": v["mape"]}
                for k, v in per_sku.items()
            ]).sort_values("MAE")

            fig_mae = px.bar(
                metrics_df, x="SKU", y="MAE",
                title="MAE by SKU (lower is better)",
                color="MAE", color_continuous_scale="RdYlGn_r"
            )
            fig_mae.update_xaxes(tickangle=45)
            st.plotly_chart(fig_mae, use_container_width=True)
            st.dataframe(metrics_df, use_container_width=True, hide_index=True)

        st.caption("MAE = Mean Absolute Error (packets). Lower is better. MLflow run details: http://localhost:5000")
