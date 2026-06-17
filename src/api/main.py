"""
AgriCast FastAPI Backend
REST API for forecasts, model metrics, and sales data
"""

from fastapi import FastAPI, HTTPException, Query
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from typing import Optional, List
import pandas as pd
import numpy as np
import os
import json
import sys
from datetime import datetime

sys.path.insert(0, "/app/src")
sys.path.insert(0, "src")

app = FastAPI(
    title="AgriCast API",
    description="Seed demand forecasting for NO.5 and Bejo Seeds distribution",
    version="1.0.0"
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

DATA_PATH = os.getenv("DATA_PATH", "data/seed_sales.csv")
MODEL_DIR = os.getenv("MODEL_DIR", "models")

# Cache dataframe in memory
_df_cache = None

def get_df():
    global _df_cache
    if _df_cache is None:
        if not os.path.exists(DATA_PATH):
            raise HTTPException(status_code=503, detail="Data not found. Run data generator first.")
        _df_cache = pd.read_csv(DATA_PATH)
        _df_cache["date"] = pd.to_datetime(_df_cache["date"])
    return _df_cache

# --- Pydantic models ---
class ForecastRequest(BaseModel):
    sku: str
    region: str
    weeks_ahead: int = 4

class ForecastResponse(BaseModel):
    sku: str
    region: str
    forecasts: List[dict]
    model_version: str = "xgb_v1"

# --- Routes ---

@app.get("/")
def root():
    return {"message": "AgriCast API", "status": "running", "docs": "/docs"}

@app.get("/health")
def health():
    return {"status": "healthy", "timestamp": datetime.now().isoformat()}

@app.get("/skus")
def get_skus():
    """List all available SKUs"""
    df = get_df()
    skus = df.groupby(["sku", "brand", "crop_type"]).size().reset_index()[["sku", "brand", "crop_type"]]
    return skus.to_dict(orient="records")

@app.get("/regions")
def get_regions():
    """List all regions"""
    df = get_df()
    return df["region"].unique().tolist()

@app.get("/sales/summary")
def sales_summary(
    sku: Optional[str] = None,
    region: Optional[str] = None,
    brand: Optional[str] = None
):
    """Aggregated sales summary with optional filters"""
    df = get_df()
    if sku:
        df = df[df["sku"] == sku]
    if region:
        df = df[df["region"] == region]
    if brand:
        df = df[df["brand"] == brand]

    summary = {
        "total_records": len(df),
        "total_quantity_sold": int(df["quantity_sold"].sum()),
        "total_revenue": float(df["revenue"].sum()),
        "avg_weekly_demand": float(df["quantity_sold"].mean()),
        "top_sku": df.groupby("sku")["quantity_sold"].sum().idxmax(),
        "top_region": df.groupby("region")["quantity_sold"].sum().idxmax(),
        "date_range": {
            "start": str(df["date"].min().date()),
            "end": str(df["date"].max().date())
        },
        "by_brand": df.groupby("brand")["quantity_sold"].sum().to_dict(),
        "by_season": df.groupby("season")["quantity_sold"].sum().to_dict(),
    }
    return summary

@app.get("/sales/timeseries")
def sales_timeseries(
    sku: str = Query(..., description="SKU code e.g. NO5-CHILLI-HOT"),
    region: str = Query(..., description="Region e.g. Guntur"),
    last_n_weeks: int = Query(52, description="Number of recent weeks to return")
):
    """Historical weekly sales timeseries for a SKU+region"""
    df = get_df()
    filtered = df[(df["sku"] == sku) & (df["region"] == region)].sort_values("date")
    if filtered.empty:
        raise HTTPException(status_code=404, detail=f"No data found for {sku} in {region}")

    recent = filtered.tail(last_n_weeks)
    return {
        "sku": sku,
        "region": region,
        "data": recent[["date", "quantity_sold", "revenue", "season", "temperature_avg", "rainfall_mm"]]
                      .assign(date=lambda x: x["date"].dt.strftime("%Y-%m-%d"))
                      .to_dict(orient="records")
    }

@app.post("/forecast", response_model=ForecastResponse)
def get_forecast(req: ForecastRequest):
    """Generate 4-week demand forecast for a SKU + region"""
    df = get_df()
    model_path = f"{MODEL_DIR}/model_{req.sku}.pkl"

    if not os.path.exists(model_path):
        raise HTTPException(
            status_code=404,
            detail=f"Model not trained for SKU {req.sku}. Run training pipeline first."
        )

    try:
        from pipeline.predict import forecast_sku
        forecasts = forecast_sku(req.sku, req.region, df, req.weeks_ahead)
        return ForecastResponse(sku=req.sku, region=req.region, forecasts=forecasts)
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

@app.get("/forecast/all")
def forecast_all(weeks_ahead: int = 4):
    """Batch forecast for all trained SKUs"""
    df = get_df()
    try:
        from pipeline.predict import forecast_all_skus
        result_df = forecast_all_skus(df, weeks_ahead)
        return {"forecasts": result_df.to_dict(orient="records"), "total": len(result_df)}
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

@app.get("/metrics")
def get_model_metrics():
    """Return training metrics for all models"""
    metrics_path = f"{MODEL_DIR}/metrics_summary.json"
    if not os.path.exists(metrics_path):
        raise HTTPException(status_code=404, detail="No metrics found. Train models first.")
    with open(metrics_path) as f:
        metrics = json.load(f)

    # Compute overall stats
    maes = [v["mae"] for v in metrics.values()]
    return {
        "model_count": len(metrics),
        "avg_mae": round(np.mean(maes), 2),
        "best_mae": round(min(maes), 2),
        "worst_mae": round(max(maes), 2),
        "per_sku": metrics
    }

@app.get("/demand/seasonal")
def seasonal_demand(brand: Optional[str] = None):
    """Average demand by season and crop type"""
    df = get_df()
    if brand:
        df = df[df["brand"] == brand]
    seasonal = df.groupby(["season", "crop_type"])["quantity_sold"].mean().reset_index()
    seasonal.columns = ["season", "crop_type", "avg_weekly_demand"]
    return seasonal.to_dict(orient="records")

@app.get("/demand/regional")
def regional_demand(sku: Optional[str] = None):
    """Total demand by region"""
    df = get_df()
    if sku:
        df = df[df["sku"] == sku]
    regional = df.groupby("region").agg(
        total_quantity=("quantity_sold", "sum"),
        avg_weekly=("quantity_sold", "mean"),
        total_revenue=("revenue", "sum")
    ).reset_index()
    return regional.to_dict(orient="records")
