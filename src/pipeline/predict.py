"""
AgriCast Inference Engine
Generates 4-week ahead forecasts with confidence intervals
"""

import pandas as pd
import numpy as np
import joblib
import json
import os
from datetime import datetime, timedelta

MODEL_DIR = os.getenv("MODEL_DIR", "models")

FEATURE_COLS = [
    "week_of_year", "month", "quarter", "year_idx", "week_of_month",
    "season_enc", "region_enc",
    "temperature_avg", "rainfall_mm", "temp_rainfall_interaction",
    "lag_1w", "lag_2w", "lag_4w", "lag_8w",
    "rolling_mean_4w", "rolling_std_4w",
    "rolling_mean_8w", "rolling_std_8w",
]

SEASON_MAP = {1:"Rabi",2:"Rabi",3:"Rabi",4:"Summer",5:"Summer",6:"Summer",
              7:"Kharif",8:"Kharif",9:"Kharif",10:"Kharif",11:"Rabi",12:"Rabi"}
SEASON_ENC = {"Kharif": 0, "Rabi": 1, "Summer": 2}

def load_model(sku):
    path = f"{MODEL_DIR}/model_{sku}.pkl"
    if not os.path.exists(path):
        raise FileNotFoundError(f"Model not found for SKU: {sku}. Train first.")
    return joblib.load(path)

def load_region_map():
    with open(f"{MODEL_DIR}/region_map.json") as f:
        return json.load(f)

def get_forecast_features(sku, region, historical_df, forecast_date, region_map):
    """Build feature vector for a single future week"""
    date = pd.to_datetime(forecast_date)
    season = SEASON_MAP[date.month]

    # Get recent history for lag/rolling features
    hist = historical_df[
        (historical_df["sku"] == sku) &
        (historical_df["region"] == region)
    ].sort_values("date")

    recent_qty = hist["quantity_sold"].values

    if len(recent_qty) < 8:
        raise ValueError(f"Need at least 8 weeks of history for {sku}/{region}")

    features = {
        "week_of_year": date.isocalendar().week,
        "month": date.month,
        "quarter": (date.month - 1) // 3 + 1,
        "year_idx": date.year - 2022,
        "week_of_month": (date.day - 1) // 7,
        "season_enc": SEASON_ENC[season],
        "region_enc": region_map.get(region, 0),
        "temperature_avg": hist["temperature_avg"].iloc[-1] if "temperature_avg" in hist else 28.0,
        "rainfall_mm": hist["rainfall_mm"].iloc[-1] if "rainfall_mm" in hist else 15.0,
        "lag_1w": recent_qty[-1],
        "lag_2w": recent_qty[-2],
        "lag_4w": recent_qty[-4],
        "lag_8w": recent_qty[-8],
        "rolling_mean_4w": np.mean(recent_qty[-4:]),
        "rolling_std_4w": np.std(recent_qty[-4:]),
        "rolling_mean_8w": np.mean(recent_qty[-8:]),
        "rolling_std_8w": np.std(recent_qty[-8:]),
    }
    features["temp_rainfall_interaction"] = features["temperature_avg"] * features["rainfall_mm"]
    return pd.DataFrame([features])[FEATURE_COLS]

def forecast_sku(sku, region, historical_df, weeks_ahead=4):
    """Generate multi-week forecast with prediction intervals via bootstrap"""
    model = load_model(sku)
    region_map = load_region_map()
    historical_df = historical_df.copy()
    historical_df["date"] = pd.to_datetime(historical_df["date"])

    last_date = historical_df[historical_df["sku"] == sku]["date"].max()
    forecasts = []

    for w in range(1, weeks_ahead + 1):
        forecast_date = last_date + timedelta(weeks=w)

        features = get_forecast_features(sku, region, historical_df, forecast_date, region_map)
        base_pred = float(model.predict(features)[0])
        base_pred = max(0, base_pred)

        # Bootstrap confidence intervals (simulate model uncertainty)
        bootstrap_preds = []
        for _ in range(100):
            noise_features = features.copy()
            for col in ["lag_1w", "lag_2w", "rolling_mean_4w"]:
                noise_features[col] = noise_features[col] * np.random.normal(1, 0.08)
            bp = max(0, float(model.predict(noise_features)[0]))
            bootstrap_preds.append(bp)

        lower = max(0, int(np.percentile(bootstrap_preds, 10)))
        upper = int(np.percentile(bootstrap_preds, 90))
        confidence = 1 - (np.std(bootstrap_preds) / (base_pred + 1e-8))

        forecasts.append({
            "forecast_date": forecast_date.strftime("%Y-%m-%d"),
            "sku": sku,
            "region": region,
            "predicted_quantity": int(base_pred),
            "lower_bound": lower,
            "upper_bound": upper,
            "confidence_score": round(min(max(confidence, 0), 1), 4),
            "week_ahead": w
        })

        # Add forecast to history so next iteration can use it as a lag
        new_row = historical_df[
            (historical_df["sku"] == sku) &
            (historical_df["region"] == region)
        ].iloc[-1:].copy()
        new_row["date"] = forecast_date
        new_row["quantity_sold"] = int(base_pred)
        historical_df = pd.concat([historical_df, new_row], ignore_index=True)

    return forecasts

def forecast_all_skus(historical_df, weeks_ahead=4):
    """Batch forecast for all SKUs across all regions"""
    all_forecasts = []
    skus = historical_df["sku"].unique()
    regions = historical_df["region"].unique()

    for sku in skus:
        model_path = f"{MODEL_DIR}/model_{sku}.pkl"
        if not os.path.exists(model_path):
            print(f"  Skipping {sku} — model not trained yet")
            continue
        for region in regions:
            try:
                preds = forecast_sku(sku, region, historical_df, weeks_ahead)
                all_forecasts.extend(preds)
            except Exception as e:
                print(f"  Error forecasting {sku}/{region}: {e}")

    return pd.DataFrame(all_forecasts)

if __name__ == "__main__":
    import sys
    sys.path.insert(0, "src")
    df = pd.read_csv("data/seed_sales.csv")
    print("Running forecast for NO5-CHILLI-HOT in Guntur...")
    preds = forecast_sku("NO5-CHILLI-HOT", "Guntur", df, weeks_ahead=4)
    for p in preds:
        print(f"  Week {p['week_ahead']} ({p['forecast_date']}): "
              f"{p['predicted_quantity']} packets "
              f"[{p['lower_bound']} – {p['upper_bound']}] "
              f"confidence: {p['confidence_score']:.2%}")
