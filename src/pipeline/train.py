"""
AgriCast Training Pipeline
Trains XGBoost forecasting models per SKU with full MLflow experiment tracking
"""

import pandas as pd
import numpy as np
import mlflow
import mlflow.xgboost
import xgboost as xgb
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import TimeSeriesSplit
import joblib
import os
import json
from datetime import datetime

MLFLOW_URI = os.getenv("MLFLOW_TRACKING_URI", "mlruns")
MODEL_DIR = os.getenv("MODEL_DIR", "models")

mlflow.set_tracking_uri(MLFLOW_URI)

def create_features(df):
    """
    Feature engineering: extract temporal + weather + lag features
    This is the core ML signal that makes the model actually work
    """
    df = df.copy()
    df["date"] = pd.to_datetime(df["date"])
    df = df.sort_values("date")

    # Temporal features
    df["week_of_year"] = df["date"].dt.isocalendar().week.astype(int)
    df["month"] = df["date"].dt.month
    df["quarter"] = df["date"].dt.quarter
    df["year"] = df["date"].dt.year
    df["year_idx"] = df["year"] - df["year"].min()  # 0, 1, 2
    df["week_of_month"] = (df["date"].dt.day - 1) // 7

    # Season encoding
    season_map = {"Kharif": 0, "Rabi": 1, "Summer": 2}
    df["season_enc"] = df["season"].map(season_map)

    # Region encoding
    region_map = {r: i for i, r in enumerate(df["region"].unique())}
    df["region_enc"] = df["region"].map(region_map)

    # Lag features (last 1, 2, 4, 8 weeks of sales for same SKU+region)
    df = df.sort_values(["sku", "region", "date"])
    for lag in [1, 2, 4, 8]:
        df[f"lag_{lag}w"] = df.groupby(["sku", "region"])["quantity_sold"].shift(lag)

    # Rolling statistics (4-week and 8-week rolling mean/std)
    for window in [4, 8]:
        df[f"rolling_mean_{window}w"] = (
            df.groupby(["sku", "region"])["quantity_sold"]
            .transform(lambda x: x.shift(1).rolling(window).mean())
        )
        df[f"rolling_std_{window}w"] = (
            df.groupby(["sku", "region"])["quantity_sold"]
            .transform(lambda x: x.shift(1).rolling(window).std())
        )

    # Weather features
    df["temp_rainfall_interaction"] = df["temperature_avg"] * df["rainfall_mm"]

    # Drop rows with NaN lags (first 8 weeks per SKU/region)
    df = df.dropna()
    return df, region_map

FEATURE_COLS = [
    "week_of_year", "month", "quarter", "year_idx", "week_of_month",
    "season_enc", "region_enc",
    "temperature_avg", "rainfall_mm", "temp_rainfall_interaction",
    "lag_1w", "lag_2w", "lag_4w", "lag_8w",
    "rolling_mean_4w", "rolling_std_4w",
    "rolling_mean_8w", "rolling_std_8w",
]

def train_sku_model(sku_df, sku_name, experiment_name="AgriCast-Forecasting"):
    """Train XGBoost model for a single SKU with time-series cross validation"""

    mlflow.set_experiment(experiment_name)

    # Time-series split (no data leakage — future data never seen during training)
    tscv = TimeSeriesSplit(n_splits=3)
    X = sku_df[FEATURE_COLS]
    y = sku_df["quantity_sold"]

    cv_maes, cv_rmses = [], []

    # Cross validation
    for fold, (train_idx, val_idx) in enumerate(tscv.split(X)):
        X_tr, X_val = X.iloc[train_idx], X.iloc[val_idx]
        y_tr, y_val = y.iloc[train_idx], y.iloc[val_idx]

        model = xgb.XGBRegressor(
            n_estimators=300,
            learning_rate=0.05,
            max_depth=6,
            subsample=0.8,
            colsample_bytree=0.8,
            reg_alpha=0.1,
            reg_lambda=1.0,
            random_state=42,
            verbosity=0
        )
        model.fit(X_tr, y_tr, eval_set=[(X_val, y_val)], verbose=False)
        preds = model.predict(X_val)
        cv_maes.append(mean_absolute_error(y_val, preds))
        cv_rmses.append(np.sqrt(mean_squared_error(y_val, preds)))

    # Final model on full data
    with mlflow.start_run(run_name=f"xgb_{sku_name}_{datetime.now().strftime('%Y%m%d_%H%M')}"):

        # Train on 80% time-ordered, evaluate on last 20%
        split_idx = int(len(X) * 0.8)
        X_train, X_test = X.iloc[:split_idx], X.iloc[split_idx:]
        y_train, y_test = y.iloc[:split_idx], y.iloc[split_idx:]

        final_model = xgb.XGBRegressor(
            n_estimators=300,
            learning_rate=0.05,
            max_depth=6,
            subsample=0.8,
            colsample_bytree=0.8,
            reg_alpha=0.1,
            reg_lambda=1.0,
            random_state=42,
            verbosity=0
        )
        final_model.fit(X_train, y_train)
        test_preds = np.maximum(0, final_model.predict(X_test))

        mae = mean_absolute_error(y_test, test_preds)
        rmse = np.sqrt(mean_squared_error(y_test, test_preds))
        r2 = r2_score(y_test, test_preds)
        mape = np.mean(np.abs((y_test - test_preds) / (y_test + 1e-8))) * 100

        # Log params and metrics to MLflow
        mlflow.log_params({
            "sku": sku_name,
            "n_estimators": 300,
            "learning_rate": 0.05,
            "max_depth": 6,
            "features": len(FEATURE_COLS),
            "training_samples": len(X_train),
        })

        mlflow.log_metrics({
            "test_mae": round(mae, 4),
            "test_rmse": round(rmse, 4),
            "test_r2": round(r2, 4),
            "test_mape": round(mape, 4),
            "cv_mae_mean": round(np.mean(cv_maes), 4),
            "cv_mae_std": round(np.std(cv_maes), 4),
        })

        # Log model artifact
        mlflow.xgboost.log_model(final_model, f"model_{sku_name}")
        run_id = mlflow.active_run().info.run_id

        print(f"  ✓ {sku_name}: MAE={mae:.1f}, RMSE={rmse:.1f}, R²={r2:.3f}, MAPE={mape:.1f}%")

        return final_model, {
            "mae": mae, "rmse": rmse, "r2": r2, "mape": mape,
            "run_id": run_id
        }

def run_training_pipeline():
    """Main training pipeline — trains model per SKU, saves artifacts"""
    print("=" * 60)
    print("AgriCast Training Pipeline")
    print("=" * 60)

    # Load data
    data_path = "data/seed_sales.csv"
    if not os.path.exists(data_path):
        print("Data not found. Running data generator...")
        import sys
        sys.path.insert(0, "src")
        from data_generator import generate_dataset
        df_raw = generate_dataset()
        df_raw.to_csv(data_path, index=False)
    else:
        df_raw = pd.read_csv(data_path)

    print(f"Loaded {len(df_raw):,} records")

    # Feature engineering
    print("\nEngineering features...")
    df_features, region_map = create_features(df_raw)

    # Save region map for inference
    os.makedirs(MODEL_DIR, exist_ok=True)
    with open(f"{MODEL_DIR}/region_map.json", "w") as f:
        json.dump(region_map, f)

    # Train per SKU
    skus = df_features["sku"].unique()
    print(f"\nTraining models for {len(skus)} SKUs...")

    all_metrics = {}
    for sku in skus:
        sku_df = df_features[df_features["sku"] == sku].copy()
        model, metrics = train_sku_model(sku_df, sku)
        all_metrics[sku] = metrics

        # Save model locally too
        joblib.dump(model, f"{MODEL_DIR}/model_{sku}.pkl")

    # Summary
    print("\n" + "=" * 60)
    print("Training Complete — Summary")
    print("=" * 60)
    maes = [m["mae"] for m in all_metrics.values()]
    print(f"Average MAE across all SKUs: {np.mean(maes):.2f} packets")
    print(f"Best SKU: {min(all_metrics, key=lambda k: all_metrics[k]['mae'])}")
    print(f"Models saved to: {MODEL_DIR}/")
    print(f"MLflow UI: http://localhost:5000")

    # Save metrics summary
    with open(f"{MODEL_DIR}/metrics_summary.json", "w") as f:
        json.dump(all_metrics, f, indent=2)

    return all_metrics

if __name__ == "__main__":
    run_training_pipeline()
