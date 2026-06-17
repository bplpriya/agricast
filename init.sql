-- AgriCast Database Schema

CREATE TABLE IF NOT EXISTS seed_sales (
    id SERIAL PRIMARY KEY,
    date DATE NOT NULL,
    sku VARCHAR(100) NOT NULL,
    brand VARCHAR(100) NOT NULL,
    crop_type VARCHAR(100) NOT NULL,
    region VARCHAR(100) NOT NULL,
    quantity_sold INTEGER NOT NULL,
    price_per_unit DECIMAL(10,2) NOT NULL,
    revenue DECIMAL(12,2) NOT NULL,
    temperature_avg DECIMAL(5,2),
    rainfall_mm DECIMAL(7,2),
    season VARCHAR(50),
    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
);

CREATE TABLE IF NOT EXISTS forecasts (
    id SERIAL PRIMARY KEY,
    forecast_date DATE NOT NULL,
    sku VARCHAR(100) NOT NULL,
    region VARCHAR(100) NOT NULL,
    predicted_quantity INTEGER NOT NULL,
    lower_bound INTEGER NOT NULL,
    upper_bound INTEGER NOT NULL,
    model_version VARCHAR(50),
    confidence_score DECIMAL(5,4),
    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
);

CREATE TABLE IF NOT EXISTS model_metrics (
    id SERIAL PRIMARY KEY,
    model_name VARCHAR(100) NOT NULL,
    model_version VARCHAR(50) NOT NULL,
    sku VARCHAR(100),
    mae DECIMAL(10,4),
    rmse DECIMAL(10,4),
    mape DECIMAL(10,4),
    r2_score DECIMAL(10,4),
    training_date TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
    mlflow_run_id VARCHAR(200)
);

CREATE TABLE IF NOT EXISTS retraining_log (
    id SERIAL PRIMARY KEY,
    triggered_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
    trigger_reason VARCHAR(200),
    skus_retrained TEXT[],
    mae_before DECIMAL(10,4),
    mae_after DECIMAL(10,4),
    status VARCHAR(50) DEFAULT 'success'
);

-- Indexes for fast querying
CREATE INDEX IF NOT EXISTS idx_sales_date ON seed_sales(date);
CREATE INDEX IF NOT EXISTS idx_sales_sku ON seed_sales(sku);
CREATE INDEX IF NOT EXISTS idx_forecasts_date ON forecasts(forecast_date);
CREATE INDEX IF NOT EXISTS idx_forecasts_sku ON forecasts(sku);
