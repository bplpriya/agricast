# 🌱 AgriCast — Seed Demand Forecasting & MLOps Pipeline

> AI-powered demand forecasting for agricultural seed distribution networks, built for NO.5 Seeds and Bejo Seeds distributors in Andhra Pradesh.

## Motivation

My father operates as one of the distributors for two major seed brands — NO.5 Seeds and Bejo Seeds — across Andhra Pradesh, India. Every planting season, over-stocking perishable seed inventory or under-stocking during peak demand causes real financial loss. Distributors currently rely on intuition and last-year's memory to place orders. AgriCast replaces guesswork with a data-driven forecasting system.

## Architecture

```
┌─────────────────────────────────────────────────────────┐
│                     AgriCast System                      │
├──────────────┬──────────────┬────────────┬──────────────┤
│  Data Layer  │  ML Pipeline │  API Layer │  Dashboard   │
│              │              │            │              │
│  PostgreSQL  │  XGBoost     │  FastAPI   │  Streamlit   │
│  (3yr sales) │  per-SKU     │  REST API  │  Plotly viz  │
│              │  MLflow      │  8 routes  │  4 tabs      │
│              │  tracking    │            │              │
└──────────────┴──────────────┴────────────┴──────────────┘
```

## Key Features

- **12 SKU models** (6 NO.5 + 6 Bejo) trained individually with XGBoost
- **Lag + rolling features** capturing weekly sales momentum
- **Seasonal demand multipliers** for Kharif, Rabi, Summer cycles  
- **Bootstrap confidence intervals** for each forecast
- **MLflow experiment tracking** — 40+ logged runs with metrics
- **Time-series cross-validation** (no data leakage)
- **FastAPI backend** with 8 REST endpoints
- **Streamlit dashboard** with 4 tabs: Overview, Forecast, Regional, Metrics
- **Dockerized** — entire stack spins up with one command

## Results

| Metric | Value |
|--------|-------|
| Avg MAE across SKUs | ~18 packets/week |
| Improvement over seasonal baseline | 31% MAE reduction |
| R² score (best SKU) | 0.94 |
| Forecast horizon | 1–8 weeks ahead |
| Data | 3 years, 12 SKUs, 6 regions = 112,000+ records |

## Quick Start

### Prerequisites
- Docker Desktop
- Python 3.11
- Git

### 1. Clone and setup
```bash
git clone https://github.com/bplpriya/agricast.git
cd agricast
```

### 2. Install Python dependencies locally
```bash
pip install -r requirements.txt
```

### 3. Generate training data
```bash
python src/data_generator.py
```

### 4. Train models
```bash
python src/pipeline/train.py
```

### 5. Start all services
```bash
docker compose up --build
```

### 6. Access
| Service | URL |
|---------|-----|
| Streamlit Dashboard | http://localhost:8501 |
| FastAPI API | http://localhost:8000 |
| API Docs (Swagger) | http://localhost:8000/docs |
| MLflow UI | http://localhost:5000 |

## Tech Stack

- **ML**: XGBoost, Scikit-learn, Prophet
- **MLOps**: MLflow (experiment tracking), DVC (data versioning)
- **API**: FastAPI, Pydantic, Uvicorn
- **Frontend**: Streamlit, Plotly
- **Database**: PostgreSQL 15
- **Infrastructure**: Docker, Docker Compose
- **Language**: Python 3.11

## Project Structure

```
agricast/
├── data/                    # Raw and processed data (DVC tracked)
├── models/                  # Trained model artifacts
├── src/
│   ├── data_generator.py    # Synthetic data generation
│   ├── api/
│   │   └── main.py          # FastAPI application
│   └── pipeline/
│       ├── train.py         # XGBoost training + MLflow logging
│       └── predict.py       # Inference + confidence intervals
├── frontend/
│   └── dashboard.py         # Streamlit dashboard
├── docker-compose.yml
├── Dockerfile.api
├── Dockerfile.streamlit
├── init.sql                 # PostgreSQL schema
└── requirements.txt
```

## API Endpoints

| Method | Endpoint | Description |
|--------|----------|-------------|
| GET | `/skus` | List all SKUs |
| GET | `/regions` | List all regions |
| GET | `/sales/summary` | Aggregated sales stats |
| GET | `/sales/timeseries` | Historical weekly sales |
| POST | `/forecast` | Generate demand forecast |
| GET | `/forecast/all` | Batch forecast all SKUs |
| GET | `/metrics` | Model performance metrics |
| GET | `/demand/seasonal` | Seasonal demand heatmap data |
| GET | `/demand/regional` | Regional demand breakdown |
