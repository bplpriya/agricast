"""
AgriCast Data Generator
Generates 3 years of realistic seed sales data for NO.5 and Bejo Seeds distribution
"""

import pandas as pd
import numpy as np
from datetime import datetime, timedelta
import random
import os

random.seed(42)
np.random.seed(42)

# --- Configuration ---
BRANDS = ["NO.5 Seeds", "Bejo Seeds"]

CROP_VARIETIES = {
    "NO.5 Seeds": [
        ("NO5-CHILLI-HOT", "Chilli", 100000.0),
        ("NO5-CHILLI-MILD", "Chilli", 100000.0),
        ("NO5-TOMATO-HYBRID", "Tomato", 95000.0),
        ("NO5-TOMATO-CHERRY", "Tomato", 95000.0),
        ("NO5-PEPPER-GREEN", "Pepper", 90000.0),
        ("NO5-BRINJAL-LONG", "Brinjal", 80000.0),
    ],
    "Bejo Seeds": [
        ("BEJO-CABBAGE-GOLDEN", "Cabbage", 85000.0),
        ("BEJO-CAULIFLOWER-WHITE", "Cauliflower", 95000.0),
        ("BEJO-ONION-RED", "Onion", 75000.0),
        ("BEJO-CARROT-NANTES", "Carrot", 85000.0),
        ("BEJO-SPINACH-GIANT", "Spinach", 70000.0),
        ("BEJO-CUCUMBER-HYBRID", "Cucumber", 90000.0),
    ]
}

REGIONS = ["Guntur", "Krishna", "Prakasam", "Nellore", "Kurnool", "Kadapa"]

SEASONS = {
    1: "Rabi", 2: "Rabi", 3: "Rabi",
    4: "Summer", 5: "Summer", 6: "Summer",
    7: "Kharif", 8: "Kharif", 9: "Kharif",
    10: "Kharif", 11: "Rabi", 12: "Rabi"
}

# Seasonal demand multipliers per crop type
SEASONAL_DEMAND = {
    "Chilli": {"Kharif": 2.5, "Rabi": 1.8, "Summer": 0.6},
    "Tomato": {"Kharif": 1.5, "Rabi": 2.2, "Summer": 0.8},
    "Pepper": {"Kharif": 2.0, "Rabi": 1.5, "Summer": 0.7},
    "Brinjal": {"Kharif": 1.8, "Rabi": 1.4, "Summer": 1.0},
    "Cabbage": {"Kharif": 0.5, "Rabi": 2.8, "Summer": 0.4},
    "Cauliflower": {"Kharif": 0.4, "Rabi": 3.0, "Summer": 0.3},
    "Onion": {"Kharif": 1.2, "Rabi": 2.0, "Summer": 1.5},
    "Carrot": {"Kharif": 0.8, "Rabi": 2.5, "Summer": 0.5},
    "Spinach": {"Kharif": 1.0, "Rabi": 2.2, "Summer": 0.6},
    "Cucumber": {"Kharif": 2.0, "Rabi": 0.8, "Summer": 2.5},
}

# Base weekly demand per SKU (packets)
BASE_DEMAND = {
    "NO5-CHILLI-HOT": 280,
    "NO5-CHILLI-MILD": 220,
    "NO5-TOMATO-HYBRID": 190,
    "NO5-TOMATO-CHERRY": 120,
    "NO5-PEPPER-GREEN": 160,
    "NO5-BRINJAL-LONG": 140,
    "BEJO-CABBAGE-GOLDEN": 175,
    "BEJO-CAULIFLOWER-WHITE": 155,
    "BEJO-ONION-RED": 200,
    "BEJO-CARROT-NANTES": 130,
    "BEJO-SPINACH-GIANT": 110,
    "BEJO-CUCUMBER-HYBRID": 145,
}

def get_weather(date, region):
    """Simulate realistic Andhra Pradesh weather patterns"""
    month = date.month
    base_temp = {
        1: 24, 2: 27, 3: 31, 4: 35, 5: 38,
        6: 34, 7: 30, 8: 29, 9: 30, 10: 28,
        11: 25, 12: 22
    }[month]
    temp = base_temp + np.random.normal(0, 2)

    # Monsoon rainfall pattern
    if month in [6, 7, 8, 9]:
        rainfall = max(0, np.random.normal(80, 30))
    elif month in [10, 11]:
        rainfall = max(0, np.random.normal(40, 20))
    else:
        rainfall = max(0, np.random.normal(5, 8))

    return round(temp, 1), round(rainfall, 1)

def generate_weekly_demand(sku, crop_type, base_demand, date, region, year_idx):
    """Generate realistic weekly demand with trends, seasonality, and noise"""
    season = SEASONS[date.month]
    seasonal_mult = SEASONAL_DEMAND[crop_type][season]

    # Year-over-year growth trend (~12% annual)
    growth = 1 + (0.12 * year_idx)

    # Regional variation
    region_mult = {
        "Guntur": 1.4,   # Chilli capital
        "Krishna": 1.2,
        "Prakasam": 1.1,
        "Nellore": 0.9,
        "Kurnool": 1.0,
        "Kadapa": 0.8
    }[region]

    # Week of month effect (farmers buy early in month after receiving income)
    week_of_month = (date.day - 1) // 7
    week_mult = [1.3, 1.1, 0.9, 0.7][min(week_of_month, 3)]

    # Random noise
    noise = np.random.normal(1.0, 0.12)

    demand = base_demand * seasonal_mult * growth * region_mult * week_mult * noise
    return max(0, int(demand))

def generate_dataset(start_date="2022-01-01", end_date="2024-12-31"):
    """Generate full 3-year weekly sales dataset"""
    print("Generating AgriCast dataset...")
    records = []

    current = datetime.strptime(start_date, "%Y-%m-%d")
    end = datetime.strptime(end_date, "%Y-%m-%d")
    year_start = current.year

    while current <= end:
        year_idx = current.year - year_start
        season = SEASONS[current.month]

        for brand, skus in CROP_VARIETIES.items():
            for sku, crop_type, base_price in skus:
                for region in REGIONS:
                    temp, rainfall = get_weather(current, region)
                    base_demand = BASE_DEMAND[sku]
                    qty = generate_weekly_demand(sku, crop_type, base_demand, current, region, year_idx)

                    # Price fluctuates slightly with demand
                    price = base_price * (1 + np.random.normal(0, 0.05))
                    revenue = round(qty * price, 2)

                    records.append({
                        "date": current.strftime("%Y-%m-%d"),
                        "sku": sku,
                        "brand": brand,
                        "crop_type": crop_type,
                        "region": region,
                        "quantity_sold": qty,
                        "price_per_unit": round(price, 2),
                        "revenue": revenue,
                        "temperature_avg": temp,
                        "rainfall_mm": rainfall,
                        "season": season
                    })

        current += timedelta(weeks=1)

    df = pd.DataFrame(records)
    print(f"Generated {len(df):,} records across {df['sku'].nunique()} SKUs, {df['region'].nunique()} regions")
    print(f"Date range: {df['date'].min()} to {df['date'].max()}")
    print(f"Total revenue: ₹{df['revenue'].sum():,.0f}")
    return df

if __name__ == "__main__":
    os.makedirs("data", exist_ok=True)
    df = generate_dataset()
    df.to_csv("data/seed_sales.csv", index=False)
    print("\nSaved to data/seed_sales.csv")
    print(df.head())
    print("\nSample by brand:")
    print(df.groupby("brand")["quantity_sold"].sum())
