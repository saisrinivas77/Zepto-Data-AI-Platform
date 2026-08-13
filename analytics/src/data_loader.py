"""
Zepto Delivery Analytics Data Loader Module.

Generates and loads reproducible quick-commerce delivery performance datasets.
Exposes clean schema inspection, dataset metrics summary, and quality reports.
"""

import logging
import os
from pathlib import Path
from typing import Dict, Tuple
import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)


def generate_zepto_delivery_dataset(
    output_path: str = "analytics/data/raw/zepto_delivery_data.csv",
    num_samples: int = 1500,
    seed: int = 42
) -> pd.DataFrame:
    """
    Generate a realistic, synthetic Zepto delivery dataset with domain-specific features,
    non-linear interactions, realistic noise, and data quality challenges for ML modeling.
    """
    np.random.seed(seed)
    logger.info(f"Generating reproducible Zepto delivery dataset ({num_samples} samples)...")

    order_ids = [f"ZEP-ORD-{10000 + i}" for i in range(num_samples)]
    distances = np.round(np.random.exponential(scale=2.5, size=num_samples) + 0.5, 2)
    distances = np.clip(distances, 0.5, 12.0)

    prep_times = np.round(np.random.gamma(shape=3, scale=2, size=num_samples) + 2.0, 1)
    prep_times = np.clip(prep_times, 2.0, 18.0)

    rider_exp = np.round(np.random.uniform(0.1, 7.0, size=num_samples), 1)
    traffic_density = np.round(np.random.uniform(1.0, 9.5, size=num_samples), 1)

    weather_choices = ["Clear", "Rainy", "Foggy", "Stormy"]
    weather_probs = [0.60, 0.20, 0.12, 0.08]
    weather = np.random.choice(weather_choices, size=num_samples, p=weather_probs)

    tod_choices = ["Morning", "Afternoon", "Evening", "Night_Peak"]
    tod_probs = [0.25, 0.25, 0.30, 0.20]
    time_of_day = np.random.choice(tod_choices, size=num_samples, p=tod_probs)

    vehicle_choices = ["E-Bike", "Scooter", "Bicycle"]
    vehicle_probs = [0.55, 0.35, 0.10]
    vehicles = np.random.choice(vehicle_choices, size=num_samples, p=vehicle_probs)

    item_counts = np.random.randint(1, 22, size=num_samples)
    order_values = np.round(item_counts * np.random.uniform(40, 120, size=num_samples) + np.random.uniform(10, 50, size=num_samples), 2)

    # Base delivery speed logic (km / min) + delays
    weather_delay = np.where(weather == "Clear", 0.0,
                    np.where(weather == "Rainy", 3.5,
                    np.where(weather == "Foggy", 2.0, 6.0)))

    tod_delay = np.where(time_of_day == "Night_Peak", 4.0,
                np.where(time_of_day == "Evening", 2.5, 0.5))

    vehicle_speed = np.where(vehicles == "E-Bike", 0.40,
                    np.where(vehicles == "Scooter", 0.35, 0.20)) # km per min

    transit_time = distances / vehicle_speed
    traffic_effect = traffic_density * 0.85
    rider_efficiency = np.maximum(0.2, 1.0 - (rider_exp * 0.05))

    # Formula for actual delivery time (minutes)
    base_time = prep_times + (transit_time * rider_efficiency) + traffic_effect + weather_delay + tod_delay + (item_counts * 0.25)
    noise = np.random.normal(0, 1.8, size=num_samples)

    delivery_time = np.round(np.maximum(6.0, base_time + noise), 1)

    df = pd.DataFrame({
        "order_id": order_ids,
        "order_distance_km": distances,
        "prep_time_minutes": prep_times,
        "rider_experience_years": rider_exp,
        "weather_condition": weather,
        "traffic_density_index": traffic_density,
        "time_of_day": time_of_day,
        "item_count": item_counts,
        "vehicle_type": vehicles,
        "order_value_inr": order_values,
        "actual_delivery_time_minutes": delivery_time
    })

    # Inject realistic data issues (missing values, duplicates) for cleaning/EDA demonstration
    mask_missing = np.random.choice([True, False], size=num_samples, p=[0.03, 0.97])
    df.loc[mask_missing, "weather_condition"] = np.nan

    mask_missing_exp = np.random.choice([True, False], size=num_samples, p=[0.02, 0.98])
    df.loc[mask_missing_exp, "rider_experience_years"] = np.nan

    # Inject duplicate rows
    dups = df.sample(n=25, random_state=seed)
    df = pd.concat([df, dups], ignore_index=True)

    out_file = Path(output_path)
    out_file.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(out_file, index=False)
    logger.info(f"Dataset successfully saved to {output_path} ({len(df)} total rows).")
    return df


def load_zepto_dataset(data_path: str = "analytics/data/raw/zepto_delivery_data.csv") -> pd.DataFrame:
    """Load Zepto delivery dataset, generating fallback if absent."""
    if not os.path.exists(data_path):
        logger.info(f"Dataset file {data_path} not found. Generating fresh dataset...")
        return generate_zepto_delivery_dataset(output_path=data_path)
    
    df = pd.read_csv(data_path)
    logger.info(f"Loaded dataset from {data_path} with shape {df.shape}")
    return df


def get_dataset_summary(df: pd.DataFrame) -> Dict:
    """Compute comprehensive dataset statistics for documentation and EDA."""
    return {
        "num_rows": len(df),
        "num_cols": len(df.columns),
        "columns": list(df.columns),
        "numerical_cols": list(df.select_dtypes(include=[np.number]).columns),
        "categorical_cols": list(df.select_dtypes(include=["object"]).columns),
        "missing_values": df.isna().sum().to_dict(),
        "duplicate_rows": int(df.duplicated().sum()),
        "target_variable": "actual_delivery_time_minutes",
        "target_stats": {
            "mean": float(df["actual_delivery_time_minutes"].mean()),
            "std": float(df["actual_delivery_time_minutes"].std()),
            "min": float(df["actual_delivery_time_minutes"].min()),
            "max": float(df["actual_delivery_time_minutes"].max()),
        }
    }


if __name__ == "__main__":
    df = generate_zepto_delivery_dataset()
    summary = get_dataset_summary(df)
    print("Dataset Summary:", summary)
