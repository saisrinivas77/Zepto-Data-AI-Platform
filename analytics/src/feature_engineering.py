"""
Zepto Feature Engineering Module.

Transforms raw delivery features into high-signal operational indicators:
1. Weather severity score mapping
2. Rush hour indicator flags
3. Item density per distance ratio
4. Prep-to-distance intensity ratio
5. Rider experience tier binning
"""

import logging
import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)


def add_engineered_features(df: pd.DataFrame) -> pd.DataFrame:
    """Engineer operational quick-commerce domain features."""
    df_feat = df.copy()

    # 1. Weather Severity Score
    weather_map = {"Clear": 0.0, "Foggy": 1.0, "Rainy": 2.0, "Stormy": 3.0}
    df_feat["weather_severity_score"] = df_feat["weather_condition"].map(weather_map).fillna(0.5)

    # 2. Peak Rush Hour Flag
    df_feat["is_rush_hour"] = df_feat["time_of_day"].isin(["Evening", "Night_Peak"]).astype(int)

    # 3. Item Density per Distance
    df_feat["item_density_per_km"] = np.round(
        df_feat["item_count"] / np.maximum(0.5, df_feat["order_distance_km"]), 2
    )

    # 4. Prep Time to Distance Ratio
    df_feat["prep_to_distance_ratio"] = np.round(
        df_feat["prep_time_minutes"] / np.maximum(0.5, df_feat["order_distance_km"]), 2
    )

    # 5. Rider Experience Bins
    df_feat["rider_exp_tier"] = pd.cut(
        df_feat["rider_experience_years"].fillna(df_feat["rider_experience_years"].median()),
        bins=[-0.1, 1.0, 3.0, 10.0],
        labels=["Novice", "Intermediate", "Expert"]
    ).astype(str)

    # 6. Estimated Transit Workload
    df_feat["workload_index"] = np.round(
        df_feat["order_distance_km"] * df_feat["traffic_density_index"], 2
    )

    logger.info(f"Engineered 6 new domain features. Total columns: {len(df_feat.columns)}")
    return df_feat
