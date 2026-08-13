"""
Zepto ML Data Preprocessing Module.

Constructs scikit-learn Pipelines and ColumnTransformer objects to automate
imputation, scaling, and one-hot encoding without data leakage.
"""

import logging
from typing import List, Tuple
import pandas as pd
import numpy as np
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.pipeline import Pipeline

logger = logging.getLogger(__name__)

# Feature Column Definitions
NUMERICAL_FEATURES = [
    "order_distance_km",
    "prep_time_minutes",
    "rider_experience_years",
    "traffic_density_index",
    "item_count",
    "order_value_inr",
    "weather_severity_score",
    "is_rush_hour",
    "item_density_per_km",
    "prep_to_distance_ratio",
    "workload_index"
]

CATEGORICAL_FEATURES = [
    "weather_condition",
    "time_of_day",
    "vehicle_type",
    "rider_exp_tier"
]

TARGET_COL = "actual_delivery_time_minutes"


def clean_analytics_data(df: pd.DataFrame) -> pd.DataFrame:
    """Perform data cleaning on delivery dataset (deduplication & invalid row removal)."""
    initial_rows = len(df)
    
    # 1. Remove duplicate order rows
    df_clean = df.drop_duplicates(subset=["order_id"], keep="first").copy()
    
    # 2. Clean numeric bounds
    df_clean = df_clean[df_clean[TARGET_COL] > 0]
    
    logger.info(f"Cleaned dataset: Initial={initial_rows}, Final={len(df_clean)}, Removed={initial_rows - len(df_clean)}")
    return df_clean


def build_preprocessor() -> ColumnTransformer:
    """
    Construct ColumnTransformer for numerical scaling & categorical one-hot encoding.
    Ensures strict fit-on-train behavior.
    """
    num_pipeline = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler())
    ])

    cat_pipeline = Pipeline([
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("onehot", OneHotEncoder(handle_unknown="ignore", sparse_output=False))
    ])

    preprocessor = ColumnTransformer(
        transformers=[
            ("num", num_pipeline, NUMERICAL_FEATURES),
            ("cat", cat_pipeline, CATEGORICAL_FEATURES)
        ],
        remainder="drop"
    )

    return preprocessor


def prepare_features_and_target(df: pd.DataFrame) -> Tuple[pd.DataFrame, pd.Series]:
    """Separate input features (X) and target variable (y)."""
    X = df.drop(columns=[TARGET_COL, "order_id"], errors="ignore")
    y = df[TARGET_COL]
    return X, y
