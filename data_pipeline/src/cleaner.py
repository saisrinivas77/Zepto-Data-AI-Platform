"""
Zepto Data Cleaner & Transformer Module.

Performs data cleaning, string normalization, numeric casting, duplicate removal,
missing value imputation, and analytics transformation for raw product data.
"""

import logging
import re
from typing import Dict, List, Tuple
import pandas as pd
import numpy as np

logger = logging.getLogger(__name__)


def clean_currency_string(val) -> float:
    """Extract floating numeric price from raw currency strings like '₹ 150.00'."""
    if pd.isna(val) or val is None:
        return np.nan
    if isinstance(val, (int, float)):
        return float(val)
    
    # Clean string
    cleaned = re.sub(r"[^\d.]", "", str(val))
    try:
        return float(cleaned) if cleaned else np.nan
    except ValueError:
        return np.nan


def normalize_string(val: str, default: str = "Unknown") -> str:
    """Strip whitespace and title-case raw text strings."""
    if pd.isna(val) or val is None or not str(val).strip():
        return default
    return " ".join(str(val).strip().split()).title()


def clean_raw_catalog_data(raw_data: List[Dict]) -> Tuple[pd.DataFrame, Dict]:
    """
    Main data cleaning routine transforming raw dicts into a structured Pandas DataFrame.
    Returns cleaned DataFrame and cleaning metrics dictionary.
    """
    df = pd.DataFrame(raw_data)
    initial_count = len(df)
    logger.info(f"Starting data cleaning on {initial_count} raw records.")

    # 1. Clean String Columns
    df["scraped_title"] = df["scraped_title"].apply(lambda x: normalize_string(x, default="Unnamed Product"))
    df["scraped_category"] = df["scraped_category"].apply(lambda x: normalize_string(x, default="General Essentials"))
    df["pack_weight"] = df["pack_weight"].apply(lambda x: str(x).strip().lower() if pd.notna(x) else "1 unit")

    # 2. Clean Currency & Numeric Columns
    df["mrp_inr"] = df["raw_mrp"].apply(clean_currency_string)
    df["discounted_price_inr"] = df["raw_price"].apply(clean_currency_string)

    # Impute missing MRP with discounted price if missing
    df["mrp_inr"] = df["mrp_inr"].fillna(df["discounted_price_inr"])
    # If both missing, impute median by category
    category_mrp_medians = df.groupby("scraped_category")["mrp_inr"].transform("median")
    df["mrp_inr"] = df["mrp_inr"].fillna(category_mrp_medians).fillna(50.0)
    df["discounted_price_inr"] = df["discounted_price_inr"].fillna(df["mrp_inr"])

    # Ensure price <= MRP sanity
    df["discounted_price_inr"] = df[["mrp_inr", "discounted_price_inr"]].min(axis=1)

    # 3. Derive Discount Percentage Feature
    df["discount_percent"] = np.where(
        df["mrp_inr"] > 0,
        np.round(((df["mrp_inr"] - df["discounted_price_inr"]) / df["mrp_inr"]) * 100, 2),
        0.0
    )

    # 4. Clean Boolean / Stock Column
    df["in_stock"] = df["stock_availability"].apply(
        lambda x: True if pd.notna(x) and "in stock" in str(x).lower() else False
    )

    # 5. Clean Customer Rating
    df["customer_rating"] = pd.to_numeric(df["customer_rating"], errors="coerce")
    cat_rating_medians = df.groupby("scraped_category")["customer_rating"].transform("median")
    df["customer_rating"] = df["customer_rating"].fillna(cat_rating_medians).fillna(4.0)
    df["customer_rating"] = df["customer_rating"].clip(1.0, 5.0)

    # 6. Remove Duplicates based on product_id and normalized title
    dedup_cols = ["raw_product_id", "scraped_title"]
    duplicates_removed = df.duplicated(subset=dedup_cols).sum()
    df_cleaned = df.drop_duplicates(subset=dedup_cols, keep="first").copy()

    # Rename final target clean columns
    df_cleaned.rename(columns={
        "raw_product_id": "product_id",
        "scraped_title": "product_name",
        "scraped_category": "category_name"
    }, inplace=True)

    # Calculate price anomaly metrics
    price_anomalies = int((df_cleaned["discounted_price_inr"] > df_cleaned["mrp_inr"]).sum())
    if price_anomalies > 0:
        logger.warning(f"Detected {price_anomalies} price anomaly records where discounted price exceeds MRP.")

    final_count = len(df_cleaned)
    logger.info(f"Cleaning completed: Initial={initial_count}, Final={final_count}, Duplicates Removed={duplicates_removed}")

    metrics = {
        "initial_record_count": initial_count,
        "final_record_count": final_count,
        "duplicates_removed": int(duplicates_removed),
        "price_anomalies_flagged": price_anomalies,
        "missing_categories_imputed": int(df["scraped_category"].eq("General Essentials").sum()),
        "missing_ratings_imputed": int(df["customer_rating"].isna().sum())
    }

    return df_cleaned, metrics
