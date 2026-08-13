"""
Zepto Data Cleaner & Transformer Module (/data_pipeline).

Performs cleaning, string normalization, text-to-integer star rating conversion,
availability boolean parsing, fixed-rate currency conversion (1 GBP = 105.50 INR),
and missing value imputation on scraped book catalog data.
"""

import logging
import re
from typing import Dict, List, Tuple
import pandas as pd
import numpy as np

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger("BookCleaner")

# Fixed baseline conversion rate per assignment specification
GBP_TO_INR_RATE = 105.50

# Map text ratings to integers
RATING_MAP = {
    "one": 1,
    "two": 2,
    "three": 3,
    "four": 4,
    "five": 5
}


def clean_gbp_price(val) -> float:
    """Strip currency symbol (£) and convert raw price string to float."""
    if pd.isna(val) or val is None:
        return np.nan
    if isinstance(val, (int, float)):
        return float(val)
    
    cleaned = re.sub(r"[^\d.]", "", str(val))
    try:
        return float(cleaned) if cleaned else np.nan
    except ValueError:
        return np.nan


def parse_star_rating(val) -> int:
    """Convert text star rating ('One'...'Five') into integer (1-5)."""
    if pd.isna(val) or val is None:
        return np.nan
    if isinstance(val, (int, float)):
        return int(np.clip(val, 1, 5))
    
    val_str = str(val).strip().lower()
    return RATING_MAP.get(val_str, np.nan)


def parse_availability(val) -> bool:
    """Parse availability text into boolean in_stock flag."""
    if pd.isna(val) or val is None:
        return False
    return "in stock" in str(val).lower()


def clean_raw_books_data(raw_data: List[Dict]) -> Tuple[pd.DataFrame, Dict]:
    """
    Clean raw scraped book records into structured DataFrame.
    Returns cleaned DataFrame and cleaning metrics.
    """
    df = pd.DataFrame(raw_data)
    initial_count = len(df)
    logger.info(f"Starting data cleaning on {initial_count} raw book records...")

    # 1. Clean Title String
    df["title"] = df["title"].astype(str).str.strip()

    # 2. Strip currency and convert to float price_gbp
    df["price_gbp"] = df["raw_price"].apply(clean_gbp_price)

    # 3. Handle missing/invalid price_gbp via median imputation (state choice: preserves volume without skew)
    median_price_gbp = df["price_gbp"].median()
    if pd.isna(median_price_gbp):
        median_price_gbp = 35.00
    missing_prices_imputed = df["price_gbp"].isna().sum()
    df["price_gbp"] = df["price_gbp"].fillna(median_price_gbp)

    # 4. Convert star rating text to integer (1-5)
    df["rating"] = df["star_rating"].apply(parse_star_rating)
    missing_ratings_imputed = df["rating"].isna().sum()
    df["rating"] = df["rating"].fillna(3).astype(int)

    # 5. Parse availability into boolean in_stock
    df["in_stock"] = df["availability"].apply(parse_availability).astype(int)

    # 6. Clean and normalize Category name
    df["category_name"] = df["category"].fillna("General Books").astype(str).str.strip().str.title()

    # 7. Convert price_gbp to price_inr using fixed baseline rate (1 GBP = 105.50 INR)
    df["price_inr"] = (df["price_gbp"] * GBP_TO_INR_RATE).round(2)

    # 8. Deduplicate based on title and category_name
    duplicates_removed = df.duplicated(subset=["title", "category_name"]).sum()
    df_cleaned = df.drop_duplicates(subset=["title", "category_name"], keep="first").copy()

    # Select final cleaned schema columns
    final_cols = ["title", "price_gbp", "price_inr", "rating", "in_stock", "category_name"]
    df_cleaned = df_cleaned[final_cols].reset_index(drop=True)

    final_count = len(df_cleaned)
    logger.info(f"Cleaning completed: Initial={initial_count}, Final={final_count}, Duplicates Removed={duplicates_removed}")

    metrics = {
        "initial_record_count": initial_count,
        "final_record_count": final_count,
        "duplicates_removed": int(duplicates_removed),
        "missing_prices_imputed": int(missing_prices_imputed),
        "missing_ratings_imputed": int(missing_ratings_imputed),
        "conversion_rate_gbp_inr": GBP_TO_INR_RATE
    }

    return df_cleaned, metrics


if __name__ == "__main__":
    sample_raw = [
        {"title": "Test Book 1", "raw_price": "£25.50", "star_rating": "Four", "availability": "In stock", "category": "Travel"},
        {"title": "Test Book 2", "raw_price": "£40.00", "star_rating": "Five", "availability": "Out of stock", "category": "Mystery"}
    ]
    cleaned, m = clean_raw_books_data(sample_raw)
    print(cleaned.head())
    print("Metrics:", m)
