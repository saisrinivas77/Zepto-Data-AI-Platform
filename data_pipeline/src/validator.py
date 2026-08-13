"""
Zepto Data Quality Validator Module (/data_pipeline).

Performs schema assertions, null percentage thresholds, numeric range validation,
and fixed-rate currency conversion checks on cleaned books catalog data.
"""

import logging
from typing import Dict, List
import pandas as pd

logger = logging.getLogger("DataValidator")


class DataQualityValidator:
    """Data Quality check suite for books catalog data."""

    REQUIRED_COLUMNS = [
        "title", "price_gbp", "price_inr", "rating", "in_stock", "category_name"
    ]

    @classmethod
    def validate_cleaned_dataframe(cls, df: pd.DataFrame) -> Dict:
        """Run data quality assertions on cleaned books DataFrame."""
        results = {"passed": True, "checks": [], "errors": []}

        # 1. Required Columns Presence Check
        missing_cols = [col for col in cls.REQUIRED_COLUMNS if col not in df.columns]
        if missing_cols:
            results["passed"] = False
            results["errors"].append(f"Missing required columns: {missing_cols}")
            results["checks"].append({"check": "required_columns", "status": "FAIL"})
        else:
            results["checks"].append({"check": "required_columns", "status": "PASS"})

        # 2. Null Value Threshold Check (< 5% null allowed)
        null_counts = df[cls.REQUIRED_COLUMNS].isna().sum()
        total_rows = len(df)
        high_null_cols = [col for col, count in null_counts.items() if (count / max(total_rows, 1)) > 0.05]
        if high_null_cols:
            results["passed"] = False
            results["errors"].append(f"Excessive null values in columns: {high_null_cols}")
            results["checks"].append({"check": "null_threshold", "status": "FAIL"})
        else:
            results["checks"].append({"check": "null_threshold", "status": "PASS"})

        # 3. Numeric Range Validation (price_gbp > 0, rating in 1-5, in_stock in 0,1)
        invalid_price = (df["price_gbp"] <= 0).sum()
        invalid_rating = ((df["rating"] < 1) | (df["rating"] > 5)).sum()
        invalid_stock = (~df["in_stock"].isin([0, 1])).sum()

        if invalid_price > 0 or invalid_rating > 0 or invalid_stock > 0:
            results["passed"] = False
            results["errors"].append(
                f"Numeric range errors: price<=0={invalid_price}, ratingOutOfRange={invalid_rating}, stockInvalid={invalid_stock}"
            )
            results["checks"].append({"check": "numeric_ranges", "status": "FAIL"})
        else:
            results["checks"].append({"check": "numeric_ranges", "status": "PASS"})

        # 4. Conversion Logic Assertion (price_inr == price_gbp * 105.50 rounded)
        expected_inr = (df["price_gbp"] * 105.50).round(2)
        conversion_mismatches = (df["price_inr"] != expected_inr).sum()
        if conversion_mismatches > 0:
            results["passed"] = False
            results["errors"].append(f"Currency conversion mismatches (1 GBP = 105.50 INR): {conversion_mismatches}")
            results["checks"].append({"check": "currency_conversion", "status": "FAIL"})
        else:
            results["checks"].append({"check": "currency_conversion", "status": "PASS"})

        logger.info(f"Data quality validation finished: Passed={results['passed']}, Errors={len(results['errors'])}")
        return results
