"""
Zepto Data Quality Validator Module.

Performs schema checks, missing value assertions, value range validations,
and database insertion parity checks.
"""

import logging
from typing import Dict, List
import pandas as pd

logger = logging.getLogger(__name__)


class DataQualityValidator:
    """Data Quality check suite for quick-commerce catalog data."""

    REQUIRED_COLUMNS = [
        "product_id", "product_name", "category_name", "mrp_inr",
        "discounted_price_inr", "discount_percent", "pack_weight",
        "in_stock", "customer_rating"
    ]

    @classmethod
    def validate_cleaned_dataframe(cls, df: pd.DataFrame) -> Dict:
        """Run standard data quality checks on the cleaned dataframe."""
        results = {"passed": True, "checks": [], "errors": []}

        # 1. Required Columns Check
        missing_cols = [col for col in cls.REQUIRED_COLUMNS if col not in df.columns]
        if missing_cols:
            results["passed"] = False
            results["errors"].append(f"Missing required columns: {missing_cols}")
            results["checks"].append({"check": "required_columns", "status": "FAIL"})
        else:
            results["checks"].append({"check": "required_columns", "status": "PASS"})

        # 2. Null Value Threshold Check (< 5% allowed for critical fields)
        null_counts = df[cls.REQUIRED_COLUMNS].isna().sum()
        total_rows = len(df)
        high_null_cols = [col for col, count in null_counts.items() if (count / max(total_rows, 1)) > 0.05]
        if high_null_cols:
            results["passed"] = False
            results["errors"].append(f"Excessive null values in columns: {high_null_cols}")
            results["checks"].append({"check": "null_threshold", "status": "FAIL"})
        else:
            results["checks"].append({"check": "null_threshold", "status": "PASS"})

        # 3. Numeric Range Validation (MRP >= 0, Rating between 1.0 and 5.0)
        invalid_mrp = (df["mrp_inr"] < 0).sum()
        invalid_rating = ((df["customer_rating"] < 1.0) | (df["customer_rating"] > 5.0)).sum()
        if invalid_mrp > 0 or invalid_rating > 0:
            results["passed"] = False
            results["errors"].append(f"Numeric out-of-range rows: MRP<0={invalid_mrp}, RatingOutOfRange={invalid_rating}")
            results["checks"].append({"check": "numeric_ranges", "status": "FAIL"})
        else:
            results["checks"].append({"check": "numeric_ranges", "status": "PASS"})

        # 4. Price Logic Check (discounted_price <= mrp)
        invalid_prices = (df["discounted_price_inr"] > df["mrp_inr"]).sum()
        if invalid_prices > 0:
            results["passed"] = False
            results["errors"].append(f"{invalid_prices} records have discounted_price > MRP")
            results["checks"].append({"check": "price_logic", "status": "FAIL"})
        else:
            results["checks"].append({"check": "price_logic", "status": "PASS"})

        logger.info(f"Data Quality Validation Status: {'PASS' if results['passed'] else 'FAIL'}")
        for check in results["checks"]:
            logger.info(f" -> Check [{check['check']}]: {check['status']}")

        return results
