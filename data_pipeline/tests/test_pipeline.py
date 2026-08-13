"""
Unit and Integration Tests for Zepto Data Engineering Pipeline.
"""

import os
import tempfile
import pytest
import pandas as pd
from pathlib import Path

from data_pipeline.src.scraper import ZeptoScraper
from data_pipeline.src.cleaner import clean_raw_catalog_data, clean_currency_string, normalize_string
from data_pipeline.src.database import ZeptoDatabaseManager
from data_pipeline.src.validator import DataQualityValidator


def test_currency_string_cleaner():
    assert clean_currency_string("₹ 150.00") == 150.00
    assert clean_currency_string("₹2,499.50") == 2499.50
    assert clean_currency_string(45) == 45.0
    assert pd.isna(clean_currency_string(None))


def test_string_normalizer():
    assert normalize_string("  fresh   banana ") == "Fresh Banana"
    assert normalize_string(None, default="Fallback") == "Fallback"


def test_scraper_fallback_generation():
    scraper = ZeptoScraper()
    raw_records = scraper.generate_sample_raw_data(count=50)
    assert len(raw_records) == 50
    assert "raw_product_id" in raw_records[0]
    assert "scraped_title" in raw_records[0]


def test_cleaner_transformation():
    sample_raw = [
        {
            "raw_product_id": "P1",
            "scraped_title": "  Amul Milk  ",
            "scraped_category": "Dairy",
            "raw_mrp": "₹ 30.00",
            "raw_price": "₹ 28.00",
            "pack_weight": "500 ml",
            "stock_availability": "IN STOCK",
            "customer_rating": 4.5
        },
        {
            "raw_product_id": "P1",  # Duplicate row
            "scraped_title": "Amul Milk",
            "scraped_category": "Dairy",
            "raw_mrp": "₹ 30.00",
            "raw_price": "₹ 28.00",
            "pack_weight": "500 ml",
            "stock_availability": "IN STOCK",
            "customer_rating": 4.5
        }
    ]
    cleaned_df, metrics = clean_raw_catalog_data(sample_raw)
    assert metrics["duplicates_removed"] == 1
    assert "price_anomalies_flagged" in metrics
    assert len(cleaned_df) == 1
    assert cleaned_df.iloc[0]["product_name"] == "Amul Milk"
    assert cleaned_df.iloc[0]["discount_percent"] == round(((30 - 28) / 30) * 100, 2)


def test_data_quality_validator():
    sample_raw = [{
        "raw_product_id": "P10",
        "scraped_title": "Apple",
        "scraped_category": "Fruits",
        "raw_mrp": "₹ 100",
        "raw_price": "₹ 90",
        "pack_weight": "1 kg",
        "stock_availability": "IN STOCK",
        "customer_rating": 4.2
    }]
    cleaned_df, _ = clean_raw_catalog_data(sample_raw)
    val_res = DataQualityValidator.validate_cleaned_dataframe(cleaned_df)
    assert val_res["passed"] is True


def test_database_manager():
    with tempfile.TemporaryDirectory() as tmpdir:
        db_path = os.path.join(tmpdir, "test_zepto.db")
        db_mgr = ZeptoDatabaseManager(db_path=db_path)

        raw_sample = [{
            "raw_product_id": "P101",
            "scraped_title": "Test Bread",
            "scraped_category": "Bakery",
            "raw_mrp": "₹ 50.00",
            "raw_price": "₹ 45.00",
            "pack_weight": "400 g",
            "stock_availability": "IN STOCK",
            "customer_rating": 4.1
        }]
        inserted_raw = db_mgr.insert_raw_records(raw_sample)
        assert inserted_raw == 1

        cleaned_df, _ = clean_raw_catalog_data(raw_sample)
        res = db_mgr.insert_cleaned_data(cleaned_df)
        assert res["fact_records_inserted"] == 1

        verif = db_mgr.run_verification_queries()
        assert verif["raw_products_count"] == 1
        assert verif["fact_products_count"] == 1
        db_mgr.close()
