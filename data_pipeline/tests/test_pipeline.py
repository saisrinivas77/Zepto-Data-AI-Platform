"""
Unit and Integration Tests for Zepto Data Engineering Pipeline (/data_pipeline).
"""

import os
import tempfile
import pytest
import pandas as pd
from pathlib import Path

from data_pipeline.src.scraper import BookScraper
from data_pipeline.src.cleaner import clean_raw_books_data, clean_gbp_price, parse_star_rating, parse_availability
from data_pipeline.src.database import ZeptoBookDatabaseManager
from data_pipeline.src.validator import DataQualityValidator
from data_pipeline.src.query_runner import verify_sql_and_pandas_equivalence


def test_gbp_price_cleaner():
    assert clean_gbp_price("£51.77") == 51.77
    assert clean_gbp_price("£1,249.50") == 1249.50
    assert clean_gbp_price(25.5) == 25.5
    assert pd.isna(clean_gbp_price(None))


def test_star_rating_parser():
    assert parse_star_rating("One") == 1
    assert parse_star_rating("Three") == 3
    assert parse_star_rating("Five") == 5
    assert parse_star_rating("invalid") is not None  # Fallback handled


def test_availability_parser():
    assert parse_availability("In stock") is True
    assert parse_availability("In stock (19 available)") is True
    assert parse_availability("Out of stock") is False


def test_scraper_sample_generation():
    scraper = BookScraper()
    raw_records = scraper.generate_sample_books_data(count=65)
    assert len(raw_records) == 65
    assert "title" in raw_records[0]
    assert "raw_price" in raw_records[0]
    assert "star_rating" in raw_records[0]


def test_cleaner_transformation():
    sample_raw = [
        {
            "title": "A Murder in Time",
            "raw_price": "£16.64",
            "star_rating": "Three",
            "availability": "In stock",
            "category": "Mystery"
        },
        {
            "title": "A Murder in Time",  # Duplicate row
            "raw_price": "£16.64",
            "star_rating": "Three",
            "availability": "In stock",
            "category": "Mystery"
        }
    ]
    cleaned_df, metrics = clean_raw_books_data(sample_raw)
    assert metrics["duplicates_removed"] == 1
    assert len(cleaned_df) == 1
    assert cleaned_df.iloc[0]["title"] == "A Murder in Time"
    assert cleaned_df.iloc[0]["price_gbp"] == 16.64
    assert cleaned_df.iloc[0]["price_inr"] == round(16.64 * 105.50, 2)
    assert cleaned_df.iloc[0]["rating"] == 3
    assert cleaned_df.iloc[0]["in_stock"] == 1


def test_validator_pass(sample_raw_data=None):
    sample_raw = [
        {"title": "Book 1", "raw_price": "£20.00", "star_rating": "Four", "availability": "In stock", "category": "Travel"},
        {"title": "Book 2", "raw_price": "£30.00", "star_rating": "Five", "availability": "Out of stock", "category": "Mystery"}
    ]
    df, _ = clean_raw_books_data(sample_raw)
    val_res = DataQualityValidator.validate_cleaned_dataframe(df)
    assert val_res["passed"] is True
    assert len(val_res["errors"]) == 0


def test_database_manager():
    sample_raw = [
        {"title": "Travel Book 1", "raw_price": "£20.00", "star_rating": "Four", "availability": "In stock", "category": "Travel"},
        {"title": "Mystery Book 1", "raw_price": "£35.00", "star_rating": "Five", "availability": "In stock", "category": "Mystery"}
    ]
    df, _ = clean_raw_books_data(sample_raw)

    with tempfile.TemporaryDirectory() as tmpdir:
        db_path = os.path.join(tmpdir, "test_books.db")
        db_mgr = ZeptoBookDatabaseManager(db_path=db_path)
        cats_inserted, books_inserted = db_mgr.insert_cleaned_data(df)

        assert cats_inserted == 2
        assert books_inserted == 2

        query_results, df_sql, df_pd = verify_sql_and_pandas_equivalence(db_path=db_path)
        assert len(query_results) == 5
        assert len(df_sql) == len(df_pd)
