"""
Zepto End-to-End Data Pipeline Execution Script.

Orchestrates raw data scraping, staging insertion, data cleaning, quality validation,
relational schema population, and verification logging.
"""

import json
import logging
import sys
from pathlib import Path
import pandas as pd

# Add module path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent))

from data_pipeline.src.scraper import scrape_zepto_catalog
from data_pipeline.src.cleaner import clean_raw_catalog_data
from data_pipeline.src.database import ZeptoDatabaseManager
from data_pipeline.src.validator import DataQualityValidator

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger("DataPipeline")


def run_data_pipeline(
    target_url: str = None,
    raw_path: str = "data_pipeline/data/raw/raw_scraped_products.json",
    db_path: str = "data_pipeline/data/processed/zepto_catalog.db",
    processed_csv_path: str = "data_pipeline/data/processed/cleaned_products.csv"
) -> bool:
    """Run full data engineering pipeline from raw ingestion to DB verification."""
    logger.info("=== Starting Zepto Data Engineering Pipeline ===")

    # Step 1: Raw Data Ingestion / Scraping
    logger.info("Step 1: Ingesting / Scraping catalog data...")
    raw_records = scrape_zepto_catalog(target_url=target_url, output_raw_path=raw_path, limit=250)
    if not raw_records:
        logger.error("Data acquisition returned zero records. Aborting pipeline.")
        return False

    # Step 2: Initialize Database & Stage Raw Data
    logger.info("Step 2: Initializing Database & Staging Raw Records...")
    db_mgr = ZeptoDatabaseManager(db_path=db_path)
    db_mgr.insert_raw_records(raw_records)

    # Step 3: Clean & Transform Data
    logger.info("Step 3: Executing Data Cleaning & Transformations...")
    cleaned_df, cleaning_metrics = clean_raw_catalog_data(raw_records)

    # Save cleaned dataframe to processed CSV
    out_csv = Path(processed_csv_path)
    out_csv.parent.mkdir(parents=True, exist_ok=True)
    cleaned_df.to_csv(out_csv, index=False)
    logger.info(f"Persisted processed CSV to {processed_csv_path}")

    # Step 4: Data Quality Checks
    logger.info("Step 4: Running Data Quality Assertions...")
    val_results = DataQualityValidator.validate_cleaned_dataframe(cleaned_df)
    if not val_results["passed"]:
        logger.warning(f"Data quality issues detected: {val_results['errors']}")

    # Step 5: Populate Normalized Relational Tables
    logger.info("Step 5: Populating Relational Database Tables...")
    db_metrics = db_mgr.insert_cleaned_data(cleaned_df)

    # Step 6: Verification Queries & Summary Logging
    logger.info("Step 6: Executing Verification Queries...")
    summary = db_mgr.run_verification_queries()
    db_mgr.close()

    logger.info("=== Pipeline Execution Summary ===")
    logger.info(f"Raw Staged Records: {summary['raw_products_count']}")
    logger.info(f"Cleaned Fact Records: {summary['fact_products_count']}")
    logger.info(f"Dimension Categories: {summary['dim_categories_count']}")
    logger.info(f"Average Discount %: {summary['average_discount_percent']}%")
    logger.info("=== Zepto Data Engineering Pipeline Successfully Completed ===")

    return True


if __name__ == "__main__":
    success = run_data_pipeline()
    if not success:
        sys.exit(1)
