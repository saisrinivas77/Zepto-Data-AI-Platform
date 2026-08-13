"""
Zepto End-to-End Data Pipeline Orchestrator (/data_pipeline).

Orchestrates live book catalog web scraping, data cleaning & transformation,
fixed currency conversion (1 GBP = 105.50 INR), data quality assertions,
normalized SQLite relational database population (categories PK -> books FK),
and SQL/Pandas query equivalence execution.
"""

import logging
import sys
from pathlib import Path
import pandas as pd

# Add module path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent))

from data_pipeline.src.scraper import scrape_books_catalog
from data_pipeline.src.cleaner import clean_raw_books_data
from data_pipeline.src.database import ZeptoBookDatabaseManager
from data_pipeline.src.validator import DataQualityValidator
from data_pipeline.src.query_runner import verify_sql_and_pandas_equivalence

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger("DataPipeline")


def run_data_pipeline(
    raw_path: str = "data_pipeline/data/raw/raw_scraped_books.json",
    db_path: str = "data_pipeline/data/processed/books.db",
    processed_csv_path: str = "data_pipeline/data/processed/cleaned_books.csv"
) -> bool:
    """Execute end-to-end Data Engineering pipeline."""
    logger.info("=== Starting Zepto Data Engineering Pipeline (/data_pipeline) ===")

    # Step 1: Scrape / Ingest Raw Catalog Data
    logger.info("Step 1: Ingesting / Scraping books catalog data...")
    raw_records = scrape_books_catalog(output_raw_path=raw_path, limit=75)
    if not raw_records:
        logger.error("Scraping returned zero records. Aborting pipeline.")
        return False

    # Step 2: Clean & Transform Scraped Data
    logger.info("Step 2: Cleaning & Transforming Raw Book Records...")
    cleaned_df, cleaning_metrics = clean_raw_books_data(raw_records)

    # Save cleaned dataframe to processed CSV
    out_csv = Path(processed_csv_path)
    out_csv.parent.mkdir(parents=True, exist_ok=True)
    cleaned_df.to_csv(out_csv, index=False)
    logger.info(f"Persisted cleaned CSV deliverable to {processed_csv_path}")

    # Step 3: Run Data Quality Assertions
    logger.info("Step 3: Executing Data Quality Assertions...")
    val_results = DataQualityValidator.validate_cleaned_dataframe(cleaned_df)
    if not val_results["passed"]:
        logger.error(f"Data quality assertions failed: {val_results['errors']}")
        return False

    # Step 4: Populate Normalized SQLite Relational Database
    logger.info("Step 4: Populating Normalized SQLite Database (categories PK -> books FK)...")
    db_mgr = ZeptoBookDatabaseManager(db_path=db_path)
    cats_inserted, books_inserted = db_mgr.insert_cleaned_data(cleaned_df)

    # Step 5: Execute Required SQL Queries & Pandas Equivalence Checks
    logger.info("Step 5: Executing Required SQL Queries & pd.merge() Equivalence Checks...")
    verify_sql_and_pandas_equivalence(db_path=db_path)

    logger.info("=== Zepto Data Engineering Pipeline Completed Successfully ===")
    return True


if __name__ == "__main__":
    run_data_pipeline()
