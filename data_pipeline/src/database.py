"""
Zepto Relational Database Module using SQLAlchemy & SQLite.

Defines database schemas for normalized raw and analytics tables, handles insertions,
runs verification queries, and validates database operations.
"""

import logging
from typing import Dict, List, Optional
from pathlib import Path
from sqlalchemy import (
    Column, Integer, String, Float, Boolean, DateTime, ForeignKey, create_engine, select, func
)
from sqlalchemy.orm import declarative_base, sessionmaker, relationship
import pandas as pd
from datetime import datetime

logger = logging.getLogger(__name__)
Base = declarative_base()


class RawProductRecord(Base):
    """Raw staging table storing raw scraped product payloads."""
    __tablename__ = "raw_products"

    id = Column(Integer, primary_key=True, autoincrement=True)
    raw_product_id = Column(String(50), nullable=True)
    scraped_title = Column(String(255), nullable=True)
    scraped_category = Column(String(100), nullable=True)
    raw_mrp = Column(String(50), nullable=True)
    raw_price = Column(String(50), nullable=True)
    pack_weight = Column(String(50), nullable=True)
    stock_availability = Column(String(50), nullable=True)
    customer_rating = Column(Float, nullable=True)
    scraped_timestamp = Column(String(50), nullable=True)
    inserted_at = Column(DateTime, default=datetime.utcnow)


class DimCategory(Base):
    """Dimension table for product categories."""
    __tablename__ = "dim_categories"

    category_id = Column(Integer, primary_key=True, autoincrement=True)
    category_name = Column(String(100), unique=True, nullable=False)
    created_at = Column(DateTime, default=datetime.utcnow)

    products = relationship("FactProductCleaned", back_populates="category_rel")


class FactProductCleaned(Base):
    """Fact table containing cleaned, transformed product records."""
    __tablename__ = "fact_products_cleaned"

    id = Column(Integer, primary_key=True, autoincrement=True)
    product_id = Column(String(50), nullable=False)
    product_name = Column(String(255), nullable=False)
    category_id = Column(Integer, ForeignKey("dim_categories.category_id"), nullable=False)
    mrp_inr = Column(Float, nullable=False)
    discounted_price_inr = Column(Float, nullable=False)
    discount_percent = Column(Float, nullable=False)
    pack_weight = Column(String(50), nullable=False)
    in_stock = Column(Boolean, nullable=False)
    customer_rating = Column(Float, nullable=False)
    updated_at = Column(DateTime, default=datetime.utcnow)

    category_rel = relationship("DimCategory", back_populates="products")


class ZeptoDatabaseManager:
    """Manages SQLite database creation, table setup, data loading, and analytics queries."""

    def __init__(self, db_path: str = "data_pipeline/data/processed/zepto_catalog.db"):
        self.db_path = db_path
        Path(self.db_path).parent.mkdir(parents=True, exist_ok=True)
        self.engine = create_engine(f"sqlite:///{self.db_path}", echo=False)
        self.SessionLocal = sessionmaker(bind=self.engine)
        self.init_db()

    def init_db(self):
        """Create database tables if they do not exist."""
        Base.metadata.create_all(bind=self.engine)
        logger.info(f"Database schema initialized at {self.db_path}")

    def insert_raw_records(self, raw_records: List[Dict]) -> int:
        """Insert raw scraped payloads into raw_products table."""
        session = self.SessionLocal()
        try:
            db_objs = []
            for item in raw_records:
                db_objs.append(RawProductRecord(
                    raw_product_id=item.get("raw_product_id"),
                    scraped_title=item.get("scraped_title"),
                    scraped_category=item.get("scraped_category"),
                    raw_mrp=str(item.get("raw_mrp")) if item.get("raw_mrp") else None,
                    raw_price=str(item.get("raw_price")) if item.get("raw_price") else None,
                    pack_weight=item.get("pack_weight"),
                    stock_availability=item.get("stock_availability"),
                    customer_rating=item.get("customer_rating"),
                    scraped_timestamp=item.get("scraped_timestamp")
                ))
            session.add_all(db_objs)
            session.commit()
            count = len(db_objs)
            logger.info(f"Inserted {count} records into raw_products staging table.")
            return count
        except Exception as e:
            session.rollback()
            logger.error(f"Failed to insert raw records: {e}")
            raise
        finally:
            session.close()

    def insert_cleaned_data(self, cleaned_df: pd.DataFrame) -> Dict[str, int]:
        """Insert cleaned categories and fact product records."""
        session = self.SessionLocal()
        try:
            # 1. Populate DimCategory
            unique_categories = sorted(cleaned_df["category_name"].unique())
            cat_map = {}
            for cat in unique_categories:
                cat_obj = session.query(DimCategory).filter_by(category_name=cat).first()
                if not cat_obj:
                    cat_obj = DimCategory(category_name=cat)
                    session.add(cat_obj)
                    session.flush()
                cat_map[cat] = cat_obj.category_id
            
            session.commit()

            # 2. Populate FactProductCleaned
            fact_objs = []
            for _, row in cleaned_df.iterrows():
                fact_objs.append(FactProductCleaned(
                    product_id=row["product_id"],
                    product_name=row["product_name"],
                    category_id=cat_map[row["category_name"]],
                    mrp_inr=float(row["mrp_inr"]),
                    discounted_price_inr=float(row["discounted_price_inr"]),
                    discount_percent=float(row["discount_percent"]),
                    pack_weight=str(row["pack_weight"]),
                    in_stock=bool(row["in_stock"]),
                    customer_rating=float(row["customer_rating"])
                ))

            session.add_all(fact_objs)
            session.commit()

            logger.info(f"Inserted {len(unique_categories)} categories into dim_categories.")
            logger.info(f"Inserted {len(fact_objs)} records into fact_products_cleaned.")

            return {
                "categories_inserted": len(unique_categories),
                "fact_records_inserted": len(fact_objs)
            }
        except Exception as e:
            session.rollback()
            logger.error(f"Error populating clean tables: {e}")
            raise
        finally:
            session.close()

    def close(self):
        """Dispose database engine connection pool."""
        self.engine.dispose()

    def run_verification_queries(self) -> Dict:
        """Run SQL verification and aggregation queries to validate data integrity."""
        session = self.SessionLocal()
        try:
            raw_count = session.query(func.count(RawProductRecord.id)).scalar()
            cat_count = session.query(func.count(DimCategory.category_id)).scalar()
            fact_count = session.query(func.count(FactProductCleaned.id)).scalar()
            avg_discount = session.query(func.avg(FactProductCleaned.discount_percent)).scalar() or 0.0

            logger.info("Executed verification queries successfully.")
            return {
                "raw_products_count": raw_count,
                "dim_categories_count": cat_count,
                "fact_products_count": fact_count,
                "average_discount_percent": round(avg_discount, 2)
            }
        finally:
            session.close()

