"""
Zepto Relational Database Manager Module (/data_pipeline).

Manages normalized SQLite schema creation, data insertion, and SQL query execution
adhering to PK/FK relational design rules:
- categories(category_id PK, category_name UNIQUE)
- books(book_id PK, title, price_gbp, price_inr, rating, in_stock, category_id FK)
"""

import logging
import sqlite3
from pathlib import Path
from typing import Dict, List, Tuple
import pandas as pd

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger("DatabaseManager")


class ZeptoBookDatabaseManager:
    """SQLite Relational Database Manager for Books Catalog."""

    def __init__(self, db_path: str = "data_pipeline/data/processed/books.db"):
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)

    def get_connection(self) -> sqlite3.Connection:
        """Establish and return SQLite database connection with foreign keys enabled."""
        conn = sqlite3.connect(self.db_path)
        conn.execute("PRAGMA foreign_keys = ON;")
        return conn

    def create_schema(self):
        """Create normalized 2-table PK/FK SQLite relational database schema."""
        conn = self.get_connection()
        try:
            cursor = conn.cursor()
            
            # Create Dimension Table: categories
            cursor.execute("""
                CREATE TABLE IF NOT EXISTS categories (
                    category_id INTEGER PRIMARY KEY AUTOINCREMENT,
                    category_name TEXT UNIQUE NOT NULL
                );
            """)

            # Create Fact Table: books with FK to categories
            cursor.execute("""
                CREATE TABLE IF NOT EXISTS books (
                    book_id INTEGER PRIMARY KEY AUTOINCREMENT,
                    title TEXT NOT NULL,
                    price_gbp REAL NOT NULL,
                    price_inr REAL NOT NULL,
                    rating INTEGER NOT NULL,
                    in_stock INTEGER NOT NULL,
                    category_id INTEGER NOT NULL,
                    FOREIGN KEY (category_id) REFERENCES categories(category_id)
                );
            """)
            conn.commit()
            logger.info("Created normalized SQLite schema (categories PK -> books FK).")
        finally:
            conn.close()

    def insert_cleaned_data(self, df_cleaned: pd.DataFrame) -> Tuple[int, int]:
        """Populate categories dimension and books fact tables from cleaned DataFrame."""
        self.create_schema()
        
        conn = self.get_connection()
        try:
            cursor = conn.cursor()

            # 1. Insert unique categories into dimension table
            unique_categories = df_cleaned["category_name"].unique()
            for cat in unique_categories:
                cursor.execute("""
                    INSERT OR IGNORE INTO categories (category_name) VALUES (?);
                """, (cat,))
            conn.commit()

            # Map category_name to category_id
            cursor.execute("SELECT category_id, category_name FROM categories;")
            cat_map = {name: cid for cid, name in cursor.fetchall()}

            # 2. Insert books into fact table
            books_inserted = 0
            for _, row in df_cleaned.iterrows():
                cat_id = cat_map.get(row["category_name"])
                if cat_id is not None:
                    cursor.execute("""
                        INSERT INTO books (title, price_gbp, price_inr, rating, in_stock, category_id)
                        VALUES (?, ?, ?, ?, ?, ?);
                    """, (
                        row["title"],
                        float(row["price_gbp"]),
                        float(row["price_inr"]),
                        int(row["rating"]),
                        int(row["in_stock"]),
                        cat_id
                    ))
                    books_inserted += 1
            conn.commit()

            logger.info(f"Inserted {len(cat_map)} categories and {books_inserted} books into SQLite DB.")
            return len(cat_map), books_inserted
        finally:
            conn.close()

    def run_required_queries(self) -> List[Dict]:
        """
        Execute the 5 required SQL queries covering:
        SELECT/WHERE, ORDER BY, LIMIT, DISTINCT, IN/BETWEEN, and JOIN.
        """
        queries = [
            {
                "id": "Q1",
                "name": "SELECT & WHERE (In-Stock Highly Rated Books)",
                "sql": "SELECT book_id, title, rating, price_gbp, price_inr FROM books WHERE in_stock = 1 AND rating >= 4 LIMIT 5;"
            },
            {
                "id": "Q2",
                "name": "ORDER BY & LIMIT (Top 5 Most Expensive Books in INR)",
                "sql": "SELECT title, price_gbp, price_inr, rating FROM books ORDER BY price_inr DESC LIMIT 5;"
            },
            {
                "id": "Q3",
                "name": "DISTINCT (Distinct Catalog Categories)",
                "sql": "SELECT DISTINCT category_name FROM categories ORDER BY category_name ASC;"
            },
            {
                "id": "Q4",
                "name": "IN & BETWEEN (Books with 4/5 Rating and Price Between 20 and 50 GBP)",
                "sql": "SELECT title, rating, price_gbp, price_inr FROM books WHERE rating IN (4, 5) AND price_gbp BETWEEN 20.0 AND 50.0 LIMIT 5;"
            },
            {
                "id": "Q5",
                "name": "JOIN (Top Highest-Rated Books per Category)",
                "sql": """
                    SELECT b.book_id, b.title, c.category_name, b.rating, b.price_gbp, b.price_inr
                    FROM books b
                    JOIN categories c ON b.category_id = c.category_id
                    WHERE b.rating >= 4
                    ORDER BY c.category_name ASC, b.rating DESC, b.price_inr DESC
                    LIMIT 10;
                """
            }
        ]

        results = []
        conn = self.get_connection()
        try:
            for q in queries:
                df_res = pd.read_sql_query(q["sql"], conn)
                results.append({
                    "id": q["id"],
                    "name": q["name"],
                    "sql": q["sql"],
                    "dataframe": df_res
                })
                logger.info(f"Executed SQL {q['id']} ({q['name']}) -> {len(df_res)} rows returned.")
        finally:
            conn.close()

        return results


if __name__ == "__main__":
    db = ZeptoBookDatabaseManager("data_pipeline/data/processed/books.db")
    db.create_schema()
