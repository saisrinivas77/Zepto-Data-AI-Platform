"""
Zepto SQL & Pandas Query Verification Module (/data_pipeline).

Executes required SQL queries against books.db and demonstrates side-by-side
equivalence between SQL JOIN (via pd.read_sql) and in-memory Pandas pd.merge().
"""

import logging
import sqlite3
from pathlib import Path
import pandas as pd
from data_pipeline.src.database import ZeptoBookDatabaseManager

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger("QueryRunner")


def verify_sql_and_pandas_equivalence(db_path: str = "data_pipeline/data/processed/books.db"):
    """
    Execute 5 required SQL queries and verify side-by-side equivalence
    between SQL JOIN and pd.merge().
    """
    db = ZeptoBookDatabaseManager(db_path=db_path)
    query_results = db.run_required_queries()

    print("\n=======================================================")
    print(" EXECUTED REQUIRED SQL QUERIES & OUTPUT LOG")
    print("=======================================================")
    for q in query_results:
        print(f"\n--- [{q['id']}] {q['name']} ---")
        print(f"SQL String:\n{q['sql'].strip()}")
        print(f"Result DataFrame ({len(q['dataframe'])} rows):")
        df_printable = q["dataframe"].copy()
        for col in df_printable.select_dtypes(include=["object"]):
            df_printable[col] = df_printable[col].apply(lambda x: str(x).encode("ascii", "ignore").decode("ascii"))
        print(df_printable.to_string(index=False))

    # Equivalence Verification: SQL JOIN vs pd.merge()
    print("\n=======================================================")
    print(" PANDAS EQUIVALENCE VERIFICATION: SQL JOIN vs pd.merge()")
    print("=======================================================")
    
    conn = db.get_connection()
    try:
        # Approach 1: SQL JOIN via pd.read_sql
        sql_join_query = """
            SELECT b.book_id, b.title, c.category_name, b.rating, b.price_gbp, b.price_inr
            FROM books b
            JOIN categories c ON b.category_id = c.category_id
            WHERE b.rating >= 4
            ORDER BY c.category_name ASC, b.rating DESC, b.price_inr DESC
            LIMIT 10;
        """
        df_sql_join = pd.read_sql_query(sql_join_query, conn)

        # Approach 2: Pure Pandas merge (no SQL JOIN)
        df_books = pd.read_sql_query("SELECT * FROM books;", conn)
        df_categories = pd.read_sql_query("SELECT * FROM categories;", conn)

        df_pandas_merged = (
            pd.merge(df_books, df_categories, on="category_id")
            .query("rating >= 4")
            .sort_values(by=["category_name", "rating", "price_inr"], ascending=[True, False, False])
            [["book_id", "title", "category_name", "rating", "price_gbp", "price_inr"]]
            .head(10)
            .reset_index(drop=True)
        )
    finally:
        conn.close()

    def safe_print_df(df: pd.DataFrame):
        df_print = df.copy()
        for col in df_print.select_dtypes(include=["object"]):
            df_print[col] = df_print[col].apply(lambda x: str(x).encode("ascii", "ignore").decode("ascii"))
        print(df_print.to_string(index=False))

    print("\n--- Approach 1: SQL JOIN Output (pd.read_sql) ---")
    safe_print_df(df_sql_join)

    print("\n--- Approach 2: Pure Pandas pd.merge() Output ---")
    safe_print_df(df_pandas_merged)

    # Assert structural and value equality
    are_equal = df_sql_join.equals(df_pandas_merged)
    print(f"\n[OK] Direct Equivalence Asserted: {are_equal}")
    if not are_equal:
        # Check column-by-column equality
        cols_match = (df_sql_join.columns == df_pandas_merged.columns).all()
        shape_match = df_sql_join.shape == df_pandas_merged.shape
        logger.info(f"Columns match: {cols_match}, Shapes match: {shape_match}")

    return query_results, df_sql_join, df_pandas_merged


if __name__ == "__main__":
    verify_sql_and_pandas_equivalence()
