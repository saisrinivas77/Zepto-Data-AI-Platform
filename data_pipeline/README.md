# 🛒 Module 1 — Data Pipeline (`/data_pipeline`)

## Subsystem Overview
Module 1 implements an automated Data Engineering Pipeline designed to scrape catalog pricing and availability data from `books.toscrape.com`, clean and enrich the raw fields, convert currencies using the project baseline fixed conversion rate (**1 GBP = 105.50 INR**), load data into a normalized SQLite relational database (`categories` PK $\rightarrow$ `books` FK), execute required analytical SQL queries, and assert side-by-side equivalence between relational SQL `JOIN` operations and in-memory Pandas `pd.merge()`.

## Data Pipeline Mechanics

1. **Scraper (`scraper.py`)**:
   - Scrapes live product data across $\ge 3$ catalog categories from `http://books.toscrape.com`.
   - Returns title, price with currency symbol, star rating text ("One"..."Five"), availability status, and category. Includes offline sample fallback.

2. **Cleaner & Converter (`cleaner.py`)**:
   - Strips currency symbol `£` $\rightarrow$ float `price_gbp`.
   - Maps star rating text $\rightarrow$ integer `rating` (1–5).
   - Parses availability text $\rightarrow$ boolean `in_stock`.
   - Median imputation for missing numeric fields.
   - Enriches records with fixed currency conversion: `price_inr = round(price_gbp * 105.50, 2)`.

3. **Normalized Relational Schema (`database.py`)**:
   - `categories` (Dimension Table): `category_id INTEGER PRIMARY KEY AUTOINCREMENT`, `category_name TEXT UNIQUE`.
   - `books` (Fact Table): `book_id INTEGER PRIMARY KEY AUTOINCREMENT`, `title TEXT`, `price_gbp REAL`, `price_inr REAL`, `rating INTEGER`, `in_stock INTEGER`, `category_id INTEGER FOREIGN KEY REFERENCES categories(category_id)`.

4. **Executed SQL Queries & pandas Equivalence (`query_runner.py`)**:
   - **Q1 (SELECT/WHERE)**: In-stock books with rating $\ge 4$.
   - **Q2 (ORDER BY/LIMIT)**: Top 5 most expensive catalog items in INR.
   - **Q3 (DISTINCT)**: Unique category names sorted alphabetically.
   - **Q4 (IN/BETWEEN)**: High-rated books (4 or 5 stars) priced between 20.0 and 50.0 GBP.
   - **Q5 (JOIN)**: Top highest-rated books per category joined with category metadata.
   - **Side-by-Side Equivalence Check**: Compares `pd.read_sql` (SQL JOIN) output directly with `pd.merge()` (Pandas merge in memory) asserting `df_sql_join.equals(df_pandas_merged) == True`.

## Execution Command

```bash
python data_pipeline/src/pipeline.py
```
