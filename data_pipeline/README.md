# Zepto Data Engineering Pipeline (`/data_pipeline`)

## 📌 Module Overview
The **Data Engineering Pipeline** is Module 1 of the **Zepto Data & AI Platform Capstone Project**. It implements an automated, production-grade ETL/ELT pipeline designed to scrape, clean, validate, transform, and persist catalog and pricing data for quick-commerce operational analytics.

---

## 🏗️ Architecture

```text
               ┌──────────────────────────────────────┐
               │         Scraping Ingestion           │
               │  Requests + BeautifulSoup + Retries  │
               └──────────────────┬───────────────────┘
                                  │
                                  ▼
               ┌──────────────────────────────────────┐
               │           Staging Layer              │
               │ Raw JSON + `raw_products` DB Table   │
               └──────────────────┬───────────────────┘
                                  │
                                  ▼
               ┌──────────────────────────────────────┐
               │    Data Cleaning & Validation        │
               │  Deduplication + Imputation + Schema │
               └──────────────────┬───────────────────┘
                                  │
                                  ▼
               ┌──────────────────────────────────────┐
               │     Normalized SQLite Database       │
               │ `dim_categories` + `fact_products`   │
               └──────────────────────────────────────┘
```

---

## 🛠️ Components & File Structure

```text
data_pipeline/
├── README.md                 # Module documentation
├── data/
│   ├── raw/                  # Raw scraped JSON payloads
│   └── processed/            # SQLite DB & processed CSVs
├── src/
│   ├── scraper.py            # Web scraper with backoff retry & fallback
│   ├── cleaner.py            # Data cleaning & feature transformation
│   ├── database.py           # SQLAlchemy database schema & manager
│   ├── validator.py          # Data quality assertion runner
│   └── pipeline.py           # Master pipeline CLI orchestrator
└── tests/
    └── test_pipeline.py      # Automated pytest suite
```

---

## 🗄️ Relational Database Schema

The relational database uses **SQLite** via **SQLAlchemy** to model normalized dimension and fact tables:

1. **`raw_products` (Staging Table)**:
   - Preserves original scraped text strings (`raw_mrp`, `raw_price`, `scraped_title`) for full auditability.
2. **`dim_categories` (Dimension Table)**:
   - `category_id` (PK), `category_name` (Unique string).
3. **`fact_products_cleaned` (Fact Table)**:
   - `id` (PK), `product_id` (FK string), `product_name`, `category_id` (FK), `mrp_inr`, `discounted_price_inr`, `discount_percent`, `pack_weight`, `in_stock`, `customer_rating`, `updated_at`.

---

## 🧪 Data Quality Assertions (`validator.py`)
The pipeline runs automated sanity checks before database population:
- **Required Columns**: Asserts mandatory presence of essential fields.
- **Null Percentage Check**: Flags columns with > 5% null values.
- **Numeric Range Enforcement**: Validates MRP $\ge$ 0 and ratings within $[1.0, 5.0]$.
- **Price Logic Rule**: Enforces $\text{discounted\_price} \le \text{MRP}$.

---

## 🚀 Execution Instructions

Run the data pipeline end-to-end from the project root:

```bash
python data_pipeline/src/pipeline.py
```

Run automated tests:

```bash
pytest data_pipeline/tests/
```

---

## 📊 Sample Verification Output

```text
2026-08-09 21:45:00 [INFO] === Starting Zepto Data Engineering Pipeline ===
2026-08-09 21:45:01 [INFO] Step 1: Ingesting / Scraping catalog data...
2026-08-09 21:45:01 [INFO] Step 2: Initializing Database & Staging Raw Records...
2026-08-09 21:45:02 [INFO] Step 3: Executing Data Cleaning & Transformations...
2026-08-09 21:45:02 [INFO] Step 4: Running Data Quality Assertions...
2026-08-09 21:45:02 [INFO] Data Quality Validation Status: PASS
2026-08-09 21:45:03 [INFO] Step 5: Populating Relational Database Tables...
2026-08-09 21:45:03 [INFO] === Pipeline Execution Summary ===
2026-08-09 21:45:03 [INFO] Raw Staged Records: 250
2026-08-09 21:45:03 [INFO] Cleaned Fact Records: 85
2026-08-09 21:45:03 [INFO] Dimension Categories: 6
2026-08-09 21:45:03 [INFO] Average Discount %: 11.24%
```
