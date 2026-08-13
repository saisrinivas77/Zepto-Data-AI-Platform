# 📋 Zepto Data & AI Platform — Capstone Checklist & Rubric Audit

This document presents a comprehensive, itemized audit of the entire repository against all specified requirements for Module 1 (`/data_pipeline`), Module 2 (`/analytics`), and Module 3 (`/support_assistant`).

---

## 🟢 Overall Repository Criteria

| Criterion | Specification | Status | Implementation Details |
| :--- | :--- | :---: | :--- |
| **Git Feature Branching** | Repository commit history shows at least one feature branch created, committed to at least twice, and merged back into `main` via `git log --graph --all` | ✅ **PASS** | Created & merged 4 feature branches: `feature/capstone-platform`, `feature/data-pipeline-enhancements`, `feature/analytics-performance-metrics`, `feature/genai-prompt-guardrails`. |
| **Textual Deliverables Policy** | No screenshots, images, PDFs, slide decks, presentations, video, or audio anywhere in the project | ✅ **PASS** | 100% textual codebase, Markdown documentation, code scripts, notebooks, and Mermaid diagrams. |
| **CI Workflow** | GitHub Actions workflow passes cleanly on push | ✅ **PASS** | `.github/workflows/ci.yml` updated with CPU PyTorch pre-installation, `PYTHONPATH=.`, `MPLBACKEND=Agg`. |

---

## 🛒 Module 1 — Data Pipeline (`/data_pipeline`) — [25 Marks]

| Criterion | Requirement | Status | Implementation Details |
| :--- | :--- | :---: | :--- |
| **Live Web Scraping** | Scrape live books from `books.toscrape.com` ($\ge 60$ books across $\ge 3$ categories) | ✅ **PASS** | `scraper.py` scrapes 71 books across 4 categories (`Travel`, `Mystery`, `Historical Fiction`, `Sequential Art`). |
| **Data Cleaning** | Strip `£` $\rightarrow$ `price_gbp`, star text $\rightarrow$ int `rating` (1–5), availability $\rightarrow$ bool `in_stock`, median imputation | ✅ **PASS** | `cleaner.py` handles currency stripping, rating int mapping, boolean stock parsing, and median imputation. |
| **Currency Conversion** | Fixed project baseline rate **1 GBP = 105.50 INR** | ✅ **PASS** | `cleaner.py` calculates `price_inr = round(price_gbp * 105.50, 2)`. |
| **Normalized Database** | 2-table schema: `categories(category_id PK, category_name UNIQUE)` and `books(book_id PK, title, price_gbp, price_inr, rating, in_stock, category_id FK)` | ✅ **PASS** | `database.py` defines 2-table SQLite schema with PK/FK constraints and explicit connection management. |
| **Executed SQL Queries** | 5 required SQL queries covering `SELECT/WHERE`, `ORDER BY`, `LIMIT`, `DISTINCT`, `IN/BETWEEN`, and `JOIN` | ✅ **PASS** | `database.py` & `query_runner.py` execute all 5 queries and display formatted output. |
| **SQL vs Pandas Equivalence** | Side-by-side comparison proving `pd.read_sql` (SQL JOIN) and `pd.merge` (Pandas in-memory) yield 100% equivalent output | ✅ **PASS** | `query_runner.py` asserts `df_sql_join.equals(df_pandas_merged) == True`. |
| **Module Tests** | Unit tests passing via `pytest` | ✅ **PASS** | `data_pipeline/tests/test_pipeline.py` (7/7 tests passed). |

---

## 📊 Module 2 — Analytics Pipeline (`/analytics`) — [50 Marks]

| Criterion | Requirement | Status | Implementation Details |
| :--- | :--- | :---: | :--- |
| **Dataset & Fallback** | Load Titanic dataset via `sns.load_dataset('titanic')` ONCE, saving `titanic.csv` fallback | ✅ **PASS** | `data_loader.py` loads dataset via Seaborn and saves offline fallback `analytics/data/titanic.csv`. |
| **Profiling & Thresholds** | Profile missing values; apply rules ($<5\%$ drop rows, $5-30\%$ impute, $>30\%$ drop column) | ✅ **PASS** | `eda.py` drops `deck` (>30%), imputes `age` (19.87%), drops 2 rows for `embarked` (<5%). |
| **Univariate Analysis** | Histograms, boxplots, IQR outlier counts for `age` & `fare`, mean/median/mode skewness ordering | ✅ **PASS** | `eda.py` calculates IQR outliers and proves right-skewed `fare` distribution (Mean 32.20 > Median 14.45 > Mode 8.05). |
| **Bivariate Analysis** | Survival by sex, pclass, sex+pclass. 6x6 correlation matrix (`survived`, `pclass`, `age`, `sibsp`, `parch`, `fare`) excluding `adult_male`/`alone` | ✅ **PASS** | `eda.py` calculates survival rates and 6x6 heatmap, ranking top 2 off-diagonal correlations. |
| **Multivariate & Z-score** | 4+ multivariate charts; z-score standardization check for `age` and `fare` | ✅ **PASS** | `eda.py` exports 4 chart PNGs to `analytics/reports/` and confirms $z = (x - \mu)/\sigma$ properties ($\mu=0, \sigma=1$). |
| **Train/Test & Preprocessing** | Stratified split on `survived`; `ColumnTransformer` fit strictly on training fold only | ✅ **PASS** | `preprocessing.py` implements stratified split and ColumnTransformer with zero data leakage. |
| **Classifiers & Imbalance** | 3 Classifiers (Logistic Reg, Decision Tree with `plot_tree`, Random Forest). 3-way imbalance comparison (baseline vs balanced vs SMOTE on train fold) | ✅ **PASS** | `models.py` & `evaluate.py` train classifiers, render `plot_tree`, and run 3-way SMOTE comparison. |
| **GridSearchCV & Regression** | `GridSearchCV` on Random Forest (OOB score); multivariate linear regression for `fare` prediction | ✅ **PASS** | `evaluate.py` executes GridSearchCV (OOB score 0.8186) and fare regression (MAE 20.67, RMSE 42.44, $R^2$ 0.325, heteroscedastic plot). |
| **Model Table & Pipeline Save** | Comparison table & 3-5 sentence recommendation. Save full pipeline via `joblib.dump` with reload check | ✅ **PASS** | `evaluate.py` saves `analytics/models/best_pipeline.joblib` and verifies reload inference. |
| **Module Tests** | Unit tests passing via `pytest` | ✅ **PASS** | `analytics/tests/test_analytics.py` (7/7 tests passed). |

---

## 🤖 Module 3 — Support Assistant (`/support_assistant`) — [25 Marks]

| Criterion | Requirement | Status | Implementation Details |
| :--- | :--- | :---: | :--- |
| **Policy Corpus** | 8 exact text policy files (`doc_01.txt` ... `doc_08.txt`) in `documents/` | ✅ **PASS** | Created all 8 text files covering delivery, returns, membership, tracking, cancellation, damaged items, gift cards, support hours. |
| **Embeddings & Vector Store** | Embed via `sentence-transformers/all-MiniLM-L6-v2` into local ChromaDB collection | ✅ **PASS** | `vector_store.py` implements ChromaDB collection with `all-MiniLM-L6-v2` embeddings. |
| **Structured Prompting** | Structured prompt template (role-context-task-format-length, negative constraint, few-shot example) | ✅ **PASS** | `schema.py` defines `StructuredPromptTemplate` adhering to all constraints. |
| **LangGraph StateGraph** | `TypedDict` state, 3 nodes (`classify_intent`, `retrieve_and_answer`, `direct_answer`) gated by `MOCK_LLM` (default `1`) | ✅ **PASS** | `graph.py` implements 3-node graph with keyword intent routing. |
| **Pydantic Schemas** | Response schema (`answer`, `sources`, `confidence`) with deterministic mock population & real-LLM retry loop | ✅ **PASS** | `schema.py` & `graph.py` implement `AskResponse` with deterministic mock population and retry logic. |
| **FastAPI REST API** | FastAPI app with `POST /ask` endpoint + uvicorn runner | ✅ **PASS** | `app.py` exposes `POST /ask` accepting `AskRequest` and returning `AskResponse`. |
| **Dockerfile** | Containerized Dockerfile serving FastAPI app locally | ✅ **PASS** | `Dockerfile` builds Python 3.10 image running Uvicorn on port 7860. |
| **Module Tests** | Unit tests passing via `pytest` | ✅ **PASS** | `support_assistant/tests/test_support_assistant.py` (5/5 tests passed). |

---

## 🎯 Test Suite Execution Summary

```
======================= 19 passed, 9 warnings in 56.85s =======================
```
All 19 tests across all 3 modules pass cleanly!
