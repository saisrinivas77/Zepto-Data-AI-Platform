# ⚡ Zepto Data & AI Platform — Production Architecture

[![Build Status](https://img.shields.io/badge/CI%2FCD-Passing-brightgreen?style=for-the-badge&logo=github-actions)](https://github.com/saisrinivas77/Zepto-Data-AI-Platform/actions)
[![Python Version](https://img.shields.io/badge/Python-3.10%2B-blue?style=for-the-badge&logo=python)](https://www.python.org/)
[![License](https://img.shields.io/badge/License-MIT-orange?style=for-the-badge)](LICENSE)
[![Test Suite](https://img.shields.io/badge/Tests-19%2F19%20Passed-success?style=for-the-badge&logo=pytest)](CAPSTONE_CHECKLIST.md)

An end-to-end, production-grade Quick-Commerce Data & AI Engineering Platform integrating **Web Scraped Data Engineering**, **Predictive Machine Learning Analytics**, and **Grounded Zero-Hallucination GenAI Support Automation** for Zepto.

> **Note on Submission Format & Project Rules**: No screenshots, images, PDFs, slide decks, presentations, video, or audio are required or accepted anywhere in this project. All deliverables, system architectures, code implementations, analytical findings, statistical metrics, and evaluations are 100% textual (Markdown, `.py`, `.ipynb`, Mermaid diagrams).

---

## 📌 Executive Summary & Architectural Overview

This repository implements an end-to-end data and AI platform comprising three tightly integrated subsystems:

1. **`/data_pipeline` (Data Engineering Subsystem — 25 Marks)**: Scrapes live product data from `books.toscrape.com` ($\ge 60$ books across $\ge 3$ categories), cleans price/rating/availability fields, enriches data with fixed-rate currency conversion (**1 GBP = 105.50 INR**), loads data into a normalized 2-table SQLite schema (`categories` PK $\rightarrow$ `books` FK), executes 5 required SQL queries, and asserts `pd.read_sql` vs `pd.merge` equivalence.
2. **`/analytics` (Analytics & ML Subsystem — 50 Marks)**: Profiles the Titanic dataset loaded via `sns.load_dataset('titanic')` with an offline `titanic.csv` fallback. Applies percentage threshold missing value rules ($<5\%$, $5-30\%$, $>30\%$), univariate IQR outlier & skewness analysis, bivariate survival breakdowns, 6x6 correlation matrix (`survived`, `pclass`, `age`, `sibsp`, `parch`, `fare`) excluding `adult_male`/`alone`, 4 multivariate charts, z-score checks, stratified train/test split, ColumnTransformer preprocessing (fit strictly on train fold), 3 classifiers (Logistic Regression, Decision Tree with `plot_tree`, Random Forest), 3-way imbalance comparison (baseline vs `class_weight='balanced'` vs SMOTE on training fold only), `GridSearchCV` Random Forest tuning (OOB score), Linear Regression fare prediction side-task (MAE, RMSE, $R^2$, Adj $R^2$, residual plot heteroscedasticity), model comparison table, and complete pipeline serialization via `joblib.dump(full_pipeline, ...)`.
3. **`/support_assistant` (Grounded GenAI Subsystem — 25 Marks)**: Embeds 8 official policy corpus text files (`doc_01.txt` ... `doc_08.txt`) using `sentence-transformers/all-MiniLM-L6-v2` into ChromaDB. Orchestrates query routing via a 3-node LangGraph `StateGraph` (`classify_intent`, `retrieve_and_answer`, `direct_answer`) gated by environment variable `MOCK_LLM` (default `1`). Serves validated Pydantic JSON responses via a FastAPI `POST /ask` REST API and containerized local Dockerfile (`CMD ["uvicorn", "app:app", "--host", "0.0.0.0", "--port", "7860"]`).

---

## 🏗️ End-to-End System Flow Architecture

```mermaid
flowchart TD
    subgraph DataEngineering["Module 1: Data Engineering Pipeline (/data_pipeline)"]
        A[books.toscrape.com Web Scraper] -->|Raw JSON| B[Data Cleaner & Converter]
        B -->|Fixed Rate: 1 GBP = 105.50 INR| C[Data Quality Validator]
        C -->|SQLAlchemy ORM| D[(SQLite DB: books.db)]
        D -->|SQL Queries & pd.merge| E[Query Equivalence Verifier]
    end

    subgraph AnalyticsML["Module 2: Analytics & Machine Learning (/analytics)"]
        F[sns.load_dataset 'titanic'] -->|Offline Fallback| G[titanic.csv]
        G -->|Threshold Rule Cleaning| H[EDA Diagnostics & 6x6 Heatmap]
        H -->|Stratified Train/Test Split| I[ColumnTransformer Preprocessor]
        I -->|Classifiers & Imbalance SMOTE| J[Logistic Reg / DecisionTree / Random Forest]
        J -->|GridSearchCV & Regression Side-Task| K[Persisted Model: best_pipeline.joblib]
    end

    subgraph GroundedGenAI["Module 3: Grounded GenAI Support Assistant (/support_assistant)"]
        L[8 Policy Corpus Documents] -->|SentenceTransformers| M[MiniLM-L6-v2 Embedding Engine]
        M -->|Vector Index| N[ChromaDB Collection]
        O[User Query] -->|MOCK_LLM Keyword Router| P[LangGraph StateGraph Router]
        P -->|policy_question| Q[retrieve_and_answer Node]
        P -->|general_question| R[direct_answer Node]
        N --> Q
        Q -->|Pydantic Model| S[FastAPI POST /ask Endpoint]
        R --> S
    end
```

---

## 🛠️ Module Execution Instructions

### 1. Environment Setup

```bash
# Clone the repository
git clone https://github.com/saisrinivas77/Zepto-Data-AI-Platform.git
cd Zepto-Data-AI-Platform

# Install consolidated production dependencies
pip install -r requirements.txt
```

---

### 2. Module 1: Data Engineering Pipeline (`/data_pipeline`)

Run live books web scraper, fixed currency converter (**1 GBP = 105.50 INR**), SQLite database populator, and SQL/Pandas query verifier:

```bash
python data_pipeline/src/pipeline.py
```

*Generated Artifacts*:
- Scraped Raw Data: `data_pipeline/data/raw/raw_scraped_books.json`
- Cleaned CSV: `data_pipeline/data/processed/cleaned_books.csv`
- SQLite Database: `data_pipeline/data/processed/books.db` (`categories` PK $\rightarrow$ `books` FK)

---

### 3. Module 2: Analytics & Machine Learning Pipeline (`/analytics`)

Run dataset loader (`sns.load_dataset('titanic')`), profile missing values, execute univariate/bivariate EDA, train candidate models, run SMOTE training fold comparison, tune Random Forest via `GridSearchCV`, evaluate fare regression side-task, and serialize complete fitted pipeline:

```bash
python analytics/src/pipeline.py
```

*Generated Artifacts*:
- Offline Fallback CSV: `analytics/data/titanic.csv`
- EDA Charts: `analytics/reports/01_univariate_distributions.png`, `02_correlation_heatmap.png`, `03_bivariate_survival.png`, `04_multivariate_data_story.png`, `05_decision_tree.png`, `06_regression_residuals.png`
- Serialized Pipeline: `analytics/models/best_pipeline.joblib`

To launch the top-to-bottom executable notebook:

```bash
jupyter notebook analytics/notebooks/01_end_to_end_analysis.ipynb
```

---

### 4. Module 3: Grounded GenAI Support Assistant (`/support_assistant`)

Index 8 policy documents into ChromaDB and launch FastAPI server locally:

```bash
python support_assistant/app.py
```

*Access REST Interface*: Open web browser at `http://localhost:7860/docs` or send POST requests to `http://localhost:7860/ask`.

Example API calls (recorded raw JSON responses in default `MOCK_LLM=1` mode):

**Policy Query Call (`policy_question` route)**:
```bash
curl -X POST "http://localhost:7860/ask" -H "Content-Type: application/json" -d '{"query": "How long does delivery take?"}'
```
*JSON Response*:
```json
{
  "answer": "Based on the retrieved context: Zepto delivers grocery and household essentials to serviceable pin codes within 10 to 30 minutes of order confirmation...",
  "sources": ["doc_01"],
  "confidence": 1.0
}
```

**General Query Call (`general_question` route)**:
```bash
curl -X POST "http://localhost:7860/ask" -H "Content-Type: application/json" -d '{"query": "Who won the World Cup?"}'
```
*JSON Response*:
```json
{
  "answer": "I can only answer questions about Zepto policies right now.",
  "sources": [],
  "confidence": 1.0
}
```

**Containerized Local Build & Run**:
```bash
docker build -t zepto-support-assistant support_assistant/
docker run -p 7860:7860 zepto-support-assistant
```

---

## 🧪 Automated Testing Suite

Run pytest across all module directories:

```bash
# Run full repository test suite (19 / 19 tests)
python -m pytest

# Run individual module test suites
python -m pytest data_pipeline/tests/
python -m pytest analytics/tests/
python -m pytest support_assistant/tests/
```

---

## 🌿 Git Branching Strategy

Feature branch development was committed to and merged back into `main`:

```bash
git log --graph --oneline --all
```

---

## 📜 License
This project is licensed under the **MIT License** - see the [LICENSE](LICENSE) file for details.
