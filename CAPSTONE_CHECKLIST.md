# Zepto Data & AI Platform Capstone Project - Self-Audit Checklist

| Requirement ID | Requirement Description | Status | Implementation Details | Target File / Artifact |
| :--- | :--- | :---: | :--- | :--- |
| **REQ-01** | Single Unified Repository | **PASS** | Consolidated structure with `data_pipeline`, `analytics`, and `support_assistant`. | Root Directory |
| **REQ-02** | Master Root README | **PASS** | Complete architecture, setup, data flow, run instructions, and rubric details. | [README.md](file:///c:/Users/saisr/Downloads/Capstone%20Project/README.md) |
| **REQ-03** | Consolidated Requirements | **PASS** | Pinned dependencies without paid API locks. | [requirements.txt](file:///c:/Users/saisr/Downloads/Capstone%20Project/requirements.txt) |
| **REQ-04** | Security & GitIgnore | **PASS** | Template `.env.example` and standard `.gitignore`. | [.gitignore](file:///c:/Users/saisr/Downloads/Capstone%20Project/.gitignore) |
| **REQ-05** | Git Feature Branch Workflow | **PASS** | Feature branch `feature/capstone-platform` with commits merged into `main`. | Git Repository History |
| **REQ-06** | Textual Deliverables Policy | **PASS** | Strict adherence: No screenshots, images, PDFs, slide decks, presentations, video, or audio are required or accepted. | All README & Document Artifacts |
| **DP-01** | Web Data Scraping | **PASS** | Web scraper with headers, retries, backoff, and fallback generator. | [scraper.py](file:///c:/Users/saisr/Downloads/Capstone%20Project/data_pipeline/src/scraper.py) |
| **DP-02** | Raw & Staging Separation | **PASS** | Raw JSON stored separately; staging table `raw_products`. | [scraper.py](file:///c:/Users/saisr/Downloads/Capstone%20Project/data_pipeline/src/scraper.py) |
| **DP-03** | Data Cleaning Functions | **PASS** | Deduplication, currency cleaning, missing value imputation, text normalizer. | [cleaner.py](file:///c:/Users/saisr/Downloads/Capstone%20Project/data_pipeline/src/cleaner.py) |
| **DP-04** | Relational Database Schema | **PASS** | SQLite database using SQLAlchemy with `dim_categories` and `fact_products_cleaned`. | [database.py](file:///c:/Users/saisr/Downloads/Capstone%20Project/data_pipeline/src/database.py) |
| **DP-05** | Data Quality Assertions | **PASS** | Schema checks, null thresholds, numeric range validation, price logic. | [validator.py](file:///c:/Users/saisr/Downloads/Capstone%20Project/data_pipeline/src/validator.py) |
| **DP-06** | Data Pipeline Orchestrator | **PASS** | End-to-end CLI orchestrator with verification queries and summary logging. | [pipeline.py](file:///c:/Users/saisr/Downloads/Capstone%20Project/data_pipeline/src/pipeline.py) |
| **DP-07** | Data Pipeline Tests | **PASS** | Pytest unit and integration test suite. | [test_pipeline.py](file:///c:/Users/saisr/Downloads/Capstone%20Project/data_pipeline/tests/test_pipeline.py) |
| **AN-01** | Delivery Dataset Acquisition | **PASS** | Reproducible quick-commerce delivery performance dataset. | [data_loader.py](file:///c:/Users/saisr/Downloads/Capstone%20Project/analytics/src/data_loader.py) |
| **AN-02** | Exploratory Data Analysis | **PASS** | Distribution, scatter, boxplot, and correlation heatmap PNGs exported to reports. | [eda.py](file:///c:/Users/saisr/Downloads/Capstone%20Project/analytics/src/eda.py) |
| **AN-03** | Feature Engineering | **PASS** | Weather severity score, rush hour flag, item density, workload index. | [feature_engineering.py](file:///c:/Users/saisr/Downloads/Capstone%20Project/analytics/src/feature_engineering.py) |
| **AN-04** | Scikit-Learn Preprocessing | **PASS** | `ColumnTransformer` with scaling and OneHotEncoding fitted strictly on train set. | [preprocessing.py](file:///c:/Users/saisr/Downloads/Capstone%20Project/analytics/src/preprocessing.py) |
| **AN-05** | Candidate ML Models | **PASS** | Baseline Linear Regression, Ridge, Random Forest, Gradient Boosting. | [models.py](file:///c:/Users/saisr/Downloads/Capstone%20Project/analytics/src/models.py) |
| **AN-06** | Model Evaluation & Tuning | **PASS** | MAE, MSE, RMSE, R2, 5-fold CV, GridSearchCV tuning, comparison table. | [evaluate.py](file:///c:/Users/saisr/Downloads/Capstone%20Project/analytics/src/evaluate.py) |
| **AN-07** | Model Persistence | **PASS** | Full pipeline serialized using `joblib` into `best_model.joblib`. | [evaluate.py](file:///c:/Users/saisr/Downloads/Capstone%20Project/analytics/src/evaluate.py) |
| **AN-08** | Business Interpretation | **PASS** | Feature importances, SLA padding, dark store prep optimization recommendations. | [README.md](file:///c:/Users/saisr/Downloads/Capstone%20Project/analytics/README.md) |
| **AN-09** | Executable Jupyter Notebook | **PASS** | Top-to-bottom executable notebook covering all 19 rubric sections. | [01_end_to_end_analysis.ipynb](file:///c:/Users/saisr/Downloads/Capstone%20Project/analytics/notebooks/01_end_to_end_analysis.ipynb) |
| **AN-10** | Analytics Unit Tests | **PASS** | Pytest suite for data loader, preprocessing, training, and inference. | [test_analytics.py](file:///c:/Users/saisr/Downloads/Capstone%20Project/analytics/tests/test_analytics.py) |
| **SA-01** | Policy Document Corpus | **PASS** | Markdown policies with YAML frontmatter headers (delivery, refund, pass, etc.). | [documents/](file:///c:/Users/saisr/Downloads/Capstone%20Project/support_assistant/documents/) |
| **SA-02** | Text Splitting & Metadata | **PASS** | Recursive text splitter preserving document name and category metadata. | [chunker.py](file:///c:/Users/saisr/Downloads/Capstone%20Project/support_assistant/src/chunker.py) |
| **SA-03** | Vector Embeddings | **PASS** | Open-source `sentence-transformers/all-MiniLM-L6-v2` embedding engine. | [embeddings.py](file:///c:/Users/saisr/Downloads/Capstone%20Project/support_assistant/src/embeddings.py) |
| **SA-04** | Vector Store Search | **PASS** | FAISS / NumPy Cosine vector store index with local persistence. | [vector_store.py](file:///c:/Users/saisr/Downloads/Capstone%20Project/support_assistant/src/vector_store.py) |
| **SA-05** | Semantic Retriever | **PASS** | k-NN semantic retriever with similarity score threshold filtering. | [retriever.py](file:///c:/Users/saisr/Downloads/Capstone%20Project/support_assistant/src/retriever.py) |
| **SA-06** | Grounded RAG QA Engine | **PASS** | System prompt enforcing zero-hallucination, exact citations, and missing info disclaimer. | [rag_chain.py](file:///c:/Users/saisr/Downloads/Capstone%20Project/support_assistant/src/rag_chain.py) |
| **SA-07** | Streamlit Interactive UI | **PASS** | Web UI with question input, grounded answer, and source document expanders. | [app.py](file:///c:/Users/saisr/Downloads/Capstone%20Project/support_assistant/app.py) |
| **SA-08** | Support Assistant Tests | **PASS** | Pytest suite for document loading, chunking, retrieval, and hallucination rejection. | [test_support_assistant.py](file:///c:/Users/saisr/Downloads/Capstone%20Project/support_assistant/tests/test_support_assistant.py) |
