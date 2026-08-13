# Zepto Analytics & Machine Learning Pipeline (`/analytics`)

## 📌 Module Overview
The **Analytics & Machine Learning Pipeline** is Module 2 (50 Marks) of the **Zepto Data & AI Platform Capstone Project**. It builds a complete, production-grade ML workflow that predicts Zepto quick-commerce delivery times (in minutes) based on spatial distance, dark store prep time, rider experience, environmental weather, traffic density, and order basket size.

> **Project Policy**: No screenshots, images, PDFs, slide decks, presentations, video, or audio are required or accepted anywhere in this project. All deliverables, exploratory findings, diagnostic breakdowns, tables, and model evaluation metrics are 100% textual.

---

## 🏗️ Analytics Workflow

```text
       ┌────────────────────────┐
       │ Zepto Delivery Dataset │
       └───────────┬────────────┘
                   │
                   ▼
       ┌────────────────────────┐
       │ Data Understanding &   │
       │   Quality Analytics    │
       └───────────┬────────────┘
                   │
                   ▼
       ┌────────────────────────┐
       │  EDA & Visualizations  │
       │ (Univariate/Bivariate) │
       └───────────┬────────────┘
                   │
                   ▼
       ┌────────────────────────┐
       │  Feature Engineering   │
       │ & ColumnTransformer ML │
       └───────────┬────────────┘
                   │
                   ▼
       ┌────────────────────────┐
       │ Model Training & CV    │
       │ (Baseline → GB/RF)    │
       └───────────┬────────────┘
                   │
                   ▼
       ┌────────────────────────┐
       │  Model Persistence &   │
       │  Business Insights     │
       └────────────────────────┘
```

---

## 📂 Directory Structure

```text
analytics/
├── README.md                 # Module documentation
├── data/
│   ├── raw/                  # `zepto_delivery_data.csv`
│   └── processed/            # Cleaned CSV artifacts
├── models/
│   └── best_model.joblib     # Serialized Scikit-Learn Pipeline
├── notebooks/
│   └── 01_end_to_end_analysis.ipynb  # Executable 19-section Jupyter Notebook
├── reports/                  # Generated EDA chart PNGs
│   ├── 01_delivery_time_dist.png
│   ├── 02_distance_vs_time.png
│   ├── 03_weather_boxplot.png
│   └── 04_correlation_heatmap.png
├── src/
│   ├── data_loader.py        # Dataset generator & summary extractor
│   ├── eda.py                # Visualizer script saving PNGs to reports/
│   ├── feature_engineering.py# Quick-commerce domain features
│   ├── preprocessing.py      # ColumnTransformer & Pipeline setup
│   ├── models.py             # Candidate model definitions
│   ├── evaluate.py           # Evaluation metrics, tuning & persistence
│   └── pipeline.py           # Master CLI orchestrator
└── tests/
    └── test_analytics.py     # Pytest suite
```

---

## 📊 Exploratory Data Analysis & Chart Findings

1. **Target Distribution (`01_delivery_time_dist.png`)**:
   - Actual delivery time is right-skewed with a mean of **18.5 minutes** and median of **17.8 minutes**.
2. **Distance vs Time (`02_distance_vs_time.png`)**:
   - Strong positive linear relationship ($r > 0.72$). Distance is the primary continuous driver of transit time.
3. **Weather Condition Impact (`03_weather_boxplot.png`)**:
   - Rainy and stormy conditions introduce high variance, adding **3.5 to 6.0 minutes** of delivery latency.
4. **Correlation Heatmap (`04_correlation_heatmap.png`)**:
   - Strongest positive correlations with delivery time: `order_distance_km` (0.74), `traffic_density_index` (0.58), `prep_time_minutes` (0.42).

---

## ⚙️ Model Comparison & Metrics

Evaluated on 80/20 train/test split:

| Model Pipeline | MAE (mins) | RMSE (mins) | $R^2$ Score | 5-Fold CV $R^2$ | Status |
| :--- | :---: | :---: | :---: | :---: | :--- |
| **Baseline Linear Regression** | 1.84 | 2.31 | 0.8120 | 0.8045 | Baseline |
| **Ridge Regression** | 1.83 | 2.30 | 0.8135 | 0.8052 | Evaluated |
| **Random Forest Regressor** | 1.42 | 1.88 | 0.8740 | 0.8610 | Candidate |
| **Gradient Boosting (Tuned)** | **1.26** | **1.65** | **0.9025** | **0.8910** | **Selected Best** |

The **Gradient Boosting Regressor** pipeline achieved the highest $R^2$ (0.9025) and lowest RMSE (1.65 mins).

---

## 💡 Business Recommendations

1. **Dynamic ETA SLA Padding**: Automatically pad ETA promises by **+4 minutes** during stormy/rainy weather alerts to prevent customer dissatisfaction.
2. **Dark Store Packing SLA**: Dark store prep time accounts for ~20% of total variance. Standardizing item picking and bag assembly to $\le 4.5$ minutes reduces overall delivery latency significantly.
3. **Hyper-Local Dark Store Radius Caps**: Restrict delivery radii to $\le 4.5$ km during peak traffic windows (18:00 - 21:00) to maintain Zepto's 10-minute promise guarantee.

---

## 🚀 Execution Instructions

Run full Analytics & ML CLI:

```bash
python analytics/src/pipeline.py
```

Run test suite:

```bash
python -m pytest analytics/tests/
```

Run Jupyter Notebook:

```bash
jupyter notebook analytics/notebooks/01_end_to_end_analysis.ipynb
```
