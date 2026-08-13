"""
Zepto End-to-End Analytics & Machine Learning Pipeline CLI.

Orchestrates raw dataset loading, exploratory data analysis, feature engineering,
preprocessing pipeline instantiation, model training, evaluation, tuning, and best model serialization.
"""

import logging
import sys
from pathlib import Path
import pandas as pd
from sklearn.model_selection import train_test_split

sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent))

from analytics.src.data_loader import load_zepto_dataset, get_dataset_summary
from analytics.src.eda import generate_eda_visualizations
from analytics.src.feature_engineering import add_engineered_features
from analytics.src.preprocessing import clean_analytics_data, prepare_features_and_target
from analytics.src.models import get_candidate_pipelines
from analytics.src.evaluate import (
    train_and_evaluate_all_models,
    tune_hyperparameters,
    compute_regression_metrics,
    extract_feature_importances,
    generate_model_evaluation_visualizations,
    save_best_model
)

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger("AnalyticsPipeline")


def run_analytics_pipeline(
    raw_data_path: str = "analytics/data/raw/zepto_delivery_data.csv",
    reports_dir: str = "analytics/reports/",
    model_output_path: str = "analytics/models/best_model.joblib"
) -> bool:
    """Run full analytics & ML pipeline."""
    logger.info("=== Starting Zepto Analytics & ML Pipeline ===")

    # Step 1: Data Loading & Understanding
    logger.info("Step 1: Loading raw delivery dataset...")
    df_raw = load_zepto_dataset(data_path=raw_data_path)
    summary = get_dataset_summary(df_raw)
    logger.info(f"Loaded dataset: {summary['num_rows']} rows, {summary['num_cols']} columns")

    # Step 2: Exploratory Data Analysis
    logger.info("Step 2: Generating EDA visualizations...")
    charts = generate_eda_visualizations(df_raw, output_dir=reports_dir)

    # Step 3: Data Cleaning & Feature Engineering
    logger.info("Step 3: Cleaning dataset & engineering features...")
    df_clean = clean_analytics_data(df_raw)
    df_feat = add_engineered_features(df_clean)

    # Step 4: Train/Test Split & Preprocessing
    logger.info("Step 4: Splitting features and target (80/20 train/test split)...")
    X, y = prepare_features_and_target(df_feat)
    X_train, X_test, y_train, y_test = train_test_split(X, y, random_state=42, test_size=0.20)
    logger.info(f"Train set: {X_train.shape[0]} rows | Test set: {X_test.shape[0]} rows")

    # Step 5: Candidate Model Training & Evaluation
    logger.info("Step 5: Training candidate ML model pipelines...")
    candidate_models = get_candidate_pipelines()
    df_comparison, trained_models = train_and_evaluate_all_models(
        candidate_models, X_train, y_train, X_test, y_test
    )

    logger.info("\n=== Model Comparison Results ===")
    logger.info(f"\n{df_comparison.to_string(index=False)}")

    # Step 6: Select Best Model & Perform Tuning
    best_model_name = df_comparison.iloc[0]["Model"]
    logger.info(f"Step 6: Best candidate model identified: {best_model_name}")
    best_pipeline = trained_models[best_model_name]

    if "Gradient_Boosting" in best_model_name or "Random_Forest" in best_model_name:
        tuned_pipeline = tune_hyperparameters(best_pipeline, X_train, y_train)
    else:
        tuned_pipeline = best_pipeline

    # Evaluate Tuned Model on Test Set
    y_pred_final = tuned_pipeline.predict(X_test)
    final_metrics = compute_regression_metrics(y_test, y_pred_final)
    logger.info(f"Final Tuned Model Test Metrics: RMSE={final_metrics['RMSE']}, R2={final_metrics['R2']}")

    # Step 7: Feature Importance Extraction & Evaluation Charts
    df_imp = extract_feature_importances(tuned_pipeline)
    if not df_imp.empty:
        logger.info("\n=== Top 5 Most Important Features ===")
        logger.info(f"\n{df_imp.head(5).to_string(index=False)}")

    logger.info("Generating model evaluation chart artifacts...")
    generate_model_evaluation_visualizations(tuned_pipeline, X_test, y_test, output_dir=reports_dir)

    # Step 8: Save Model Pipeline
    save_best_model(tuned_pipeline, output_path=model_output_path)

    logger.info("=== Zepto Analytics & ML Pipeline Successfully Completed ===")
    return True


if __name__ == "__main__":
    success = run_analytics_pipeline()
    if not success:
        sys.exit(1)
