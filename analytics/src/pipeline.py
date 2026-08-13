"""
Zepto End-to-End Analytics & Machine Learning Pipeline CLI (/analytics).

Orchestrates Titanic dataset loading, profiling, threshold missing value handling,
univariate/bivariate/multivariate EDA, stratified train/test splitting, ColumnTransformer
preprocessing, candidate classifier evaluation (Logistic Regression, Decision Tree, Random Forest),
Decision Tree plot_tree visualization, 3-way imbalance strategy evaluation, GridSearchCV tuning with OOB score,
multivariate linear regression side-task for fare prediction, side-by-side model comparison, and full pipeline serialization.
"""

import logging
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent))

from analytics.src.data_loader import load_titanic_dataset, profile_dataset
from analytics.src.eda import (
    apply_missing_value_strategy,
    compute_univariate_metrics,
    compute_bivariate_analysis,
    perform_zscore_standardization_check,
    generate_eda_visualizations
)
from analytics.src.preprocessing import build_preprocessor, create_stratified_split
from analytics.src.models import get_candidate_classifier_pipelines
from analytics.src.evaluate import (
    train_and_evaluate_classifiers,
    evaluate_imbalance_handling,
    tune_random_forest_hyperparameters,
    evaluate_regression_sidetask,
    save_and_verify_pipeline
)

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger("AnalyticsPipeline")


def run_analytics_pipeline(
    csv_path: str = "analytics/data/titanic.csv",
    reports_dir: str = "analytics/reports/",
    model_output_path: str = "analytics/models/best_pipeline.joblib"
) -> bool:
    """Run full Analytics & ML Pipeline end-to-end."""
    logger.info("=== Starting Zepto Analytics & ML Pipeline (/analytics) ===")

    # Step 1: Data Acquisition & Profiling
    logger.info("Step 1: Loading Titanic dataset & profiling...")
    df_raw = load_titanic_dataset(csv_fallback_path=csv_path)
    profile_summary = profile_dataset(df_raw)

    # Step 2: Data Cleaning & Threshold Missing Value Strategy
    logger.info("Step 2: Applying percentage threshold missing value strategy...")
    df_clean, cleaning_summary = apply_missing_value_strategy(df_raw)

    # Step 3: Exploratory Data Analysis & Visualizations
    logger.info("Step 3: Performing Univariate, Bivariate, Correlation & Z-score checks...")
    univariate_metrics = compute_univariate_metrics(df_clean)
    bivariate_summary, corr_matrix, top_corrs = compute_bivariate_analysis(df_clean)
    z_check = perform_zscore_standardization_check(df_clean)
    charts = generate_eda_visualizations(df_clean, out_dir=reports_dir)

    # Step 4: Stratified Train/Test Split & Pipeline Preprocessing
    logger.info("Step 4: Creating stratified train/test split & building ColumnTransformer...")
    X_train, X_test, y_train, y_test = create_stratified_split(df_clean, test_size=0.20, seed=42)
    preprocessor = build_preprocessor()

    # Step 5: Train & Evaluate Candidate Classifiers
    logger.info("Step 5: Training classifiers (Logistic Regression, Decision Tree, Random Forest)...")
    candidate_pipelines = get_candidate_classifier_pipelines(seed=42)
    df_comparison, trained_models = train_and_evaluate_classifiers(
        X_train, y_train, X_test, y_test, candidate_pipelines, out_dir=reports_dir
    )

    print("\n=======================================================")
    print(" CLASSIFICATION MODEL EVALUATION MATRIX")
    print("=======================================================")
    print(df_comparison.to_string(index=False))

    # Step 6: 3-Way Imbalance Strategy Comparison
    logger.info("Step 6: Evaluating 3-way imbalance handling (Baseline vs Balanced vs SMOTE)...")
    imb_df, imb_conclusion = evaluate_imbalance_handling(X_train, y_train, X_test, y_test, preprocessor)
    print("\n--- Imbalance Handling Comparison ---")
    print(imb_df.to_string(index=False))

    # Step 7: Hyperparameter Tuning via GridSearchCV (Random Forest OOB Score)
    logger.info("Step 7: Executing GridSearchCV hyperparameter tuning on Random Forest...")
    best_params, oob_score, tuned_pipeline = tune_random_forest_hyperparameters(X_train, y_train, preprocessor)

    # Step 8: Regression Side-Task (Predict Fare)
    logger.info("Step 8: Executing Regression Side-Task (Fare Prediction)...")
    reg_metrics, hetero_conclusion = evaluate_regression_sidetask(df_clean, out_dir=reports_dir)
    print("\n--- Regression Side-Task Metrics (Fare Prediction) ---")
    print(f"MAE: {reg_metrics['MAE']}, RMSE: {reg_metrics['RMSE']}, R2: {reg_metrics['R2']}, Adj_R2: {reg_metrics['Adjusted_R2']}")

    # Step 9: Save Fitted Pipeline & Verify Reload
    logger.info("Step 9: Serializing complete fitted pipeline via joblib...")
    save_and_verify_pipeline(tuned_pipeline, X_test, model_path=model_output_path)

    logger.info("=== Zepto Analytics & ML Pipeline Completed Successfully ===")
    return True


if __name__ == "__main__":
    run_analytics_pipeline()
