"""
Zepto Model Evaluation & Persistence Module.

Handles model training, evaluation metrics (MAE, MSE, RMSE, R²), cross-validation,
hyperparameter tuning, model comparison generation, feature importance extraction,
and model persistence.
"""

import logging
import os
from pathlib import Path
from typing import Dict, Tuple
import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns
import numpy as np
import pandas as pd
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import GridSearchCV, cross_val_score
from sklearn.pipeline import Pipeline

logger = logging.getLogger(__name__)


def compute_regression_metrics(y_true, y_pred) -> Dict[str, float]:
    """Calculate MAE, MSE, RMSE, and R2 score."""
    mae = mean_absolute_error(y_true, y_pred)
    mse = mean_squared_error(y_true, y_pred)
    rmse = np.sqrt(mse)
    r2 = r2_score(y_true, y_pred)

    return {
        "MAE": round(float(mae), 3),
        "MSE": round(float(mse), 3),
        "RMSE": round(float(rmse), 3),
        "R2": round(float(r2), 4)
    }


def train_and_evaluate_all_models(
    models: Dict[str, Pipeline],
    X_train: pd.DataFrame,
    y_train: pd.Series,
    X_test: pd.DataFrame,
    y_test: pd.Series
) -> Tuple[pd.DataFrame, Dict[str, Pipeline]]:
    """Train candidate models, evaluate test set metrics, and return evaluation summary table."""
    results = []
    trained_models = {}

    for name, pipeline in models.items():
        logger.info(f"Training model pipeline: {name}...")
        pipeline.fit(X_train, y_train)
        
        y_pred = pipeline.predict(X_test)
        metrics = compute_regression_metrics(y_test, y_pred)
        
        # 5-fold CV R2 score
        cv_scores = cross_val_score(pipeline, X_train, y_train, cv=5, scoring="r2")
        metrics["CV_R2_Mean"] = round(float(np.mean(cv_scores)), 4)
        metrics["Model"] = name
        
        results.append(metrics)
        trained_models[name] = pipeline
        logger.info(f" -> {name}: Test RMSE={metrics['RMSE']}, R2={metrics['R2']}, CV_R2={metrics['CV_R2_Mean']}")

    df_comparison = pd.DataFrame(results)[["Model", "MAE", "RMSE", "R2", "CV_R2_Mean"]]
    df_comparison.sort_values(by="RMSE", ascending=True, inplace=True)
    return df_comparison, trained_models


def tune_hyperparameters(
    best_pipeline: Pipeline,
    X_train: pd.DataFrame,
    y_train: pd.Series
) -> Pipeline:
    """Tune hyperparameters using GridSearchCV for Gradient Boosting."""
    logger.info("Executing GridSearchCV hyperparameter tuning on top candidate model...")
    param_grid = {
        "regressor__n_estimators": [100, 150],
        "regressor__learning_rate": [0.05, 0.1],
        "regressor__max_depth": [4, 6]
    }

    grid_search = GridSearchCV(
        estimator=best_pipeline,
        param_grid=param_grid,
        cv=3,
        scoring="neg_root_mean_squared_error",
        n_jobs=-1
    )
    grid_search.fit(X_train, y_train)

    logger.info(f"Best Hyperparameters Found: {grid_search.best_params_}")
    return grid_search.best_estimator_


def extract_feature_importances(pipeline: Pipeline) -> pd.DataFrame:
    """Extract feature importances from trained pipeline."""
    try:
        preprocessor = pipeline.named_steps["preprocessor"]
        regressor = pipeline.named_steps["regressor"]

        # Retrieve feature names after one-hot encoding
        num_cols = preprocessor.transformers_[0][2]
        cat_encoder = preprocessor.transformers_[1][1].named_steps["onehot"]
        cat_cols = preprocessor.transformers_[1][2]
        cat_encoded_cols = list(cat_encoder.get_feature_names_out(cat_cols))
        
        all_feature_names = list(num_cols) + cat_encoded_cols

        if hasattr(regressor, "feature_importances_"):
            importances = regressor.feature_importances_
        elif hasattr(regressor, "coef_"):
            importances = np.abs(regressor.coef_)
        else:
            return pd.DataFrame()

        df_imp = pd.DataFrame({
            "feature": all_feature_names,
            "importance": importances
        }).sort_values(by="importance", ascending=False)
        return df_imp
    except Exception as e:
        logger.warning(f"Could not extract feature importances: {e}")
        return pd.DataFrame()


def generate_model_evaluation_visualizations(
    pipeline: Pipeline,
    X_test: pd.DataFrame,
    y_test: pd.Series,
    output_dir: str = "analytics/reports/"
) -> Dict[str, str]:
    """Generate model evaluation plots: Feature Importances & Actual vs Predicted scatter."""
    out_path = Path(output_dir)
    out_path.mkdir(parents=True, exist_ok=True)
    generated = {}

    # Chart 5: Feature Importances
    df_imp = extract_feature_importances(pipeline)
    if not df_imp.empty:
        fig, ax = plt.subplots(figsize=(9, 5))
        sns.barplot(
            data=df_imp.head(10), x="importance", y="feature",
            palette="mako", ax=ax
        )
        ax.set_title("Top 10 Machine Learning Feature Importances", fontsize=13, fontweight="bold", pad=12)
        ax.set_xlabel("Relative Feature Importance Score", fontsize=11)
        ax.set_ylabel("Engineered Feature", fontsize=11)
        
        chart_5_path = str(out_path / "05_feature_importance.png")
        plt.tight_layout()
        plt.savefig(chart_5_path, dpi=300)
        plt.close()
        generated["feature_importance"] = chart_5_path

    # Chart 6: Actual vs Predicted Delivery Time Scatter
    y_pred = pipeline.predict(X_test)
    fig, ax = plt.subplots(figsize=(8, 5))
    sns.scatterplot(x=y_test, y=y_pred, alpha=0.7, color="#2b5c8f", ax=ax)
    
    # Identity line y=x
    min_val = min(y_test.min(), y_pred.min())
    max_val = max(y_test.max(), y_pred.max())
    ax.plot([min_val, max_val], [min_val, max_val], "r--", linewidth=2, label="Ideal Prediction (y = x)")
    
    ax.set_title("Gradient Boosting: Actual vs Predicted Delivery Time", fontsize=13, fontweight="bold", pad=12)
    ax.set_xlabel("Actual Delivery Time (Minutes)", fontsize=11)
    ax.set_ylabel("Predicted Delivery Time (Minutes)", fontsize=11)
    ax.legend(frameon=True, facecolor="white")
    
    chart_6_path = str(out_path / "06_actual_vs_predicted.png")
    plt.tight_layout()
    plt.savefig(chart_6_path, dpi=300)
    plt.close()
    generated["actual_vs_predicted"] = chart_6_path

    return generated


def save_best_model(
    pipeline: Pipeline,
    output_path: str = "analytics/models/best_model.joblib"
) -> str:
    """Serialize and save trained best model pipeline."""
    out_file = Path(output_path)
    out_file.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(pipeline, out_file)
    logger.info(f"Best model pipeline successfully serialized to {output_path}")
    return output_path

