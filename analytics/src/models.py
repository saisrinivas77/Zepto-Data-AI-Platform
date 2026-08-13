"""
Zepto Machine Learning Models Module.

Defines and instantiates candidate ML model pipelines combining preprocessing
and regression estimators.
"""

import logging
from typing import Dict
from sklearn.linear_model import LinearRegression, Ridge
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
from sklearn.pipeline import Pipeline
from analytics.src.preprocessing import build_preprocessor

logger = logging.getLogger(__name__)


def get_candidate_pipelines(seed: int = 42) -> Dict[str, Pipeline]:
    """
    Return dictionary of full ML model pipelines:
    1. Baseline Linear Regression
    2. Regularized Ridge Regression
    3. Random Forest Regressor
    4. Gradient Boosting Regressor
    """
    preprocessor = build_preprocessor()

    models = {
        "Baseline_LinearRegression": Pipeline([
            ("preprocessor", preprocessor),
            ("regressor", LinearRegression())
        ]),
        "Ridge_Regression": Pipeline([
            ("preprocessor", preprocessor),
            ("regressor", Ridge(alpha=1.0, random_state=seed))
        ]),
        "Random_Forest": Pipeline([
            ("preprocessor", preprocessor),
            ("regressor", RandomForestRegressor(n_estimators=100, max_depth=12, random_state=seed, n_jobs=-1))
        ]),
        "Gradient_Boosting": Pipeline([
            ("preprocessor", preprocessor),
            ("regressor", GradientBoostingRegressor(n_estimators=120, learning_rate=0.08, max_depth=5, random_state=seed))
        ])
    }

    logger.info(f"Initialized {len(models)} candidate ML pipelines.")
    return models


def get_model_pipeline_names() -> list:
    """Return list of candidate model names for performance tracking."""
    return ["Baseline_LinearRegression", "Ridge_Regression", "Random_Forest", "Gradient_Boosting"]
