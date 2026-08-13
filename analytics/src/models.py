"""
Zepto Candidate ML Models Module (/analytics).

Defines candidate classification estimator pipelines (Logistic Regression, Decision Tree, Random Forest)
and multivariate regression pipeline for fare prediction.
"""

import logging
from typing import Dict
from sklearn.linear_model import LogisticRegression, LinearRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.pipeline import Pipeline
from analytics.src.preprocessing import build_preprocessor

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger("AnalyticsModels")


def get_candidate_classifier_pipelines(seed: int = 42) -> Dict[str, Pipeline]:
    """
    Return dictionary of full classification pipelines:
    1. Logistic Regression
    2. Decision Tree Classifier
    3. Random Forest Classifier (with oob_score=True)
    """
    preprocessor = build_preprocessor()

    classifiers = {
        "Logistic_Regression": Pipeline([
            ("preprocessor", preprocessor),
            ("classifier", LogisticRegression(max_iter=1000, random_state=seed))
        ]),
        "Decision_Tree": Pipeline([
            ("preprocessor", preprocessor),
            ("classifier", DecisionTreeClassifier(max_depth=5, random_state=seed))
        ]),
        "Random_Forest": Pipeline([
            ("preprocessor", preprocessor),
            ("classifier", RandomForestClassifier(
                n_estimators=100, max_depth=10, oob_score=True, random_state=seed, n_jobs=-1
            ))
        ])
    }

    logger.info(f"Initialized {len(classifiers)} candidate classification pipelines.")
    return classifiers


def get_regression_pipeline() -> Pipeline:
    """Return multivariate linear regression pipeline for fare prediction side-task."""
    preprocessor = build_preprocessor()
    reg_pipeline = Pipeline([
        ("preprocessor", preprocessor),
        ("regressor", LinearRegression())
    ])
    return reg_pipeline
