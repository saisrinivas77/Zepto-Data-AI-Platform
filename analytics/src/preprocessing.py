"""
Zepto Analytics Preprocessing Module (/analytics).

Builds Scikit-Learn ColumnTransformer and Pipeline for leakage-free feature processing.
All imputing, encoding (sex, embarked), and scaling (StandardScaler) are fit strictly
on the training split only and applied in transform-only mode to the test split.
"""

import logging
from typing import List, Tuple, Dict
import pandas as pd
import numpy as np
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.model_selection import train_test_split

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger("AnalyticsPreprocessing")

NUMERIC_FEATURES = ["pclass", "age", "sibsp", "parch", "fare"]
CATEGORICAL_FEATURES = ["sex", "embarked"]
TARGET_VARIABLE = "survived"


def build_preprocessor() -> ColumnTransformer:
    """
    Build structural ColumnTransformer pipeline for per-column preprocessing:
    - Numeric: Median Imputer -> StandardScaler
    - Categorical: Most Frequent Imputer -> OneHotEncoder (handle_unknown='ignore')
    """
    numeric_transformer = Pipeline(steps=[
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler())
    ])

    categorical_transformer = Pipeline(steps=[
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("onehot", OneHotEncoder(handle_unknown="ignore", sparse_output=False))
    ])

    preprocessor = ColumnTransformer(
        transformers=[
            ("num", numeric_transformer, NUMERIC_FEATURES),
            ("cat", categorical_transformer, CATEGORICAL_FEATURES)
        ]
    )

    return preprocessor


def create_stratified_split(
    df: pd.DataFrame,
    test_size: float = 0.20,
    seed: int = 42
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.Series, pd.Series]:
    """
    Perform stratified train/test split on target 'survived' to preserve class balance.
    """
    X = df[NUMERIC_FEATURES + CATEGORICAL_FEATURES]
    y = df[TARGET_VARIABLE]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, random_state=seed, stratify=y
    )

    train_class_ratio = dict(round(y_train.value_counts(normalize=True), 4))
    test_class_ratio = dict(round(y_test.value_counts(normalize=True), 4))

    logger.info(f"Stratified Split Created (test_size={test_size}): Train={len(X_train)}, Test={len(X_test)}")
    logger.info(f"Class Distribution: Train={train_class_ratio}, Test={test_class_ratio}")

    return X_train, X_test, y_train, y_test


if __name__ == "__main__":
    from analytics.src.data_loader import load_titanic_dataset
    from analytics.src.eda import apply_missing_value_strategy
    df = load_titanic_dataset()
    df_clean, _ = apply_missing_value_strategy(df)
    X_tr, X_te, y_tr, y_te = create_stratified_split(df_clean)
    pre = build_preprocessor()
    X_tr_proc = pre.fit_transform(X_tr)
    X_te_proc = pre.transform(X_te)
    print("X_train shape:", X_tr_proc.shape)
    print("X_test shape:", X_te_proc.shape)
