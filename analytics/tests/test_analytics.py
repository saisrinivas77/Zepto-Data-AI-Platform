"""
Unit and Integration Tests for Zepto Analytics & Machine Learning Pipeline (/analytics).
"""

import tempfile
import os
import pytest
import pandas as pd
import numpy as np
import joblib

from analytics.src.data_loader import load_titanic_dataset, profile_dataset
from analytics.src.eda import apply_missing_value_strategy, compute_univariate_metrics, compute_bivariate_analysis, perform_zscore_standardization_check
from analytics.src.preprocessing import build_preprocessor, create_stratified_split
from analytics.src.models import get_candidate_classifier_pipelines
from analytics.src.evaluate import (
    train_and_evaluate_classifiers,
    evaluate_imbalance_handling,
    tune_random_forest_hyperparameters,
    evaluate_regression_sidetask,
    save_and_verify_pipeline
)


@pytest.fixture(scope="module")
def titanic_data():
    df_raw = load_titanic_dataset()
    df_clean, summary = apply_missing_value_strategy(df_raw)
    return df_raw, df_clean, summary


def test_titanic_data_loading_and_fallback(titanic_data):
    df_raw, df_clean, summary = titanic_data
    assert len(df_raw) >= 800
    assert "survived" in df_raw.columns
    assert os.path.exists("analytics/data/titanic.csv")


def test_missing_value_thresholding_rules(titanic_data):
    df_raw, df_clean, summary = titanic_data
    assert "deck" not in df_clean.columns  # >30% threshold dropped
    assert df_clean["age"].isna().sum() == 0  # Imputed median
    assert df_clean["embarked"].isna().sum() == 0  # Dropped <5% rows


def test_univariate_metrics_and_skewness(titanic_data):
    _, df_clean, _ = titanic_data
    uni = compute_univariate_metrics(df_clean)
    assert "outliers_count" in uni["age"]
    assert "outliers_count" in uni["fare"]
    assert uni["fare"]["skewness"] == "Right-skewed (Positive skew)"
    assert uni["fare"]["mean"] > uni["fare"]["median"]


def test_bivariate_analysis_and_correlations(titanic_data):
    _, df_clean, _ = titanic_data
    biv, corr, top2 = compute_bivariate_analysis(df_clean)
    assert "by_sex" in biv
    assert "by_pclass" in biv
    assert corr.shape == (6, 6)
    assert len(top2) == 2


def test_zscore_standardization_check(titanic_data):
    _, df_clean, _ = titanic_data
    z_check = perform_zscore_standardization_check(df_clean)
    assert z_check["age"]["verified"] is True
    assert z_check["fare"]["verified"] is True


def test_stratified_split_and_preprocessor(titanic_data):
    _, df_clean, _ = titanic_data
    X_train, X_test, y_train, y_test = create_stratified_split(df_clean, test_size=0.20, seed=42)
    assert len(X_train) > len(X_test)

    preprocessor = build_preprocessor()
    X_tr_proc = preprocessor.fit_transform(X_train)
    X_te_proc = preprocessor.transform(X_test)
    assert X_tr_proc.shape[1] > X_train.shape[1]


def test_classifiers_and_pipeline_serialization(titanic_data):
    _, df_clean, _ = titanic_data
    X_train, X_test, y_train, y_test = create_stratified_split(df_clean, test_size=0.20, seed=42)
    pipelines = get_candidate_classifier_pipelines(seed=42)

    with tempfile.TemporaryDirectory() as tmpdir:
        reports_dir = os.path.join(tmpdir, "reports")
        df_comp, trained_models = train_and_evaluate_classifiers(
            X_train, y_train, X_test, y_test, pipelines, out_dir=reports_dir
        )
        assert len(df_comp) == 3
        assert "f1_score" in df_comp.columns

        model_path = os.path.join(tmpdir, "best_pipeline.joblib")
        best_model = trained_models["Random_Forest"]
        is_valid = save_and_verify_pipeline(best_model, X_test, model_path=model_path)
        assert bool(is_valid) is True
