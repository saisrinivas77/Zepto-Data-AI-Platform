"""
Unit and Integration Tests for Zepto Analytics & Machine Learning Pipeline.
"""

import tempfile
import pytest
import pandas as pd
import numpy as np
import joblib

from analytics.src.data_loader import generate_zepto_delivery_dataset, get_dataset_summary
from analytics.src.feature_engineering import add_engineered_features
from analytics.src.preprocessing import clean_analytics_data, build_preprocessor, prepare_features_and_target
from analytics.src.models import get_candidate_pipelines, get_model_pipeline_names
from analytics.src.evaluate import compute_regression_metrics, train_and_evaluate_all_models, save_best_model


@pytest.fixture
def sample_delivery_df():
    return generate_zepto_delivery_dataset(num_samples=100, seed=42)


def test_data_loader_and_summary(sample_delivery_df):
    assert len(sample_delivery_df) >= 100
    summary = get_dataset_summary(sample_delivery_df)
    assert summary["target_variable"] == "actual_delivery_time_minutes"
    assert "order_distance_km" in summary["numerical_cols"]


def test_feature_engineering(sample_delivery_df):
    df_feat = add_engineered_features(sample_delivery_df)
    assert "weather_severity_score" in df_feat.columns
    assert "is_rush_hour" in df_feat.columns
    assert "item_density_per_km" in df_feat.columns
    assert "rider_exp_tier" in df_feat.columns


def test_preprocessing_pipeline(sample_delivery_df):
    df_clean = clean_analytics_data(sample_delivery_df)
    df_feat = add_engineered_features(df_clean)
    X, y = prepare_features_and_target(df_feat)
    
    preprocessor = build_preprocessor()
    X_transformed = preprocessor.fit_transform(X)
    
    assert X_transformed.shape[0] == X.shape[0]
    assert X_transformed.shape[1] > X.shape[1]  # Expanded by OneHotEncoder


def test_model_training_and_evaluation(sample_delivery_df):
    df_clean = clean_analytics_data(sample_delivery_df)
    df_feat = add_engineered_features(df_clean)
    X, y = prepare_features_and_target(df_feat)
    
    X_train, X_test = X.iloc[:80], X.iloc[80:]
    y_train, y_test = y.iloc[:80], y.iloc[80:]
    
    candidate_models = get_candidate_pipelines()
    df_comp, trained_models = train_and_evaluate_all_models(
        candidate_models, X_train, y_train, X_test, y_test
    )
    
    assert not df_comp.empty
    assert "RMSE" in df_comp.columns
    assert "R2" in df_comp.columns


def test_model_persistence_and_inference(sample_delivery_df):
    df_clean = clean_analytics_data(sample_delivery_df)
    df_feat = add_engineered_features(df_clean)
    X, y = prepare_features_and_target(df_feat)
    
    pipeline = get_candidate_pipelines()["Baseline_LinearRegression"]
    pipeline.fit(X, y)
    
    with tempfile.TemporaryDirectory() as tmpdir:
        model_path = f"{tmpdir}/model.joblib"
        save_best_model(pipeline, output_path=model_path)
        
        # Reload model
        loaded_model = joblib.load(model_path)
        preds = loaded_model.predict(X.iloc[:5])
        
        assert len(preds) == 5
        assert np.all(preds > 0)


def test_model_pipeline_names():
    names = get_model_pipeline_names()
    assert len(names) == 4
    assert "Ridge_Regression" in names
