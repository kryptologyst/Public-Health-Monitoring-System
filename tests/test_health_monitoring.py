"""Tests for the public health monitoring system."""

import pytest
import numpy as np
import pandas as pd
from unittest.mock import patch
import sys
from pathlib import Path

# Add src to path
sys.path.append(str(Path(__file__).parent.parent / "src"))

from src.data import HealthDataGenerator, HealthDataConfig, load_synthetic_data
from src.models import BaselineModels, AdvancedHealthModel, ModelEvaluator


class TestHealthDataGenerator:
    """Test the health data generator."""
    
    def test_config_initialization(self):
        """Test configuration initialization."""
        config = HealthDataConfig(n_samples=100, seed=123)
        assert config.n_samples == 100
        assert config.seed == 123
        assert config.air_quality_mean == 120.0
    
    def test_data_generation(self):
        """Test data generation."""
        config = HealthDataConfig(n_samples=50, n_regions=5, seed=42)
        generator = HealthDataGenerator(config)
        
        features, targets = generator.generate_dataset()
        
        # Check shapes
        assert len(features) == 50
        assert len(targets) == 50
        assert features.shape[1] == 10  # 9 features + region_id
        assert targets.shape[1] == 4  # 4 risk types
        
        # Check feature columns
        expected_features = [
            'air_quality_index', 'water_contamination_index', 'population_density',
            'elderly_ratio', 'healthcare_access_score', 'temperature', 'humidity',
            'pollution_index', 'income_level', 'region_id'
        ]
        assert list(features.columns) == expected_features
        
        # Check target columns
        expected_targets = [
            'respiratory_risk', 'waterborne_risk', 'chronic_risk', 'vector_borne_risk'
        ]
        assert list(targets.columns) == expected_targets
        
        # Check data types
        assert features['region_id'].dtype == 'int64'
        assert all(targets.dtypes == 'int64')
    
    def test_reproducibility(self):
        """Test that data generation is reproducible."""
        config = HealthDataConfig(n_samples=20, seed=42)
        
        generator1 = HealthDataGenerator(config)
        features1, targets1 = generator1.generate_dataset()
        
        generator2 = HealthDataGenerator(config)
        features2, targets2 = generator2.generate_dataset()
        
        # Should be identical with same seed
        pd.testing.assert_frame_equal(features1, features2)
        pd.testing.assert_frame_equal(targets1, targets2)


class TestBaselineModels:
    """Test baseline models."""
    
    def test_model_initialization(self):
        """Test model initialization."""
        models = BaselineModels()
        assert len(models.models) == 3
        assert 'logistic_regression' in models.models
        assert 'random_forest' in models.models
        assert 'gradient_boosting' in models.models
    
    def test_model_training(self):
        """Test model training."""
        # Generate test data
        config = HealthDataConfig(n_samples=100, seed=42)
        generator = HealthDataGenerator(config)
        features, targets = generator.generate_dataset()
        
        feature_cols = [col for col in features.columns if col != 'region_id']
        X = features[feature_cols].values
        y = targets.values
        
        # Train models
        models = BaselineModels()
        trained_models = models.train(X, y)
        
        assert len(trained_models) == 3
        assert all(model is not None for model in trained_models.values())
    
    def test_model_predictions(self):
        """Test model predictions."""
        # Generate test data
        config = HealthDataConfig(n_samples=100, seed=42)
        generator = HealthDataGenerator(config)
        features, targets = generator.generate_dataset()
        
        feature_cols = [col for col in features.columns if col != 'region_id']
        X = features[feature_cols].values
        y = targets.values
        
        # Split data
        from sklearn.model_selection import train_test_split
        X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
        
        # Train and predict
        models = BaselineModels()
        models.train(X_train, y_train)
        predictions = models.predict(X_test)
        
        assert len(predictions) == 3
        for name, preds in predictions.items():
            assert preds.shape == y_test.shape
            assert preds.dtype == y_test.dtype


class TestAdvancedHealthModel:
    """Test the advanced health model."""
    
    def test_model_initialization(self):
        """Test model initialization."""
        model = AdvancedHealthModel(input_dim=10)
        assert model.input_dim == 10
        assert model.device in ['cpu', 'cuda', 'mps']
        assert model.model is not None
    
    def test_model_training(self):
        """Test model training."""
        # Generate test data
        config = HealthDataConfig(n_samples=100, seed=42)
        generator = HealthDataGenerator(config)
        features, targets = generator.generate_dataset()
        
        feature_cols = [col for col in features.columns if col != 'region_id']
        X = features[feature_cols].values
        y = targets.values
        
        # Train model
        model = AdvancedHealthModel(input_dim=X.shape[1])
        losses = model.train(X, y, epochs=5, batch_size=16)
        
        assert len(losses) == 5
        assert all(isinstance(loss, float) for loss in losses)
        assert losses[-1] < losses[0]  # Loss should decrease
    
    def test_model_predictions(self):
        """Test model predictions."""
        # Generate test data
        config = HealthDataConfig(n_samples=100, seed=42)
        generator = HealthDataGenerator(config)
        features, targets = generator.generate_dataset()
        
        feature_cols = [col for col in features.columns if col != 'region_id']
        X = features[feature_cols].values
        y = targets.values
        
        # Train model
        model = AdvancedHealthModel(input_dim=X.shape[1])
        model.train(X, y, epochs=5, batch_size=16)
        
        # Make predictions
        predictions = model.predict(X[:10])
        probabilities = model.predict_proba(X[:10])
        
        assert predictions.shape == (10, 4)
        assert probabilities.shape == (10, 4)
        assert predictions.dtype == np.int64
        assert probabilities.dtype == np.float32
        assert np.all((probabilities >= 0) & (probabilities <= 1))


class TestModelEvaluator:
    """Test the model evaluator."""
    
    def test_evaluator_initialization(self):
        """Test evaluator initialization."""
        risk_labels = ['respiratory_risk', 'waterborne_risk']
        evaluator = ModelEvaluator(risk_labels)
        assert evaluator.risk_labels == risk_labels
    
    def test_model_evaluation(self):
        """Test model evaluation."""
        risk_labels = ['respiratory_risk', 'waterborne_risk']
        evaluator = ModelEvaluator(risk_labels)
        
        # Create dummy data
        y_true = np.array([[1, 0], [0, 1], [1, 1], [0, 0]])
        y_pred = np.array([[1, 0], [0, 1], [1, 0], [0, 0]])
        
        result = evaluator.evaluate_model(y_true, y_pred, "test_model")
        
        assert result['model_name'] == "test_model"
        assert 'accuracy' in result
        assert 'classification_report' in result
        assert all(f'{risk}_precision' in result for risk in risk_labels)
        assert all(f'{risk}_recall' in result for risk in risk_labels)
        assert all(f'{risk}_f1' in result for risk in risk_labels)
    
    def test_leaderboard_creation(self):
        """Test leaderboard creation."""
        risk_labels = ['respiratory_risk', 'waterborne_risk']
        evaluator = ModelEvaluator(risk_labels)
        
        # Create dummy results
        results = [
            {
                'model_name': 'model1',
                'accuracy': 0.8,
                'respiratory_risk_f1': 0.7,
                'waterborne_risk_f1': 0.9
            },
            {
                'model_name': 'model2',
                'accuracy': 0.9,
                'respiratory_risk_f1': 0.8,
                'waterborne_risk_f1': 0.8
            }
        ]
        
        leaderboard = evaluator.create_leaderboard(results)
        
        assert isinstance(leaderboard, pd.DataFrame)
        assert len(leaderboard) == 2
        assert 'Model' in leaderboard.columns
        assert 'Accuracy' in leaderboard.columns
        assert leaderboard.iloc[0]['Model'] == 'model2'  # Should be sorted by accuracy


class TestIntegration:
    """Integration tests."""
    
    def test_end_to_end_pipeline(self):
        """Test the complete pipeline."""
        # Load data
        features, targets = load_synthetic_data(HealthDataConfig(n_samples=50, seed=42))
        
        # Prepare data
        feature_cols = [col for col in features.columns if col != 'region_id']
        X = features[feature_cols].values
        y = targets.values
        
        # Split data
        from sklearn.model_selection import train_test_split
        X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
        
        # Train baseline models
        baseline_models = BaselineModels()
        baseline_models.train(X_train, y_train)
        baseline_predictions = baseline_models.predict(X_test)
        
        # Train advanced model
        advanced_model = AdvancedHealthModel(input_dim=X.shape[1])
        advanced_model.train(X_train, y_train, epochs=5, batch_size=16)
        advanced_predictions = advanced_model.predict(X_test)
        
        # Evaluate models
        evaluator = ModelEvaluator(targets.columns.tolist())
        
        results = []
        for name, preds in baseline_predictions.items():
            result = evaluator.evaluate_model(y_test, preds, name)
            results.append(result)
        
        advanced_result = evaluator.evaluate_model(y_test, advanced_predictions, "neural_network")
        results.append(advanced_result)
        
        # Create leaderboard
        leaderboard = evaluator.create_leaderboard(results)
        
        # Verify results
        assert len(leaderboard) == 4  # 3 baseline + 1 advanced
        assert all(0 <= acc <= 1 for acc in leaderboard['Accuracy'])
        assert leaderboard['Model'].nunique() == 4


if __name__ == "__main__":
    pytest.main([__file__])
