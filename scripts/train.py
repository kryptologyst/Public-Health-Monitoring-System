"""Main training script for public health monitoring system."""

import os
import sys
import logging
import numpy as np
import pandas as pd
from pathlib import Path
from typing import Dict, List, Tuple, Any

# Add src to path
current_dir = Path(__file__).parent.parent
sys.path.insert(0, str(current_dir / "src"))

from data import load_synthetic_data, HealthDataConfig
from models import BaselineModels, AdvancedHealthModel, ModelEvaluator
from visualization import HealthVisualizer

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)


def main():
    """Main training pipeline."""
    logger.info("Starting Public Health Monitoring System Training")
    
    # Create directories
    os.makedirs("assets", exist_ok=True)
    os.makedirs("data/processed", exist_ok=True)
    
    # Configuration
    config = HealthDataConfig(n_samples=2000, n_regions=50)
    risk_labels = ['respiratory_risk', 'waterborne_risk', 'chronic_risk', 'vector_borne_risk']
    
    # Load data
    logger.info("Loading synthetic health data")
    features, targets = load_synthetic_data(config)
    
    # Save processed data
    features.to_csv("data/processed/features.csv", index=False)
    targets.to_csv("data/processed/targets.csv", index=False)
    logger.info("Data saved to data/processed/")
    
    # Prepare features and targets for modeling
    feature_cols = [col for col in features.columns if col != 'region_id']
    X = features[feature_cols].values
    y = targets.values
    
    # Train-test split
    from sklearn.model_selection import train_test_split
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )
    
    logger.info(f"Training set: {X_train.shape}, Test set: {X_test.shape}")
    
    # Initialize models and evaluator
    baseline_models = BaselineModels()
    advanced_model = AdvancedHealthModel(input_dim=X.shape[1])
    evaluator = ModelEvaluator(risk_labels)
    visualizer = HealthVisualizer(risk_labels)
    
    # Train baseline models
    logger.info("Training baseline models")
    baseline_models.train(X_train, y_train)
    
    # Train advanced model
    logger.info("Training advanced neural network")
    losses = advanced_model.train(X_train, y_train, epochs=50, batch_size=32)
    
    # Make predictions
    logger.info("Making predictions")
    baseline_predictions = baseline_models.predict(X_test)
    advanced_predictions = advanced_model.predict(X_test)
    
    # Evaluate models
    logger.info("Evaluating models")
    results = []
    
    # Evaluate baseline models
    for name, preds in baseline_predictions.items():
        result = evaluator.evaluate_model(y_test, preds, name)
        results.append(result)
        logger.info(f"{name} Accuracy: {result['accuracy']:.4f}")
    
    # Evaluate advanced model
    advanced_result = evaluator.evaluate_model(y_test, advanced_predictions, "neural_network")
    results.append(advanced_result)
    logger.info(f"Neural Network Accuracy: {advanced_result['accuracy']:.4f}")
    
    # Create leaderboard
    leaderboard = evaluator.create_leaderboard(results)
    logger.info("\nModel Leaderboard:")
    logger.info(leaderboard.to_string(index=False))
    
    # Save leaderboard
    leaderboard.to_csv("assets/model_leaderboard.csv", index=False)
    
    # Generate visualizations
    logger.info("Generating visualizations")
    visualizer.save_visualizations(features, targets, leaderboard, "assets")
    
    # Print sample predictions
    logger.info("\nSample Predictions (First 5 test samples):")
    sample_features = X_test[:5]
    sample_targets = y_test[:5]
    sample_predictions = advanced_model.predict(sample_features)
    
    for i in range(5):
        logger.info(f"\nSample {i+1}:")
        for j, risk_type in enumerate(risk_labels):
            actual = "Risk" if sample_targets[i][j] else "Safe"
            predicted = "Risk" if sample_predictions[i][j] else "Safe"
            logger.info(f"  {risk_type}: Predicted={predicted}, Actual={actual}")
    
    logger.info("\nTraining completed successfully!")
    logger.info("Check the 'assets' directory for visualizations and results")


if __name__ == "__main__":
    main()
