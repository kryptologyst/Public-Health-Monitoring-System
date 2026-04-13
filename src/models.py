"""Models for public health risk prediction."""

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.multioutput import MultiOutputClassifier
from sklearn.metrics import accuracy_score, classification_report, roc_auc_score
from sklearn.model_selection import train_test_split
from typing import Dict, List, Tuple, Optional, Any
import logging

logger = logging.getLogger(__name__)


class HealthRiskPredictor(nn.Module):
    """PyTorch neural network for multi-label health risk prediction."""
    
    def __init__(self, input_dim: int, hidden_dims: List[int] = [64, 32], output_dim: int = 4):
        """Initialize the neural network.
        
        Args:
            input_dim: Number of input features
            hidden_dims: List of hidden layer dimensions
            output_dim: Number of output classes (health risks)
        """
        super().__init__()
        
        layers = []
        prev_dim = input_dim
        
        for hidden_dim in hidden_dims:
            layers.extend([
                nn.Linear(prev_dim, hidden_dim),
                nn.ReLU(),
                nn.Dropout(0.2)
            ])
            prev_dim = hidden_dim
            
        layers.append(nn.Linear(prev_dim, output_dim))
        layers.append(nn.Sigmoid())
        
        self.network = nn.Sequential(*layers)
        
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Forward pass through the network.
        
        Args:
            x: Input tensor
            
        Returns:
            Output tensor with health risk predictions
        """
        return self.network(x)


class BaselineModels:
    """Collection of baseline models for health risk prediction."""
    
    def __init__(self):
        """Initialize baseline models."""
        self.models = {
            'logistic_regression': MultiOutputClassifier(LogisticRegression(random_state=42, max_iter=1000)),
            'random_forest': MultiOutputClassifier(RandomForestClassifier(n_estimators=100, random_state=42)),
            'gradient_boosting': MultiOutputClassifier(GradientBoostingClassifier(n_estimators=100, random_state=42))
        }
        self.trained_models = {}
        
    def train(self, X_train: np.ndarray, y_train: np.ndarray) -> Dict[str, Any]:
        """Train all baseline models.
        
        Args:
            X_train: Training features
            y_train: Training targets
            
        Returns:
            Dictionary of trained models
        """
        logger.info("Training baseline models")
        
        for name, model in self.models.items():
            logger.info(f"Training {name}")
            model.fit(X_train, y_train)
            self.trained_models[name] = model
            
        return self.trained_models
    
    def predict(self, X_test: np.ndarray) -> Dict[str, np.ndarray]:
        """Make predictions with all trained models.
        
        Args:
            X_test: Test features
            
        Returns:
            Dictionary of predictions for each model
        """
        predictions = {}
        
        for name, model in self.trained_models.items():
            predictions[name] = model.predict(X_test)
            
        return predictions
    
    def predict_proba(self, X_test: np.ndarray) -> Dict[str, np.ndarray]:
        """Get prediction probabilities for all models.
        
        Args:
            X_test: Test features
            
        Returns:
            Dictionary of prediction probabilities for each model
        """
        probabilities = {}
        
        for name, model in self.trained_models.items():
            if hasattr(model, 'predict_proba'):
                probabilities[name] = model.predict_proba(X_test)
            else:
                # For models without predict_proba, use decision_function
                probabilities[name] = model.decision_function(X_test)
                
        return probabilities


class AdvancedHealthModel:
    """Advanced health risk prediction model using PyTorch."""
    
    def __init__(self, input_dim: int, device: Optional[str] = None):
        """Initialize the advanced model.
        
        Args:
            input_dim: Number of input features
            device: Device to run the model on (cuda, mps, cpu)
        """
        self.input_dim = input_dim
        self.device = device or self._get_device()
        self.model = HealthRiskPredictor(input_dim).to(self.device)
        self.optimizer = torch.optim.Adam(self.model.parameters(), lr=0.001)
        self.criterion = nn.BCELoss()
        
    def _get_device(self) -> str:
        """Get the best available device."""
        if torch.cuda.is_available():
            return 'cuda'
        elif torch.backends.mps.is_available():
            return 'mps'
        else:
            return 'cpu'
    
    def train(self, X_train: np.ndarray, y_train: np.ndarray, 
              epochs: int = 100, batch_size: int = 32) -> List[float]:
        """Train the neural network.
        
        Args:
            X_train: Training features
            y_train: Training targets
            epochs: Number of training epochs
            batch_size: Batch size for training
            
        Returns:
            List of training losses
        """
        logger.info(f"Training advanced model on {self.device}")
        
        # Convert to tensors
        X_tensor = torch.FloatTensor(X_train).to(self.device)
        y_tensor = torch.FloatTensor(y_train).to(self.device)
        
        losses = []
        self.model.train()
        
        for epoch in range(epochs):
            epoch_loss = 0
            num_batches = 0
            
            # Mini-batch training
            for i in range(0, len(X_tensor), batch_size):
                batch_X = X_tensor[i:i+batch_size]
                batch_y = y_tensor[i:i+batch_size]
                
                self.optimizer.zero_grad()
                outputs = self.model(batch_X)
                loss = self.criterion(outputs, batch_y)
                loss.backward()
                self.optimizer.step()
                
                epoch_loss += loss.item()
                num_batches += 1
            
            avg_loss = epoch_loss / num_batches
            losses.append(avg_loss)
            
            if epoch % 20 == 0:
                logger.info(f"Epoch {epoch}, Loss: {avg_loss:.4f}")
        
        return losses
    
    def predict(self, X_test: np.ndarray) -> np.ndarray:
        """Make predictions.
        
        Args:
            X_test: Test features
            
        Returns:
            Binary predictions
        """
        self.model.eval()
        with torch.no_grad():
            X_tensor = torch.FloatTensor(X_test).to(self.device)
            probabilities = self.model(X_tensor)
            predictions = (probabilities > 0.5).float().cpu().numpy()
            
        return predictions
    
    def predict_proba(self, X_test: np.ndarray) -> np.ndarray:
        """Get prediction probabilities.
        
        Args:
            X_test: Test features
            
        Returns:
            Prediction probabilities
        """
        self.model.eval()
        with torch.no_grad():
            X_tensor = torch.FloatTensor(X_test).to(self.device)
            probabilities = self.model(X_tensor).cpu().numpy()
            
        return probabilities


class ModelEvaluator:
    """Evaluates models and generates performance metrics."""
    
    def __init__(self, risk_labels: List[str]):
        """Initialize the evaluator.
        
        Args:
            risk_labels: List of health risk type labels
        """
        self.risk_labels = risk_labels
        
    def evaluate_model(self, y_true: np.ndarray, y_pred: np.ndarray, 
                      model_name: str) -> Dict[str, Any]:
        """Evaluate a single model.
        
        Args:
            y_true: True labels
            y_pred: Predicted labels
            model_name: Name of the model
            
        Returns:
            Dictionary of evaluation metrics
        """
        metrics = {
            'model_name': model_name,
            'accuracy': accuracy_score(y_true, y_pred),
            'classification_report': classification_report(
                y_true, y_pred, target_names=self.risk_labels, output_dict=True
            )
        }
        
        # Calculate per-class metrics
        for i, risk_type in enumerate(self.risk_labels):
            metrics[f'{risk_type}_precision'] = metrics['classification_report'][risk_type]['precision']
            metrics[f'{risk_type}_recall'] = metrics['classification_report'][risk_type]['recall']
            metrics[f'{risk_type}_f1'] = metrics['classification_report'][risk_type]['f1-score']
        
        return metrics
    
    def create_leaderboard(self, results: List[Dict[str, Any]]) -> pd.DataFrame:
        """Create a model leaderboard.
        
        Args:
            results: List of evaluation results
            
        Returns:
            DataFrame with model performance comparison
        """
        leaderboard_data = []
        
        for result in results:
            row = {
                'Model': result['model_name'],
                'Accuracy': result['accuracy']
            }
            
            # Add per-class F1 scores
            for risk_type in self.risk_labels:
                row[f'{risk_type}_F1'] = result[f'{risk_type}_f1']
            
            leaderboard_data.append(row)
        
        leaderboard = pd.DataFrame(leaderboard_data)
        leaderboard = leaderboard.sort_values('Accuracy', ascending=False)
        
        return leaderboard
