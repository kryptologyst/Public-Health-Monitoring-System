"""Data generation and processing for public health monitoring."""

import numpy as np
import pandas as pd
from typing import Dict, List, Tuple, Optional
from dataclasses import dataclass
import logging

logger = logging.getLogger(__name__)


@dataclass
class HealthDataConfig:
    """Configuration for health data generation."""
    
    n_samples: int = 1000
    n_regions: int = 50
    seed: int = 42
    air_quality_mean: float = 120.0
    air_quality_std: float = 40.0
    water_contamination_mean: float = 0.3
    water_contamination_std: float = 0.2
    population_density_mean: float = 3000.0
    population_density_std: float = 1000.0
    elderly_ratio_mean: float = 0.12
    elderly_ratio_std: float = 0.05


class HealthDataGenerator:
    """Generates synthetic public health monitoring data."""
    
    def __init__(self, config: HealthDataConfig):
        """Initialize the data generator.
        
        Args:
            config: Configuration for data generation
        """
        self.config = config
        self._set_seed()
        
    def _set_seed(self) -> None:
        """Set random seeds for reproducibility."""
        np.random.seed(self.config.seed)
        
    def generate_features(self) -> pd.DataFrame:
        """Generate synthetic health and environmental features.
        
        Returns:
            DataFrame with health and environmental features
        """
        logger.info(f"Generating {self.config.n_samples} samples")
        
        # Generate base features
        air_quality_index = np.random.normal(
            self.config.air_quality_mean, 
            self.config.air_quality_std, 
            self.config.n_samples
        )
        
        water_contamination_index = np.random.normal(
            self.config.water_contamination_mean,
            self.config.water_contamination_std,
            self.config.n_samples
        )
        
        population_density = np.random.normal(
            self.config.population_density_mean,
            self.config.population_density_std,
            self.config.n_samples
        )
        
        elderly_ratio = np.random.normal(
            self.config.elderly_ratio_mean,
            self.config.elderly_ratio_std,
            self.config.n_samples
        )
        
        healthcare_access_score = np.random.uniform(0, 1, self.config.n_samples)
        
        # Additional features for more realistic modeling
        temperature = np.random.normal(20, 10, self.config.n_samples)  # Celsius
        humidity = np.random.uniform(30, 90, self.config.n_samples)  # Percentage
        pollution_index = np.random.normal(50, 20, self.config.n_samples)
        income_level = np.random.uniform(0, 1, self.config.n_samples)
        
        # Create DataFrame
        features = pd.DataFrame({
            'air_quality_index': air_quality_index,
            'water_contamination_index': water_contamination_index,
            'population_density': population_density,
            'elderly_ratio': elderly_ratio,
            'healthcare_access_score': healthcare_access_score,
            'temperature': temperature,
            'humidity': humidity,
            'pollution_index': pollution_index,
            'income_level': income_level
        })
        
        # Add region IDs
        features['region_id'] = np.random.randint(0, self.config.n_regions, self.config.n_samples)
        
        return features
    
    def generate_targets(self, features: pd.DataFrame) -> pd.DataFrame:
        """Generate health risk targets based on features.
        
        Args:
            features: Input features DataFrame
            
        Returns:
            DataFrame with health risk targets
        """
        logger.info("Generating health risk targets")
        
        # Respiratory risk (high AQI + elderly + dense pop + pollution)
        resp_risk = (
            (features['air_quality_index'] > 150) & 
            (features['elderly_ratio'] > 0.1) & 
            (features['population_density'] > 3500) &
            (features['pollution_index'] > 60)
        ).astype(int)
        
        # Waterborne disease risk (contaminated water + low healthcare + high humidity)
        water_risk = (
            (features['water_contamination_index'] > 0.4) & 
            (features['healthcare_access_score'] < 0.5) &
            (features['humidity'] > 70)
        ).astype(int)
        
        # Chronic disease risk (high elderly + low access + low income)
        chronic_risk = (
            (features['elderly_ratio'] > 0.15) & 
            (features['healthcare_access_score'] < 0.4) &
            (features['income_level'] < 0.3)
        ).astype(int)
        
        # Vector-borne disease risk (temperature + humidity + population density)
        vector_risk = (
            (features['temperature'] > 25) &
            (features['humidity'] > 60) &
            (features['population_density'] > 2000)
        ).astype(int)
        
        targets = pd.DataFrame({
            'respiratory_risk': resp_risk,
            'waterborne_risk': water_risk,
            'chronic_risk': chronic_risk,
            'vector_borne_risk': vector_risk
        })
        
        return targets
    
    def generate_dataset(self) -> Tuple[pd.DataFrame, pd.DataFrame]:
        """Generate complete dataset with features and targets.
        
        Returns:
            Tuple of (features, targets) DataFrames
        """
        features = self.generate_features()
        targets = self.generate_targets(features)
        
        logger.info(f"Generated dataset with {len(features)} samples and {len(features.columns)} features")
        logger.info(f"Target distribution: {targets.sum().to_dict()}")
        
        return features, targets


def load_synthetic_data(config: Optional[HealthDataConfig] = None) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """Load synthetic public health data.
    
    Args:
        config: Optional configuration for data generation
        
    Returns:
        Tuple of (features, targets) DataFrames
    """
    if config is None:
        config = HealthDataConfig()
        
    generator = HealthDataGenerator(config)
    return generator.generate_dataset()
