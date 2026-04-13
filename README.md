# Public Health Monitoring System

A comprehensive machine learning system for predicting health risks based on environmental and demographic factors. This system demonstrates multi-label classification for respiratory, waterborne, chronic, and vector-borne disease risks.

## Overview

This project implements a modern, production-ready public health monitoring system that combines environmental data (air quality, water contamination, temperature, humidity) with demographic factors (population density, elderly ratio, income level) and healthcare access metrics to predict multiple types of health risks.

### Key Features

- **Multi-label Classification**: Predicts multiple health risk types simultaneously
- **Environmental Factors**: Air quality, water contamination, temperature, humidity, pollution
- **Demographic Factors**: Population density, elderly ratio, income level
- **Healthcare Access**: Healthcare accessibility scores
- **Modern ML Stack**: PyTorch neural networks + scikit-learn baselines
- **Interactive Visualization**: Streamlit dashboard with maps and charts
- **Comprehensive Evaluation**: Multiple metrics and model comparison

## Project Structure

```
├── src/                    # Source code
│   ├── __init__.py
│   ├── data.py            # Data generation and processing
│   ├── models.py          # ML models and evaluation
│   └── visualization.py   # Plotting and visualization utilities
├── scripts/               # Training and evaluation scripts
│   └── train.py          # Main training pipeline
├── demo/                  # Interactive demo
│   └── app.py            # Streamlit application
├── configs/               # Configuration files
│   └── config.yaml       # Main configuration
├── data/                  # Data directory
│   ├── raw/              # Raw data
│   ├── processed/        # Processed data
│   └── external/         # External data sources
├── assets/                # Generated visualizations and results
├── tests/                 # Unit tests
├── notebooks/             # Jupyter notebooks for exploration
├── requirements.txt       # Python dependencies
├── DISCLAIMER.md         # Important disclaimers
└── README.md             # This file
```

## Quick Start

### 1. Installation

```bash
# Clone the repository
git clone https://github.com/kryptologyst/Public-Health-Monitoring-System.git
cd Public-Health-Monitoring-System

# Create virtual environment
python -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate

# Install dependencies
pip install -r requirements.txt
```

### 2. Training Models

```bash
# Run the training pipeline
python scripts/train.py
```

This will:
- Generate synthetic health data
- Train baseline models (Logistic Regression, Random Forest, Gradient Boosting)
- Train an advanced neural network
- Evaluate all models and create a leaderboard
- Generate visualizations and save them to `assets/`

### 3. Interactive Demo

```bash
# Launch the Streamlit demo
streamlit run demo/app.py
```

The demo includes:
- **Overview**: System metrics and risk distribution
- **Data Explorer**: Interactive feature analysis
- **Model Predictions**: Real-time risk prediction with sliders
- **Risk Map**: Geographic visualization of health risks
- **About**: Project information and disclaimers

## Data Schema

### Input Features

| Feature | Description | Range/Type |
|---------|-------------|------------|
| `air_quality_index` | Air Quality Index (AQI) | 50-300 |
| `water_contamination_index` | Water contamination level | 0.0-1.0 |
| `population_density` | People per km² | 500-8000 |
| `elderly_ratio` | Proportion of elderly population | 0.0-0.3 |
| `healthcare_access_score` | Healthcare accessibility | 0.0-1.0 |
| `temperature` | Temperature in Celsius | 0-40°C |
| `humidity` | Humidity percentage | 20-100% |
| `pollution_index` | General pollution index | 0-100 |
| `income_level` | Income level indicator | 0.0-1.0 |
| `region_id` | Geographic region identifier | Integer |

### Target Variables (Health Risks)

| Risk Type | Description | Trigger Conditions |
|-----------|-------------|-------------------|
| `respiratory_risk` | Respiratory disease risk | High AQI + elderly + dense population + pollution |
| `waterborne_risk` | Waterborne disease risk | Contaminated water + low healthcare + high humidity |
| `chronic_risk` | Chronic disease risk | High elderly + low healthcare + low income |
| `vector_borne_risk` | Vector-borne disease risk | High temperature + humidity + population density |

## Models

### Baseline Models

1. **Logistic Regression**: Linear baseline with regularization
2. **Random Forest**: Ensemble of decision trees
3. **Gradient Boosting**: Sequential boosting algorithm

### Advanced Model

**Neural Network (PyTorch)**:
- Architecture: Input → [64, 32] → Output (4 risks)
- Activation: ReLU with Dropout (0.2)
- Output: Sigmoid for multi-label classification
- Optimizer: Adam (lr=0.001)
- Loss: Binary Cross-Entropy

## Evaluation Metrics

### Overall Metrics
- **Accuracy**: Overall classification accuracy
- **Precision**: Per-class precision scores
- **Recall**: Per-class recall scores
- **F1-Score**: Per-class F1 scores

### Health-Specific Metrics
- **Risk Detection Rate**: Ability to identify high-risk areas
- **False Positive Rate**: Minimizing unnecessary alerts
- **Geographic Coverage**: Risk assessment across regions

## Configuration

The system is configured via `configs/config.yaml`:

```yaml
data:
  n_samples: 2000
  n_regions: 50
  seed: 42

model:
  hidden_dims: [64, 32]
  dropout_rate: 0.2
  learning_rate: 0.001
  epochs: 100
  batch_size: 32
```

## Usage Examples

### Basic Training

```python
from src.data import load_synthetic_data
from src.models import AdvancedHealthModel

# Load data
features, targets = load_synthetic_data()

# Train model
model = AdvancedHealthModel(input_dim=features.shape[1])
model.train(X_train, y_train, epochs=50)

# Make predictions
predictions = model.predict(X_test)
```

### Interactive Prediction

```python
# Use the Streamlit demo for interactive predictions
# Adjust sliders to see how environmental factors affect health risks
```

## Visualization

The system generates several types of visualizations:

1. **Feature Distributions**: Histograms of input features
2. **Correlation Matrix**: Feature-risk correlations
3. **Model Performance**: Comparison of different models
4. **Interactive Dashboard**: Plotly-based interactive plots
5. **Risk Map**: Geographic visualization with Folium

All visualizations are saved to the `assets/` directory.

## Development

### Code Quality

The project uses modern Python development practices:

- **Type Hints**: Full type annotations
- **Documentation**: Google-style docstrings
- **Formatting**: Black code formatting
- **Linting**: Ruff for code quality
- **Testing**: pytest for unit tests

### Running Tests

```bash
# Run tests
pytest tests/

# Run with coverage
pytest --cov=src tests/
```

### Code Formatting

```bash
# Format code
black src/ scripts/ demo/

# Lint code
ruff check src/ scripts/ demo/
```

## Known Limitations

1. **Synthetic Data**: Uses generated data for demonstration
2. **No Real-World Validation**: Not validated on real health data
3. **Limited Features**: Could be extended with more environmental factors
4. **Geographic Scope**: Synthetic coordinates, not real geographic data

## Future Enhancements

- Integration with real environmental data APIs
- Time series modeling for temporal patterns
- Uncertainty quantification
- Real-time monitoring capabilities
- Integration with healthcare systems

## Contributing

Contributions are welcome! Please:

1. Fork the repository
2. Create a feature branch
3. Make your changes
4. Add tests if applicable
5. Submit a pull request

## License

This project is provided for educational and research purposes. See `DISCLAIMER.md` for important limitations and intended use.

## Contact

- **Author**: kryptologyst
- **GitHub**: https://github.com/kryptologyst

## Acknowledgments

This project is part of the Environmental & Social Applications series, focusing on public health monitoring and disease risk prediction using machine learning techniques.

---

**Important**: This is a research demonstration system. See `DISCLAIMER.md` for important limitations and regulatory considerations before any real-world use.
# Public-Health-Monitoring-System
