"""Streamlit demo for Public Health Monitoring System."""

import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import folium
from folium import plugins
import sys
from pathlib import Path

# Add src to path
sys.path.append(str(Path(__file__).parent.parent / "src"))

from src.data import load_synthetic_data, HealthDataConfig
from src.models import BaselineModels, AdvancedHealthModel
from src.visualization import HealthVisualizer

# Page configuration
st.set_page_config(
    page_title="Public Health Monitoring System",
    page_icon="🏥",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS
st.markdown("""
<style>
    .main-header {
        font-size: 2.5rem;
        color: #1f77b4;
        text-align: center;
        margin-bottom: 2rem;
    }
    .metric-card {
        background-color: #f0f2f6;
        padding: 1rem;
        border-radius: 0.5rem;
        border-left: 4px solid #1f77b4;
    }
    .risk-high {
        color: #d62728;
        font-weight: bold;
    }
    .risk-medium {
        color: #ff7f0e;
        font-weight: bold;
    }
    .risk-low {
        color: #2ca02c;
        font-weight: bold;
    }
</style>
""", unsafe_allow_html=True)

# Initialize session state
if 'data_loaded' not in st.session_state:
    st.session_state.data_loaded = False
if 'model_trained' not in st.session_state:
    st.session_state.model_trained = False

@st.cache_data
def load_data():
    """Load and cache the health data."""
    config = HealthDataConfig(n_samples=1000, n_regions=25)
    features, targets = load_synthetic_data(config)
    return features, targets

@st.cache_resource
def train_model(features, targets):
    """Train and cache the model."""
    feature_cols = [col for col in features.columns if col != 'region_id']
    X = features[feature_cols].values
    y = targets.values
    
    # Simple train-test split for demo
    from sklearn.model_selection import train_test_split
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )
    
    # Train advanced model
    model = AdvancedHealthModel(input_dim=X.shape[1])
    model.train(X_train, y_train, epochs=30, batch_size=32)
    
    return model, X_test, y_test

def main():
    """Main Streamlit application."""
    
    # Header
    st.markdown('<h1 class="main-header">🏥 Public Health Monitoring System</h1>', 
                unsafe_allow_html=True)
    
    st.markdown("""
    A comprehensive system for predicting health risks based on environmental and demographic factors.
    This demo showcases multi-label classification for respiratory, waterborne, chronic, and vector-borne disease risks.
    """)
    
    # Sidebar
    st.sidebar.title("Navigation")
    page = st.sidebar.selectbox(
        "Choose a page",
        ["Overview", "Data Explorer", "Model Predictions", "Risk Map", "About"]
    )
    
    # Load data
    if not st.session_state.data_loaded:
        with st.spinner("Loading health data..."):
            features, targets = load_data()
            st.session_state.features = features
            st.session_state.targets = targets
            st.session_state.data_loaded = True
    
    features = st.session_state.features
    targets = st.session_state.targets
    
    if page == "Overview":
        show_overview(features, targets)
    elif page == "Data Explorer":
        show_data_explorer(features, targets)
    elif page == "Model Predictions":
        show_model_predictions(features, targets)
    elif page == "Risk Map":
        show_risk_map(features, targets)
    elif page == "About":
        show_about()

def show_overview(features, targets):
    """Show overview dashboard."""
    st.header("📊 System Overview")
    
    # Key metrics
    col1, col2, col3, col4 = st.columns(4)
    
    with col1:
        st.metric("Total Samples", len(features))
    
    with col2:
        st.metric("Number of Regions", features['region_id'].nunique())
    
    with col3:
        st.metric("Features", len(features.columns) - 1)  # Exclude region_id
    
    with col4:
        total_risks = targets.sum().sum()
        st.metric("Total Risk Cases", total_risks)
    
    # Risk distribution
    st.subheader("Risk Distribution")
    
    risk_counts = targets.sum()
    fig = px.bar(
        x=risk_counts.index,
        y=risk_counts.values,
        title="Health Risk Distribution",
        labels={'x': 'Risk Type', 'y': 'Number of Cases'},
        color=risk_counts.values,
        color_continuous_scale='Reds'
    )
    fig.update_layout(showlegend=False)
    st.plotly_chart(fig, use_container_width=True)
    
    # Feature correlations
    st.subheader("Feature Correlations")
    
    # Combine features and targets for correlation
    data = pd.concat([features, targets], axis=1)
    numeric_cols = data.select_dtypes(include=[np.number]).columns
    correlation_matrix = data[numeric_cols].corr()
    
    fig = px.imshow(
        correlation_matrix,
        title="Feature-Risk Correlation Matrix",
        color_continuous_scale='RdBu',
        aspect='auto'
    )
    st.plotly_chart(fig, use_container_width=True)

def show_data_explorer(features, targets):
    """Show data exploration interface."""
    st.header("🔍 Data Explorer")
    
    # Feature selection
    feature_cols = [col for col in features.columns if col != 'region_id']
    selected_features = st.multiselect(
        "Select features to explore",
        feature_cols,
        default=feature_cols[:4]
    )
    
    if selected_features:
        # Feature distributions
        st.subheader("Feature Distributions")
        
        fig = make_subplots(
            rows=2, cols=2,
            subplot_titles=selected_features[:4]
        )
        
        for i, feature in enumerate(selected_features[:4]):
            row = (i // 2) + 1
            col = (i % 2) + 1
            
            fig.add_trace(
                go.Histogram(x=features[feature], name=feature),
                row=row, col=col
            )
        
        fig.update_layout(height=600, showlegend=False)
        st.plotly_chart(fig, use_container_width=True)
        
        # Feature statistics
        st.subheader("Feature Statistics")
        st.dataframe(features[selected_features].describe())
        
        # Risk analysis
        st.subheader("Risk Analysis")
        
        # Risk by feature ranges
        feature_to_analyze = st.selectbox("Analyze risk by feature", selected_features)
        
        if feature_to_analyze:
            # Create bins
            bins = np.linspace(features[feature_to_analyze].min(), 
                            features[feature_to_analyze].max(), 10)
            features['bin'] = pd.cut(features[feature_to_analyze], bins=bins)
            
            # Calculate risk rates by bin
            risk_by_bin = features.groupby('bin')[targets.columns].mean()
            
            fig = go.Figure()
            for risk_type in targets.columns:
                fig.add_trace(go.Scatter(
                    x=[interval.mid for interval in risk_by_bin.index],
                    y=risk_by_bin[risk_type],
                    mode='lines+markers',
                    name=risk_type.replace('_', ' ').title()
                ))
            
            fig.update_layout(
                title=f"Risk Rates by {feature_to_analyze.replace('_', ' ').title()}",
                xaxis_title=feature_to_analyze.replace('_', ' ').title(),
                yaxis_title="Risk Rate"
            )
            st.plotly_chart(fig, use_container_width=True)

def show_model_predictions(features, targets):
    """Show model predictions interface."""
    st.header("🤖 Model Predictions")
    
    # Train model if not already trained
    if not st.session_state.model_trained:
        with st.spinner("Training model..."):
            model, X_test, y_test = train_model(features, targets)
            st.session_state.model = model
            st.session_state.X_test = X_test
            st.session_state.y_test = y_test
            st.session_state.model_trained = True
    
    model = st.session_state.model
    X_test = st.session_state.X_test
    y_test = st.session_state.y_test
    
    # Model performance
    st.subheader("Model Performance")
    
    predictions = model.predict(X_test)
    probabilities = model.predict_proba(X_test)
    
    # Calculate accuracy
    accuracy = np.mean(predictions == y_test)
    st.metric("Overall Accuracy", f"{accuracy:.3f}")
    
    # Per-class performance
    risk_labels = ['respiratory_risk', 'waterborne_risk', 'chronic_risk', 'vector_borne_risk']
    
    col1, col2 = st.columns(2)
    
    with col1:
        st.subheader("Per-Class Accuracy")
        class_accuracies = []
        for i, risk_type in enumerate(risk_labels):
            class_acc = np.mean(predictions[:, i] == y_test[:, i])
            class_accuracies.append(class_acc)
            st.metric(risk_type.replace('_', ' ').title(), f"{class_acc:.3f}")
    
    with col2:
        st.subheader("Risk Distribution (Predictions vs Actual)")
        
        pred_counts = predictions.sum(axis=0)
        actual_counts = y_test.sum(axis=0)
        
        fig = go.Figure()
        fig.add_trace(go.Bar(name='Predicted', x=risk_labels, y=pred_counts))
        fig.add_trace(go.Bar(name='Actual', x=risk_labels, y=actual_counts))
        
        fig.update_layout(
            title="Predicted vs Actual Risk Counts",
            xaxis_title="Risk Type",
            yaxis_title="Count"
        )
        st.plotly_chart(fig, use_container_width=True)
    
    # Interactive prediction
    st.subheader("Interactive Prediction")
    
    st.write("Adjust the sliders to see how different environmental and demographic factors affect health risks:")
    
    col1, col2, col3 = st.columns(3)
    
    with col1:
        air_quality = st.slider("Air Quality Index", 50, 300, 120)
        water_contamination = st.slider("Water Contamination", 0.0, 1.0, 0.3)
        population_density = st.slider("Population Density", 500, 8000, 3000)
    
    with col2:
        elderly_ratio = st.slider("Elderly Ratio", 0.0, 0.3, 0.12)
        healthcare_access = st.slider("Healthcare Access", 0.0, 1.0, 0.5)
        temperature = st.slider("Temperature (°C)", 0, 40, 20)
    
    with col3:
        humidity = st.slider("Humidity (%)", 20, 100, 60)
        pollution_index = st.slider("Pollution Index", 0, 100, 50)
        income_level = st.slider("Income Level", 0.0, 1.0, 0.5)
    
    # Make prediction
    input_features = np.array([[
        air_quality, water_contamination, population_density, elderly_ratio,
        healthcare_access, temperature, humidity, pollution_index, income_level
    ]])
    
    prediction_probs = model.predict_proba(input_features)[0]
    predictions_binary = (prediction_probs > 0.5).astype(int)
    
    # Display results
    st.subheader("Predicted Health Risks")
    
    for i, risk_type in enumerate(risk_labels):
        prob = prediction_probs[i]
        risk_level = "High" if prob > 0.7 else "Medium" if prob > 0.4 else "Low"
        
        if risk_level == "High":
            risk_class = "risk-high"
        elif risk_level == "Medium":
            risk_class = "risk-medium"
        else:
            risk_class = "risk-low"
        
        st.markdown(f"""
        <div class="metric-card">
            <h4>{risk_type.replace('_', ' ').title()}</h4>
            <p>Probability: {prob:.3f}</p>
            <p class="{risk_class}">Risk Level: {risk_level}</p>
        </div>
        """, unsafe_allow_html=True)

def show_risk_map(features, targets):
    """Show interactive risk map."""
    st.header("🗺️ Regional Risk Map")
    
    # Create region data
    region_data = []
    for region_id in features['region_id'].unique():
        region_mask = features['region_id'] == region_id
        region_features = features[region_mask]
        region_targets = targets[region_mask]
        
        if len(region_features) > 0:
            # Calculate averages
            avg_data = {
                'region_id': region_id,
                'air_quality': region_features['air_quality_index'].mean(),
                'water_contamination': region_features['water_contamination_index'].mean(),
                'population_density': region_features['population_density'].mean(),
                'respiratory_risk': region_targets['respiratory_risk'].mean(),
                'waterborne_risk': region_targets['waterborne_risk'].mean(),
                'chronic_risk': region_targets['chronic_risk'].mean(),
                'vector_borne_risk': region_targets['vector_borne_risk'].mean()
            }
            region_data.append(avg_data)
    
    region_df = pd.DataFrame(region_data)
    
    # Generate synthetic coordinates
    np.random.seed(42)
    region_df['lat'] = 40.7128 + np.random.normal(0, 0.1, len(region_df))
    region_df['lon'] = -74.0060 + np.random.normal(0, 0.1, len(region_df))
    
    # Risk type selection
    risk_type = st.selectbox(
        "Select risk type to visualize",
        ['respiratory_risk', 'waterborne_risk', 'chronic_risk', 'vector_borne_risk']
    )
    
    # Create map
    m = folium.Map(location=[40.7128, -74.0060], zoom_start=10)
    
    # Add markers
    for _, row in region_df.iterrows():
        risk_value = row[risk_type]
        
        # Color based on risk level
        if risk_value > 0.7:
            color = 'red'
        elif risk_value > 0.4:
            color = 'orange'
        else:
            color = 'green'
        
        # Popup text
        popup_text = f"""
        <b>Region {row['region_id']}</b><br>
        Air Quality: {row['air_quality']:.1f}<br>
        Water Contamination: {row['water_contamination']:.2f}<br>
        Population Density: {row['population_density']:.0f}<br>
        Respiratory Risk: {row['respiratory_risk']:.2f}<br>
        Waterborne Risk: {row['waterborne_risk']:.2f}<br>
        Chronic Risk: {row['chronic_risk']:.2f}<br>
        Vector-borne Risk: {row['vector_borne_risk']:.2f}
        """
        
        folium.Marker(
            [row['lat'], row['lon']],
            popup=folium.Popup(popup_text, max_width=200),
            icon=folium.Icon(color=color, icon='info-sign')
        ).add_to(m)
    
    # Display map
    st.components.v1.html(m._repr_html_(), height=600)
    
    # Risk statistics
    st.subheader("Regional Risk Statistics")
    
    col1, col2 = st.columns(2)
    
    with col1:
        st.write(f"**{risk_type.replace('_', ' ').title()} by Region:**")
        risk_stats = region_df[['region_id', risk_type]].sort_values(risk_type, ascending=False)
        st.dataframe(risk_stats.head(10))
    
    with col2:
        st.write("**Risk Distribution:**")
        fig = px.histogram(
            region_df, 
            x=risk_type,
            title=f"Distribution of {risk_type.replace('_', ' ').title()}",
            nbins=20
        )
        st.plotly_chart(fig, use_container_width=True)

def show_about():
    """Show about page."""
    st.header("ℹ️ About This System")
    
    st.markdown("""
    ## Public Health Monitoring System
    
    This system demonstrates a comprehensive approach to public health risk prediction using machine learning.
    It combines environmental, demographic, and healthcare access data to predict multiple types of health risks.
    
    ### Features
    
    - **Multi-label Classification**: Predicts respiratory, waterborne, chronic, and vector-borne disease risks
    - **Environmental Factors**: Air quality, water contamination, temperature, humidity
    - **Demographic Factors**: Population density, elderly ratio, income level
    - **Healthcare Access**: Healthcare accessibility scores
    
    ### Models
    
    - **Baseline Models**: Logistic Regression, Random Forest, Gradient Boosting
    - **Advanced Model**: Neural Network with PyTorch
    - **Evaluation**: Comprehensive metrics including accuracy, precision, recall, and F1-score
    
    ### Use Cases
    
    - City-level health dashboards
    - Mobile disease surveillance
    - Proactive public health response systems
    - Resource allocation planning
    
    ### Technical Stack
    
    - **Data Processing**: Pandas, NumPy
    - **Machine Learning**: PyTorch, Scikit-learn
    - **Visualization**: Plotly, Folium, Matplotlib
    - **Web Interface**: Streamlit
    
    ### Disclaimer
    
    This is a research demonstration system using synthetic data. It is not intended for operational use
    in real-world public health scenarios without proper validation and regulatory approval.
    """)
    
    st.markdown("""
    ---
    
    **Author**: [kryptologyst](https://github.com/kryptologyst)  
    **GitHub**: https://github.com/kryptologyst
    
    This project is part of the Environmental & Social Applications series focusing on public health monitoring.
    """)

if __name__ == "__main__":
    main()
