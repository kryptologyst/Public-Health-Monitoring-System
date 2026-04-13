"""Visualization utilities for public health monitoring."""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import folium
from typing import Dict, List, Tuple, Optional, Any
import logging

logger = logging.getLogger(__name__)

# Set style
plt.style.use('seaborn-v0_8')
sns.set_palette("husl")


class HealthVisualizer:
    """Creates visualizations for public health monitoring data."""
    
    def __init__(self, risk_labels: List[str]):
        """Initialize the visualizer.
        
        Args:
            risk_labels: List of health risk type labels
        """
        self.risk_labels = risk_labels
        self.colors = ['#FF6B6B', '#4ECDC4', '#45B7D1', '#96CEB4']
        
    def plot_feature_distributions(self, features: pd.DataFrame, 
                                 save_path: Optional[str] = None) -> plt.Figure:
        """Plot distributions of input features.
        
        Args:
            features: Input features DataFrame
            save_path: Optional path to save the plot
            
        Returns:
            Matplotlib figure
        """
        fig, axes = plt.subplots(3, 3, figsize=(15, 12))
        axes = axes.flatten()
        
        feature_cols = [col for col in features.columns if col != 'region_id']
        
        for i, col in enumerate(feature_cols[:9]):
            axes[i].hist(features[col], bins=30, alpha=0.7, color=self.colors[i % len(self.colors)])
            axes[i].set_title(f'{col.replace("_", " ").title()}')
            axes[i].set_xlabel(col)
            axes[i].set_ylabel('Frequency')
        
        # Hide unused subplots
        for i in range(len(feature_cols), 9):
            axes[i].set_visible(False)
        
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            
        return fig
    
    def plot_risk_correlation(self, features: pd.DataFrame, targets: pd.DataFrame,
                            save_path: Optional[str] = None) -> plt.Figure:
        """Plot correlation between features and health risks.
        
        Args:
            features: Input features DataFrame
            targets: Target variables DataFrame
            save_path: Optional path to save the plot
            
        Returns:
            Matplotlib figure
        """
        # Combine features and targets
        data = pd.concat([features, targets], axis=1)
        
        # Select numeric columns only
        numeric_cols = data.select_dtypes(include=[np.number]).columns
        correlation_matrix = data[numeric_cols].corr()
        
        fig, ax = plt.subplots(figsize=(12, 10))
        
        # Create heatmap
        mask = np.triu(np.ones_like(correlation_matrix, dtype=bool))
        sns.heatmap(correlation_matrix, mask=mask, annot=True, cmap='RdBu_r', 
                   center=0, square=True, linewidths=0.5, cbar_kws={"shrink": .8})
        
        plt.title('Feature-Risk Correlation Matrix')
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            
        return fig
    
    def plot_model_performance(self, leaderboard: pd.DataFrame,
                             save_path: Optional[str] = None) -> plt.Figure:
        """Plot model performance comparison.
        
        Args:
            leaderboard: Model performance DataFrame
            save_path: Optional path to save the plot
            
        Returns:
            Matplotlib figure
        """
        fig, axes = plt.subplots(2, 2, figsize=(15, 10))
        
        # Overall accuracy
        axes[0, 0].bar(leaderboard['Model'], leaderboard['Accuracy'], 
                      color=self.colors[0], alpha=0.7)
        axes[0, 0].set_title('Model Accuracy Comparison')
        axes[0, 0].set_ylabel('Accuracy')
        axes[0, 0].tick_params(axis='x', rotation=45)
        
        # Per-risk F1 scores
        risk_cols = [col for col in leaderboard.columns if col.endswith('_F1')]
        
        for i, risk_col in enumerate(risk_cols[:3]):
            row, col = (i + 1) // 2, (i + 1) % 2
            axes[row, col].bar(leaderboard['Model'], leaderboard[risk_col],
                             color=self.colors[i + 1], alpha=0.7)
            axes[row, col].set_title(f'{risk_col.replace("_F1", "").replace("_", " ").title()} F1 Score')
            axes[row, col].set_ylabel('F1 Score')
            axes[row, col].tick_params(axis='x', rotation=45)
        
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            
        return fig
    
    def create_interactive_dashboard(self, features: pd.DataFrame, targets: pd.DataFrame,
                                   predictions: Optional[Dict[str, np.ndarray]] = None) -> go.Figure:
        """Create an interactive dashboard with multiple plots.
        
        Args:
            features: Input features DataFrame
            targets: Target variables DataFrame
            predictions: Optional dictionary of model predictions
            
        Returns:
            Plotly figure with subplots
        """
        # Create subplots
        fig = make_subplots(
            rows=2, cols=2,
            subplot_titles=('Air Quality vs Respiratory Risk', 
                          'Water Contamination vs Waterborne Risk',
                          'Population Density Distribution',
                          'Healthcare Access vs Chronic Risk'),
            specs=[[{"secondary_y": True}, {"secondary_y": True}],
                   [{"secondary_y": False}, {"secondary_y": True}]]
        )
        
        # Air Quality vs Respiratory Risk
        fig.add_trace(
            go.Scatter(x=features['air_quality_index'], 
                      y=targets['respiratory_risk'],
                      mode='markers',
                      name='Respiratory Risk',
                      marker=dict(color=self.colors[0], opacity=0.6)),
            row=1, col=1
        )
        
        # Water Contamination vs Waterborne Risk
        fig.add_trace(
            go.Scatter(x=features['water_contamination_index'],
                      y=targets['waterborne_risk'],
                      mode='markers',
                      name='Waterborne Risk',
                      marker=dict(color=self.colors[1], opacity=0.6)),
            row=1, col=2
        )
        
        # Population Density Distribution
        fig.add_trace(
            go.Histogram(x=features['population_density'],
                        name='Population Density',
                        marker=dict(color=self.colors[2], opacity=0.7)),
            row=2, col=1
        )
        
        # Healthcare Access vs Chronic Risk
        fig.add_trace(
            go.Scatter(x=features['healthcare_access_score'],
                      y=targets['chronic_risk'],
                      mode='markers',
                      name='Chronic Risk',
                      marker=dict(color=self.colors[3], opacity=0.6)),
            row=2, col=2
        )
        
        # Update layout
        fig.update_layout(
            title_text="Public Health Monitoring Dashboard",
            showlegend=True,
            height=800
        )
        
        return fig
    
    def create_risk_map(self, features: pd.DataFrame, targets: pd.DataFrame,
                       predictions: Optional[np.ndarray] = None) -> folium.Map:
        """Create an interactive map showing health risks by region.
        
        Args:
            features: Input features DataFrame
            targets: Target variables DataFrame
            predictions: Optional predictions array
            
        Returns:
            Folium map
        """
        # Create base map
        m = folium.Map(location=[40.7128, -74.0060], zoom_start=10)
        
        # Generate synthetic coordinates for regions
        np.random.seed(42)
        n_regions = features['region_id'].nunique()
        
        # Create region data
        region_data = []
        for region_id in range(n_regions):
            region_mask = features['region_id'] == region_id
            region_features = features[region_mask]
            region_targets = targets[region_mask]
            
            if len(region_features) > 0:
                # Calculate region statistics
                avg_air_quality = region_features['air_quality_index'].mean()
                avg_water_contamination = region_features['water_contamination_index'].mean()
                avg_population_density = region_features['population_density'].mean()
                
                # Calculate risk levels
                respiratory_risk_level = region_targets['respiratory_risk'].mean()
                waterborne_risk_level = region_targets['waterborne_risk'].mean()
                chronic_risk_level = region_targets['chronic_risk'].mean()
                
                # Generate synthetic coordinates
                lat = 40.7128 + np.random.normal(0, 0.1)
                lon = -74.0060 + np.random.normal(0, 0.1)
                
                region_data.append({
                    'region_id': region_id,
                    'lat': lat,
                    'lon': lon,
                    'air_quality': avg_air_quality,
                    'water_contamination': avg_water_contamination,
                    'population_density': avg_population_density,
                    'respiratory_risk': respiratory_risk_level,
                    'waterborne_risk': waterborne_risk_level,
                    'chronic_risk': chronic_risk_level
                })
        
        # Add markers to map
        for region in region_data:
            # Determine marker color based on overall risk
            total_risk = (region['respiratory_risk'] + region['waterborne_risk'] + 
                         region['chronic_risk']) / 3
            
            if total_risk > 0.7:
                color = 'red'
            elif total_risk > 0.4:
                color = 'orange'
            else:
                color = 'green'
            
            # Create popup text
            popup_text = f"""
            <b>Region {region['region_id']}</b><br>
            Air Quality: {region['air_quality']:.1f}<br>
            Water Contamination: {region['water_contamination']:.2f}<br>
            Population Density: {region['population_density']:.0f}<br>
            Respiratory Risk: {region['respiratory_risk']:.2f}<br>
            Waterborne Risk: {region['waterborne_risk']:.2f}<br>
            Chronic Risk: {region['chronic_risk']:.2f}
            """
            
            folium.Marker(
                [region['lat'], region['lon']],
                popup=folium.Popup(popup_text, max_width=200),
                icon=folium.Icon(color=color, icon='info-sign')
            ).add_to(m)
        
        return m
    
    def save_visualizations(self, features: pd.DataFrame, targets: pd.DataFrame,
                          leaderboard: pd.DataFrame, assets_dir: str) -> None:
        """Save all visualizations to assets directory.
        
        Args:
            features: Input features DataFrame
            targets: Target variables DataFrame
            leaderboard: Model performance DataFrame
            assets_dir: Directory to save visualizations
        """
        logger.info(f"Saving visualizations to {assets_dir}")
        
        # Feature distributions
        self.plot_feature_distributions(features, f"{assets_dir}/feature_distributions.png")
        
        # Risk correlation
        self.plot_risk_correlation(features, targets, f"{assets_dir}/risk_correlation.png")
        
        # Model performance
        self.plot_model_performance(leaderboard, f"{assets_dir}/model_performance.png")
        
        # Interactive dashboard
        dashboard = self.create_interactive_dashboard(features, targets)
        dashboard.write_html(f"{assets_dir}/interactive_dashboard.html")
        
        # Risk map
        risk_map = self.create_risk_map(features, targets)
        risk_map.save(f"{assets_dir}/risk_map.html")
        
        logger.info("All visualizations saved successfully")
