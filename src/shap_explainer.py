"""
SHAP Explainability Module for Explainable AI System.
Provides comprehensive model explanations using SHAP values.
"""

import logging
from typing import Dict, List, Tuple, Optional, Any, Union
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import shap

from .utils import ensure_dir


logger = logging.getLogger('ExplainableAI')


class SHAPExplainer:
    """
    SHAP-based model explainer.
    
    Provides:
    - Global feature importance
    - Local (individual) explanations
    - Feature interaction analysis
    - Visualization generation
    """
    
    def __init__(self, config: dict = None):
        """
        Initialize SHAP explainer.
        
        Args:
            config: Configuration dictionary.
        """
        self.config = config or {}
        self.shap_config = self.config.get('explainability', {}).get('shap', {})
        
        self.max_display = self.shap_config.get('max_display', 20)
        self.background_samples = self.shap_config.get('background_samples', 100)
        
        self.explainer = None
        self.shap_values = None
        self.expected_value = None
        self.feature_names = None
        self.is_fitted = False
    
    def fit(
        self,
        model,
        X_background: np.ndarray,
        feature_names: List[str] = None
    ) -> 'SHAPExplainer':
        """
        Fit SHAP explainer with background data.
        
        Args:
            model: Trained model (tree-based or any).
            X_background: Background dataset for SHAP.
            feature_names: Feature names.
            
        Returns:
            Self for chaining.
        """
        self.feature_names = feature_names
        
        logger.info("Initializing SHAP explainer...")
        
        # Sample background data if too large
        if X_background.shape[0] > self.background_samples:
            indices = np.random.choice(
                X_background.shape[0],
                self.background_samples,
                replace=False
            )
            X_background = X_background[indices]
        
        # Create appropriate explainer based on model type
        try:
            # Try TreeExplainer first (fastest for tree models)
            self.explainer = shap.TreeExplainer(model)
            logger.info("Using TreeExplainer (optimized for tree models)")
        except Exception:
            # Fall back to KernelExplainer
            self.explainer = shap.KernelExplainer(
                model.predict_proba if hasattr(model, 'predict_proba') else model.predict,
                X_background
            )
            logger.info("Using KernelExplainer (model-agnostic)")
        
        self.is_fitted = True
        return self
    
    def explain(
        self,
        X: np.ndarray,
        check_additivity: bool = False
    ) -> np.ndarray:
        """
        Calculate SHAP values for data.
        
        Args:
            X: Feature data to explain.
            check_additivity: Whether to check SHAP additivity.
            
        Returns:
            SHAP values array.
        """
        if not self.is_fitted:
            raise ValueError("Explainer not fitted. Call fit() first.")
        
        logger.info(f"Calculating SHAP values for {X.shape[0]} samples...")
        
        self.shap_values = self.explainer.shap_values(X, check_additivity=check_additivity)
        
        # Handle multi-output (classification)
        if isinstance(self.shap_values, list):
            # For binary classification, use positive class
            self.shap_values = self.shap_values[1]
        
        if hasattr(self.explainer, 'expected_value'):
            self.expected_value = self.explainer.expected_value
            if isinstance(self.expected_value, (list, np.ndarray)):
                self.expected_value = self.expected_value[1]
        
        return self.shap_values
    
    def get_global_importance(self) -> pd.DataFrame:
        """
        Get global feature importance from SHAP values.
        
        Returns:
            DataFrame with feature importances.
        """
        if self.shap_values is None:
            raise ValueError("No SHAP values. Call explain() first.")
        
        # Mean absolute SHAP values
        importance = np.abs(self.shap_values).mean(axis=0)
        
        feature_names = self.feature_names or [f"Feature {i}" for i in range(len(importance))]
        
        importance_df = pd.DataFrame({
            'feature': feature_names,
            'importance': importance
        }).sort_values('importance', ascending=False)
        
        importance_df['importance_normalized'] = (
            importance_df['importance'] / importance_df['importance'].sum()
        )
        
        return importance_df
    
    def explain_instance(
        self,
        X: np.ndarray,
        instance_idx: int = 0
    ) -> Dict[str, Any]:
        """
        Get detailed explanation for a single instance.
        
        Args:
            X: Feature data.
            instance_idx: Index of instance to explain.
            
        Returns:
            Dictionary with instance explanation.
        """
        if self.shap_values is None:
            self.explain(X)
        
        instance_shap = self.shap_values[instance_idx]
        feature_names = self.feature_names or [f"Feature {i}" for i in range(len(instance_shap))]
        
        # Create explanation dataframe
        explanation_df = pd.DataFrame({
            'feature': feature_names,
            'feature_value': X[instance_idx],
            'shap_value': instance_shap
        }).sort_values('shap_value', key=abs, ascending=False)
        
        # Categorize impact
        explanation_df['impact'] = explanation_df['shap_value'].apply(
            lambda x: 'positive' if x > 0.01 else ('negative' if x < -0.01 else 'neutral')
        )
        
        return {
            'instance_idx': instance_idx,
            'base_value': float(self.expected_value) if self.expected_value else None,
            'prediction_contribution': float(instance_shap.sum()),
            'features': explanation_df.to_dict('records'),
            'top_positive': explanation_df[explanation_df['shap_value'] > 0].head(5).to_dict('records'),
            'top_negative': explanation_df[explanation_df['shap_value'] < 0].head(5).to_dict('records')
        }
    
    def generate_explanation_text(
        self,
        X: np.ndarray,
        instance_idx: int = 0,
        prediction: float = None
    ) -> str:
        """
        Generate human-readable explanation text.
        
        Args:
            X: Feature data.
            instance_idx: Instance index.
            prediction: Model prediction probability.
            
        Returns:
            Explanation text.
        """
        explanation = self.explain_instance(X, instance_idx)
        
        text_parts = []
        
        if prediction is not None:
            risk_level = "HIGH" if prediction > 0.7 else ("MEDIUM" if prediction > 0.4 else "LOW")
            text_parts.append(f"Prediction: {prediction:.1%} probability ({risk_level} risk)")
            text_parts.append("")
        
        text_parts.append("Key factors increasing the prediction:")
        for feat in explanation['top_positive'][:3]:
            text_parts.append(f"  • {feat['feature']}: {feat['feature_value']:.2f} (+{feat['shap_value']:.3f})")
        
        text_parts.append("")
        text_parts.append("Key factors decreasing the prediction:")
        for feat in explanation['top_negative'][:3]:
            text_parts.append(f"  • {feat['feature']}: {feat['feature_value']:.2f} ({feat['shap_value']:.3f})")
        
        return "\n".join(text_parts)
    
    def plot_summary(
        self,
        X: np.ndarray,
        plot_type: str = 'bar',
        save_path: str = None,
        show: bool = True
    ) -> Optional[str]:
        """
        Generate SHAP summary plot.
        
        Args:
            X: Feature data.
            plot_type: 'bar', 'beeswarm', or 'dot'.
            save_path: Path to save plot.
            show: Whether to display plot.
            
        Returns:
            Save path if saved.
        """
        if self.shap_values is None:
            self.explain(X)
        
        plt.figure(figsize=(10, 8))
        
        if plot_type == 'bar':
            shap.summary_plot(
                self.shap_values, X,
                feature_names=self.feature_names,
                plot_type='bar',
                max_display=self.max_display,
                show=False
            )
        else:
            shap.summary_plot(
                self.shap_values, X,
                feature_names=self.feature_names,
                max_display=self.max_display,
                show=False
            )
        
        plt.tight_layout()
        
        if save_path:
            ensure_dir(str(Path(save_path).parent) if '/' in save_path or '\\' in save_path else '.')
            plt.savefig(save_path, dpi=150, bbox_inches='tight')
            logger.info(f"Summary plot saved to {save_path}")
        
        if show:
            plt.show()
        else:
            plt.close()
        
        return save_path
    
    def plot_waterfall(
        self,
        X: np.ndarray,
        instance_idx: int = 0,
        save_path: str = None,
        show: bool = True
    ) -> Optional[str]:
        """
        Generate waterfall plot for single instance.
        
        Args:
            X: Feature data.
            instance_idx: Instance to plot.
            save_path: Path to save plot.
            show: Whether to display.
            
        Returns:
            Save path if saved.
        """
        if self.shap_values is None:
            self.explain(X)
        
        plt.figure(figsize=(10, 6))
        
        # Create SHAP Explanation object
        shap_explanation = shap.Explanation(
            values=self.shap_values[instance_idx],
            base_values=self.expected_value if self.expected_value else 0,
            data=X[instance_idx],
            feature_names=self.feature_names
        )
        
        shap.plots.waterfall(shap_explanation, max_display=self.max_display, show=False)
        
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=150, bbox_inches='tight')
            logger.info(f"Waterfall plot saved to {save_path}")
        
        if show:
            plt.show()
        else:
            plt.close()
        
        return save_path
    
    def plot_force(
        self,
        X: np.ndarray,
        instance_idx: int = 0,
        save_path: str = None
    ) -> Optional[str]:
        """
        Generate force plot for single instance.
        
        Args:
            X: Feature data.
            instance_idx: Instance to plot.
            save_path: Path to save as HTML.
            
        Returns:
            Save path if saved.
        """
        if self.shap_values is None:
            self.explain(X)
        
        force_plot = shap.force_plot(
            self.expected_value if self.expected_value else 0,
            self.shap_values[instance_idx],
            X[instance_idx],
            feature_names=self.feature_names,
            matplotlib=False
        )
        
        if save_path:
            shap.save_html(save_path, force_plot)
            logger.info(f"Force plot saved to {save_path}")
        
        return save_path
    
    def get_feature_interactions(
        self,
        X: np.ndarray,
        max_interactions: int = 10
    ) -> pd.DataFrame:
        """
        Analyze feature interactions.
        
        Args:
            X: Feature data.
            max_interactions: Maximum interactions to return.
            
        Returns:
            DataFrame with interaction strengths.
        """
        if self.shap_values is None:
            self.explain(X)
        
        n_features = self.shap_values.shape[1]
        feature_names = self.feature_names or [f"Feature {i}" for i in range(n_features)]
        
        interactions = []
        
        # Calculate pairwise correlations of SHAP values
        for i in range(n_features):
            for j in range(i + 1, n_features):
                corr = np.corrcoef(self.shap_values[:, i], self.shap_values[:, j])[0, 1]
                interactions.append({
                    'feature_1': feature_names[i],
                    'feature_2': feature_names[j],
                    'interaction_strength': abs(corr)
                })
        
        interactions_df = pd.DataFrame(interactions)
        interactions_df = interactions_df.sort_values('interaction_strength', ascending=False)
        
        return interactions_df.head(max_interactions)


# Need to import Path for plot saving
from pathlib import Path
