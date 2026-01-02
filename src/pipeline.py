"""
Explainable AI Pipeline - Main Module
Complete pipeline for training, explaining, and evaluating ML models.
"""

import logging
from typing import Dict, List, Any, Optional
import numpy as np
import pandas as pd
from pathlib import Path

from .utils import load_config, setup_logging, ensure_dir, categorize_risk
from .data_preprocessing import DataPreprocessor
from .model_trainer import XGBoostTrainer
from .shap_explainer import SHAPExplainer
from .bias_detector import BiasDetector
from .report_generator import ReportGenerator


logger = logging.getLogger('ExplainableAI')


class ExplainableAIPipeline:
    """
    End-to-end pipeline for explainable machine learning.
    
    Integrates:
    - Data preprocessing
    - Model training with XGBoost
    - SHAP-based explanations
    - Bias detection
    - Report generation
    """
    
    def __init__(self, config: dict = None):
        """
        Initialize the pipeline.
        
        Args:
            config: Configuration dictionary.
        """
        self.config = config or load_config()
        
        # Initialize components
        self.preprocessor = DataPreprocessor(self.config)
        self.trainer = XGBoostTrainer(self.config)
        self.explainer = SHAPExplainer(self.config)
        self.bias_detector = BiasDetector(self.config)
        self.report_generator = ReportGenerator()
        
        # State
        self.is_trained = False
        self.feature_names = None
        self.X_train = None
        self.X_test = None
        self.y_train = None
        self.y_test = None
        self.protected_attrs_test = None
    
    def load_data(
        self,
        data: pd.DataFrame,
        target: str,
        protected_attributes: List[str] = None
    ) -> 'ExplainableAIPipeline':
        """
        Load and preprocess data.
        
        Args:
            data: Input DataFrame.
            target: Target column name.
            protected_attributes: Columns to monitor for bias.
            
        Returns:
            Self for chaining.
        """
        logger.info(f"Loading data: {data.shape[0]} samples, {data.shape[1]} columns")
        
        # Store protected attributes before preprocessing
        if protected_attributes:
            self.protected_attrs = data[protected_attributes].copy()
        else:
            # Try to detect common protected attributes
            potential_protected = ['gender', 'race', 'age_group', 'age', 'sex']
            found = [col for col in potential_protected if col in data.columns]
            self.protected_attrs = data[found].copy() if found else None
        
        # Preprocess data
        X, y, self.feature_names = self.preprocessor.fit_transform(data, target)
        
        # Split data
        test_size = self.config.get('model', {}).get('test_size', 0.2)
        self.X_train, self.X_test, self.y_train, self.y_test = \
            self.preprocessor.split_data(X, y, test_size=test_size)
        
        # Split protected attributes
        if self.protected_attrs is not None:
            train_idx = np.arange(len(y))[:len(self.y_train)]
            test_idx = np.arange(len(y))[len(self.y_train):]
            self.protected_attrs_test = self.protected_attrs.iloc[test_idx].reset_index(drop=True)
        
        logger.info(f"Train set: {len(self.y_train)}, Test set: {len(self.y_test)}")
        
        return self
    
    def train(self, cross_validate: bool = True) -> Dict[str, Any]:
        """
        Train the model.
        
        Args:
            cross_validate: Whether to perform cross-validation.
            
        Returns:
            Training results.
        """
        if self.X_train is None:
            raise ValueError("No data loaded. Call load_data() first.")
        
        results = {}
        
        # Cross-validation
        if cross_validate:
            cv_results = self.trainer.cross_validate(
                np.vstack([self.X_train, self.X_test]),
                np.concatenate([self.y_train, self.y_test]),
                cv=self.config.get('model', {}).get('cv_folds', 5)
            )
            results['cross_validation'] = cv_results
        
        # Train model
        self.trainer.train(
            self.X_train, self.y_train,
            self.X_test, self.y_test,
            feature_names=self.feature_names
        )
        
        # Evaluate on test set
        results['test_metrics'] = self.trainer.evaluate(self.X_test, self.y_test)
        results['feature_importance'] = self.trainer.get_feature_importance()
        
        self.is_trained = True
        
        return results
    
    def explain(self, n_samples: int = None) -> Dict[str, Any]:
        """
        Generate model explanations.
        
        Args:
            n_samples: Number of samples to explain.
            
        Returns:
            Explanation results.
        """
        if not self.is_trained:
            raise ValueError("Model not trained. Call train() first.")
        
        # Fit SHAP explainer
        self.explainer.fit(
            self.trainer.get_model(),
            self.X_train,
            self.feature_names
        )
        
        # Calculate SHAP values for test set
        X_explain = self.X_test[:n_samples] if n_samples else self.X_test
        self.explainer.explain(X_explain)
        
        results = {
            'global_importance': self.explainer.get_global_importance(),
            'feature_interactions': self.explainer.get_feature_interactions(X_explain)
        }
        
        # Generate sample explanations
        sample_explanations = []
        for i in range(min(5, len(X_explain))):
            exp = self.explainer.explain_instance(X_explain, i)
            sample_explanations.append(exp)
        results['sample_explanations'] = sample_explanations
        
        return results
    
    def analyze_bias(self) -> Dict[str, Any]:
        """
        Analyze model for bias.
        
        Returns:
            Bias analysis results.
        """
        if not self.is_trained:
            raise ValueError("Model not trained. Call train() first.")
        
        if self.protected_attrs_test is None or self.protected_attrs_test.empty:
            logger.warning("No protected attributes found for bias analysis")
            return {}
        
        # Get predictions
        y_pred = self.trainer.predict(self.X_test)
        y_prob = self.trainer.predict_proba(self.X_test)[:, 1]
        
        # Analyze bias
        results = self.bias_detector.analyze(
            self.y_test, y_pred, y_prob,
            self.protected_attrs_test
        )
        
        return results
    
    def predict_and_explain(
        self,
        X: pd.DataFrame,
        detailed: bool = True
    ) -> List[Dict[str, Any]]:
        """
        Make predictions with explanations.
        
        Args:
            X: Input data.
            detailed: Include detailed SHAP analysis.
            
        Returns:
            List of prediction results with explanations.
        """
        if not self.is_trained:
            raise ValueError("Model not trained. Call train() first.")
        
        # Preprocess
        X_processed = self.preprocessor.transform(X)
        
        # Predict
        probabilities = self.trainer.predict_proba(X_processed)[:, 1]
        predictions = self.trainer.predict(X_processed)
        
        # Generate explanations
        if detailed:
            self.explainer.explain(X_processed)
        
        results = []
        for i in range(len(X_processed)):
            result = {
                'prediction': int(predictions[i]),
                'probability': float(probabilities[i]),
                'risk_level': categorize_risk(probabilities[i], self.config)
            }
            
            if detailed:
                result['explanation'] = self.explainer.explain_instance(X_processed, i)
                result['explanation_text'] = self.explainer.generate_explanation_text(
                    X_processed, i, probabilities[i]
                )
            
            results.append(result)
        
        return results
    
    def generate_report(
        self,
        training_results: Dict = None,
        explanation_results: Dict = None,
        bias_results: Dict = None
    ) -> str:
        """
        Generate comprehensive HTML report.
        
        Args:
            training_results: Results from train().
            explanation_results: Results from explain().
            bias_results: Results from analyze_bias().
            
        Returns:
            Path to generated report.
        """
        feature_importance = training_results.get(
            'feature_importance', 
            pd.DataFrame()
        ) if training_results else pd.DataFrame()
        
        model_metrics = training_results.get('test_metrics', {}) if training_results else {}
        
        sample_explanations = explanation_results.get(
            'sample_explanations', []
        ) if explanation_results else []
        
        report_path = self.report_generator.generate_html_report(
            model_metrics=model_metrics,
            feature_importance=feature_importance,
            bias_analysis=bias_results,
            sample_explanations=sample_explanations
        )
        
        return report_path
    
    def save(self, filepath: str):
        """Save trained model."""
        self.trainer.save(filepath)
    
    def load(self, filepath: str) -> 'ExplainableAIPipeline':
        """Load trained model."""
        self.trainer.load(filepath)
        self.is_trained = True
        return self
    
    def run_full_pipeline(
        self,
        data: pd.DataFrame,
        target: str,
        protected_attributes: List[str] = None,
        generate_report: bool = True
    ) -> Dict[str, Any]:
        """
        Run complete pipeline from data to report.
        
        Args:
            data: Input DataFrame.
            target: Target column.
            protected_attributes: Columns to monitor for bias.
            generate_report: Generate HTML report.
            
        Returns:
            Complete results dictionary.
        """
        logger.info("=" * 60)
        logger.info("EXPLAINABLE AI PIPELINE - FULL RUN")
        logger.info("=" * 60)
        
        results = {}
        
        # Load data
        self.load_data(data, target, protected_attributes)
        
        # Train
        logger.info("\n[1/4] Training model...")
        results['training'] = self.train()
        
        # Explain
        logger.info("\n[2/4] Generating explanations...")
        results['explanations'] = self.explain()
        
        # Bias analysis
        logger.info("\n[3/4] Analyzing bias...")
        results['bias'] = self.analyze_bias()
        
        # Generate report
        if generate_report:
            logger.info("\n[4/4] Generating report...")
            results['report_path'] = self.generate_report(
                results['training'],
                results['explanations'],
                results['bias']
            )
        
        logger.info("\n" + "=" * 60)
        logger.info("PIPELINE COMPLETE")
        logger.info("=" * 60)
        
        return results
