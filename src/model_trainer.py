"""
XGBoost Model Training Module for Explainable AI System.
Provides model training, evaluation, and persistence.
"""

import logging
from typing import Dict, List, Tuple, Optional, Any
import numpy as np
import pandas as pd
from sklearn.model_selection import cross_val_score, StratifiedKFold
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    roc_auc_score, confusion_matrix, classification_report,
    precision_recall_curve, roc_curve
)
import xgboost as xgb

from .utils import save_model, load_model, get_timestamp


logger = logging.getLogger('ExplainableAI')


class XGBoostTrainer:
    """
    XGBoost model trainer with comprehensive evaluation.
    
    Features:
    - Cross-validation
    - Hyperparameter configuration
    - Multiple evaluation metrics
    - Model persistence
    - Feature importance extraction
    """
    
    def __init__(self, config: dict = None):
        """
        Initialize trainer.
        
        Args:
            config: Configuration dictionary with XGBoost parameters.
        """
        self.config = config or {}
        self.model_config = self.config.get('model', {}).get('xgboost', {})
        
        # Default XGBoost parameters
        self.params = {
            'n_estimators': self.model_config.get('n_estimators', 100),
            'max_depth': self.model_config.get('max_depth', 6),
            'learning_rate': self.model_config.get('learning_rate', 0.1),
            'objective': self.model_config.get('objective', 'binary:logistic'),
            'eval_metric': self.model_config.get('eval_metric', 'auc'),
            'random_state': self.model_config.get('random_state', 42),
            'n_jobs': -1,
            'verbosity': 0
        }
        
        self.model = None
        self.feature_names = None
        self.training_metrics = {}
        self.is_trained = False
    
    def train(
        self,
        X_train: np.ndarray,
        y_train: np.ndarray,
        X_val: np.ndarray = None,
        y_val: np.ndarray = None,
        feature_names: List[str] = None,
        early_stopping_rounds: int = 10
    ) -> 'XGBoostTrainer':
        """
        Train XGBoost model.
        
        Args:
            X_train: Training features.
            y_train: Training labels.
            X_val: Validation features (optional).
            y_val: Validation labels (optional).
            feature_names: Feature names for interpretability.
            early_stopping_rounds: Early stopping patience.
            
        Returns:
            Self for chaining.
        """
        self.feature_names = feature_names
        
        logger.info("Training XGBoost model...")
        logger.info(f"Training set: {X_train.shape[0]} samples, {X_train.shape[1]} features")
        
        # Initialize model
        self.model = xgb.XGBClassifier(**self.params)
        
        # Train with or without validation
        if X_val is not None and y_val is not None:
            self.model.fit(
                X_train, y_train,
                eval_set=[(X_val, y_val)],
                verbose=False
            )
            logger.info(f"Validation set: {X_val.shape[0]} samples")
        else:
            self.model.fit(X_train, y_train)
        
        self.is_trained = True
        
        # Calculate training metrics
        train_pred = self.model.predict(X_train)
        train_prob = self.model.predict_proba(X_train)[:, 1]
        
        self.training_metrics = {
            'train_accuracy': accuracy_score(y_train, train_pred),
            'train_auc': roc_auc_score(y_train, train_prob),
            'trained_at': get_timestamp()
        }
        
        if X_val is not None:
            val_pred = self.model.predict(X_val)
            val_prob = self.model.predict_proba(X_val)[:, 1]
            self.training_metrics['val_accuracy'] = accuracy_score(y_val, val_pred)
            self.training_metrics['val_auc'] = roc_auc_score(y_val, val_prob)
        
        logger.info(f"Training complete. Train AUC: {self.training_metrics['train_auc']:.4f}")
        
        return self
    
    def cross_validate(
        self,
        X: np.ndarray,
        y: np.ndarray,
        cv: int = 5
    ) -> Dict[str, float]:
        """
        Perform cross-validation.
        
        Args:
            X: Feature array.
            y: Target array.
            cv: Number of folds.
            
        Returns:
            Dictionary with CV metrics.
        """
        logger.info(f"Performing {cv}-fold cross-validation...")
        
        cv_splitter = StratifiedKFold(n_splits=cv, shuffle=True, random_state=42)
        
        # Create fresh model for CV
        cv_model = xgb.XGBClassifier(**self.params)
        
        # Calculate CV scores for different metrics
        accuracy_scores = cross_val_score(cv_model, X, y, cv=cv_splitter, scoring='accuracy')
        auc_scores = cross_val_score(cv_model, X, y, cv=cv_splitter, scoring='roc_auc')
        f1_scores = cross_val_score(cv_model, X, y, cv=cv_splitter, scoring='f1')
        
        cv_results = {
            'cv_accuracy_mean': accuracy_scores.mean(),
            'cv_accuracy_std': accuracy_scores.std(),
            'cv_auc_mean': auc_scores.mean(),
            'cv_auc_std': auc_scores.std(),
            'cv_f1_mean': f1_scores.mean(),
            'cv_f1_std': f1_scores.std(),
            'cv_folds': cv
        }
        
        logger.info(f"CV AUC: {cv_results['cv_auc_mean']:.4f} (+/- {cv_results['cv_auc_std']:.4f})")
        
        return cv_results
    
    def evaluate(
        self,
        X_test: np.ndarray,
        y_test: np.ndarray
    ) -> Dict[str, Any]:
        """
        Evaluate model on test set.
        
        Args:
            X_test: Test features.
            y_test: Test labels.
            
        Returns:
            Dictionary with evaluation metrics.
        """
        if not self.is_trained:
            raise ValueError("Model not trained. Call train() first.")
        
        # Predictions
        y_pred = self.model.predict(X_test)
        y_prob = self.model.predict_proba(X_test)[:, 1]
        
        # Calculate metrics
        metrics = {
            'accuracy': accuracy_score(y_test, y_pred),
            'precision': precision_score(y_test, y_pred, zero_division=0),
            'recall': recall_score(y_test, y_pred, zero_division=0),
            'f1_score': f1_score(y_test, y_pred, zero_division=0),
            'roc_auc': roc_auc_score(y_test, y_prob),
            'confusion_matrix': confusion_matrix(y_test, y_pred).tolist(),
            'classification_report': classification_report(y_test, y_pred, output_dict=True)
        }
        
        # ROC curve data
        fpr, tpr, thresholds = roc_curve(y_test, y_prob)
        metrics['roc_curve'] = {
            'fpr': fpr.tolist(),
            'tpr': tpr.tolist(),
            'thresholds': thresholds.tolist()
        }
        
        # Precision-Recall curve data
        precision, recall, pr_thresholds = precision_recall_curve(y_test, y_prob)
        metrics['pr_curve'] = {
            'precision': precision.tolist(),
            'recall': recall.tolist(),
            'thresholds': pr_thresholds.tolist()
        }
        
        logger.info(f"Test Accuracy: {metrics['accuracy']:.4f}, AUC: {metrics['roc_auc']:.4f}")
        
        return metrics
    
    def predict(self, X: np.ndarray) -> np.ndarray:
        """
        Make predictions.
        
        Args:
            X: Feature array.
            
        Returns:
            Predicted labels.
        """
        if not self.is_trained:
            raise ValueError("Model not trained. Call train() first.")
        return self.model.predict(X)
    
    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        """
        Get prediction probabilities.
        
        Args:
            X: Feature array.
            
        Returns:
            Prediction probabilities.
        """
        if not self.is_trained:
            raise ValueError("Model not trained. Call train() first.")
        return self.model.predict_proba(X)
    
    def get_feature_importance(
        self,
        importance_type: str = 'weight'
    ) -> pd.DataFrame:
        """
        Get feature importance scores.
        
        Args:
            importance_type: Type of importance ('weight', 'gain', 'cover').
            
        Returns:
            DataFrame with feature importances.
        """
        if not self.is_trained:
            raise ValueError("Model not trained. Call train() first.")
        
        importance = self.model.get_booster().get_score(importance_type=importance_type)
        
        # Map to feature names
        if self.feature_names:
            importance_df = pd.DataFrame([
                {'feature': self.feature_names[int(k[1:])] if k.startswith('f') else k, 
                 'importance': v}
                for k, v in importance.items()
            ])
        else:
            importance_df = pd.DataFrame([
                {'feature': k, 'importance': v}
                for k, v in importance.items()
            ])
        
        importance_df = importance_df.sort_values('importance', ascending=False)
        importance_df['importance_normalized'] = (
            importance_df['importance'] / importance_df['importance'].sum()
        )
        
        return importance_df
    
    def save(self, filepath: str):
        """Save model to file."""
        metadata = {
            'params': self.params,
            'feature_names': self.feature_names,
            'training_metrics': self.training_metrics,
            'is_trained': self.is_trained
        }
        save_model(self.model, filepath, metadata)
    
    def load(self, filepath: str) -> 'XGBoostTrainer':
        """
        Load model from file.
        
        Args:
            filepath: Model file path.
            
        Returns:
            Self for chaining.
        """
        self.model, metadata = load_model(filepath)
        self.params = metadata.get('params', self.params)
        self.feature_names = metadata.get('feature_names')
        self.training_metrics = metadata.get('training_metrics', {})
        self.is_trained = metadata.get('is_trained', True)
        
        logger.info(f"Model loaded from {filepath}")
        return self
    
    def get_model(self) -> xgb.XGBClassifier:
        """Get the underlying XGBoost model."""
        return self.model
