"""
Utility functions for Explainable AI System.
"""

import os
import yaml
import logging
import joblib
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, Optional, Union
import numpy as np
import pandas as pd


def load_config(config_path: str = None) -> dict:
    """
    Load configuration from YAML file.
    
    Args:
        config_path: Path to config file. If None, uses default.
        
    Returns:
        Configuration dictionary.
    """
    if config_path is None:
        config_path = Path(__file__).parent.parent / 'config' / 'config.yaml'
    
    try:
        with open(config_path, 'r') as f:
            config = yaml.safe_load(f)
        return config
    except FileNotFoundError:
        logging.warning(f"Config file not found at {config_path}, using defaults")
        return get_default_config()


def get_default_config() -> dict:
    """Return default configuration."""
    return {
        'model': {
            'xgboost': {
                'n_estimators': 100,
                'max_depth': 6,
                'learning_rate': 0.1,
                'random_state': 42
            },
            'cv_folds': 5,
            'test_size': 0.2
        },
        'explainability': {
            'shap': {
                'max_display': 20,
                'background_samples': 100
            }
        },
        'fairness': {
            'protected_attributes': ['gender', 'race', 'age_group'],
            'disparity_threshold': 0.1
        },
        'risk': {
            'high_risk_threshold': 0.7,
            'medium_risk_threshold': 0.4
        }
    }


def setup_logging(
    log_level: str = 'INFO',
    log_file: str = None
) -> logging.Logger:
    """
    Setup logging configuration.
    
    Args:
        log_level: Logging level.
        log_file: Optional file path for logging.
        
    Returns:
        Configured logger instance.
    """
    logger = logging.getLogger('ExplainableAI')
    logger.setLevel(getattr(logging, log_level.upper()))
    
    # Clear existing handlers
    logger.handlers.clear()
    
    # Console handler
    console_handler = logging.StreamHandler()
    console_handler.setLevel(logging.INFO)
    console_format = logging.Formatter(
        '%(asctime)s - %(name)s - %(levelname)s - %(message)s',
        datefmt='%H:%M:%S'
    )
    console_handler.setFormatter(console_format)
    logger.addHandler(console_handler)
    
    # File handler
    if log_file:
        log_dir = Path(log_file).parent
        log_dir.mkdir(parents=True, exist_ok=True)
        
        file_handler = logging.FileHandler(log_file)
        file_handler.setLevel(logging.DEBUG)
        file_format = logging.Formatter(
            '%(asctime)s - %(name)s - %(levelname)s - %(message)s'
        )
        file_handler.setFormatter(file_format)
        logger.addHandler(file_handler)
    
    return logger


def save_model(model: Any, filepath: str, metadata: dict = None):
    """
    Save model with metadata.
    
    Args:
        model: Model to save.
        filepath: Output file path.
        metadata: Optional metadata to store.
    """
    save_data = {
        'model': model,
        'metadata': metadata or {},
        'saved_at': datetime.now().isoformat()
    }
    
    Path(filepath).parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(save_data, filepath)
    logging.info(f"Model saved to {filepath}")


def load_model(filepath: str) -> tuple:
    """
    Load model with metadata.
    
    Args:
        filepath: Model file path.
        
    Returns:
        Tuple of (model, metadata).
    """
    save_data = joblib.load(filepath)
    return save_data['model'], save_data.get('metadata', {})


def ensure_dir(path: str) -> Path:
    """Ensure directory exists."""
    path = Path(path)
    path.mkdir(parents=True, exist_ok=True)
    return path


def get_timestamp() -> str:
    """Get formatted timestamp."""
    return datetime.now().strftime("%Y-%m-%d %H:%M:%S")


def categorize_risk(probability: float, config: dict = None) -> str:
    """
    Categorize risk level based on probability.
    
    Args:
        probability: Prediction probability.
        config: Configuration with thresholds.
        
    Returns:
        Risk category: 'high', 'medium', or 'low'.
    """
    if config is None:
        config = get_default_config()
    
    risk_config = config.get('risk', {})
    high_threshold = risk_config.get('high_risk_threshold', 0.7)
    medium_threshold = risk_config.get('medium_risk_threshold', 0.4)
    
    if probability >= high_threshold:
        return 'high'
    elif probability >= medium_threshold:
        return 'medium'
    else:
        return 'low'


def validate_dataframe(
    df: pd.DataFrame,
    required_columns: list = None,
    target_column: str = None
) -> tuple:
    """
    Validate DataFrame for ML pipeline.
    
    Args:
        df: Input DataFrame.
        required_columns: List of required column names.
        target_column: Name of target column.
        
    Returns:
        Tuple of (is_valid, error_messages).
    """
    errors = []
    
    if df.empty:
        errors.append("DataFrame is empty")
    
    if required_columns:
        missing = set(required_columns) - set(df.columns)
        if missing:
            errors.append(f"Missing columns: {missing}")
    
    if target_column and target_column not in df.columns:
        errors.append(f"Target column '{target_column}' not found")
    
    # Check for excessive missing values
    missing_pct = df.isnull().sum() / len(df)
    high_missing = missing_pct[missing_pct > 0.5].index.tolist()
    if high_missing:
        errors.append(f"Columns with >50% missing: {high_missing}")
    
    return len(errors) == 0, errors


class MetricsTracker:
    """Track and store evaluation metrics."""
    
    def __init__(self):
        self.metrics = {}
        self.history = []
    
    def update(self, metrics: dict):
        """Update current metrics."""
        self.metrics.update(metrics)
        self.history.append({
            'timestamp': get_timestamp(),
            'metrics': metrics.copy()
        })
    
    def get(self, key: str, default=None):
        """Get metric value."""
        return self.metrics.get(key, default)
    
    def get_all(self) -> dict:
        """Get all current metrics."""
        return self.metrics.copy()
    
    def get_history(self) -> list:
        """Get metrics history."""
        return self.history.copy()
    
    def to_dataframe(self) -> pd.DataFrame:
        """Convert history to DataFrame."""
        if not self.history:
            return pd.DataFrame()
        
        records = []
        for entry in self.history:
            record = {'timestamp': entry['timestamp']}
            record.update(entry['metrics'])
            records.append(record)
        
        return pd.DataFrame(records)
