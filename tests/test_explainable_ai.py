"""
Unit tests for Explainable AI System.
"""

import pytest
import numpy as np
import pandas as pd
import sys
from pathlib import Path

# Add src to path
sys.path.insert(0, str(Path(__file__).parent.parent))

from src.utils import load_config, categorize_risk, validate_dataframe, MetricsTracker
from src.data_preprocessing import (
    DataPreprocessor, 
    create_sample_credit_data,
    create_sample_medical_data,
    create_sample_hiring_data
)
from src.bias_detector import BiasDetector


class TestUtils:
    """Tests for utility functions."""
    
    def test_categorize_risk_high(self):
        """Test high risk categorization."""
        assert categorize_risk(0.8) == 'high'
        assert categorize_risk(0.75) == 'high'
    
    def test_categorize_risk_medium(self):
        """Test medium risk categorization."""
        assert categorize_risk(0.5) == 'medium'
        assert categorize_risk(0.45) == 'medium'
    
    def test_categorize_risk_low(self):
        """Test low risk categorization."""
        assert categorize_risk(0.2) == 'low'
        assert categorize_risk(0.1) == 'low'
    
    def test_validate_dataframe_valid(self):
        """Test DataFrame validation with valid data."""
        df = pd.DataFrame({'a': [1, 2, 3], 'b': [4, 5, 6], 'target': [0, 1, 0]})
        is_valid, errors = validate_dataframe(df, target_column='target')
        assert is_valid
        assert len(errors) == 0
    
    def test_validate_dataframe_empty(self):
        """Test DataFrame validation with empty data."""
        df = pd.DataFrame()
        is_valid, errors = validate_dataframe(df)
        assert not is_valid
        assert 'DataFrame is empty' in errors
    
    def test_metrics_tracker(self):
        """Test MetricsTracker class."""
        tracker = MetricsTracker()
        tracker.update({'accuracy': 0.85, 'f1': 0.82})
        
        assert tracker.get('accuracy') == 0.85
        assert tracker.get('nonexistent') is None
        assert len(tracker.get_history()) == 1


class TestDataPreprocessing:
    """Tests for data preprocessing."""
    
    def test_sample_credit_data(self):
        """Test credit sample data generation."""
        data = create_sample_credit_data(100)
        
        assert len(data) == 100
        assert 'default' in data.columns
        assert 'credit_score' in data.columns
        assert 'income' in data.columns
    
    def test_sample_medical_data(self):
        """Test medical sample data generation."""
        data = create_sample_medical_data(100)
        
        assert len(data) == 100
        assert 'heart_disease' in data.columns
        assert 'bmi' in data.columns
    
    def test_sample_hiring_data(self):
        """Test hiring sample data generation."""
        data = create_sample_hiring_data(100)
        
        assert len(data) == 100
        assert 'hired' in data.columns
        assert 'skills_score' in data.columns
    
    def test_preprocessor_fit_transform(self):
        """Test DataPreprocessor fit_transform."""
        data = create_sample_credit_data(100)
        preprocessor = DataPreprocessor()
        
        X, y, feature_names = preprocessor.fit_transform(data, 'default')
        
        assert X.shape[0] == 100
        assert len(y) == 100
        assert len(feature_names) > 0
        assert preprocessor.is_fitted
    
    def test_preprocessor_split(self):
        """Test data splitting."""
        data = create_sample_credit_data(100)
        preprocessor = DataPreprocessor()
        
        X, y, _ = preprocessor.fit_transform(data, 'default')
        X_train, X_test, y_train, y_test = preprocessor.split_data(X, y, test_size=0.2)
        
        assert len(X_train) == 80
        assert len(X_test) == 20


class TestBiasDetector:
    """Tests for bias detection."""
    
    def test_bias_detector_init(self):
        """Test BiasDetector initialization."""
        detector = BiasDetector()
        
        assert 'gender' in detector.protected_attributes
        assert detector.disparity_threshold == 0.1
    
    def test_bias_detector_analyze(self):
        """Test bias analysis."""
        detector = BiasDetector()
        
        # Create test data
        np.random.seed(42)
        y_true = np.random.randint(0, 2, 100)
        y_pred = np.random.randint(0, 2, 100)
        y_prob = np.random.uniform(0, 1, 100)
        protected = pd.DataFrame({
            'gender': np.random.choice(['male', 'female'], 100)
        })
        
        results = detector.analyze(y_true, y_pred, y_prob, protected)
        
        assert 'summary' in results
        assert 'metrics_by_attribute' in results
        assert 'recommendations' in results
    
    def test_bias_detector_group_metrics(self):
        """Test group metric calculation."""
        detector = BiasDetector()
        
        y_true = np.array([1, 1, 0, 0, 1])
        y_pred = np.array([1, 0, 0, 1, 1])
        y_prob = np.array([0.8, 0.3, 0.2, 0.6, 0.9])
        
        metrics = detector._calculate_group_metrics(y_true, y_pred, y_prob)
        
        assert 'positive_rate' in metrics
        assert 'true_positive_rate' in metrics
        assert 'false_positive_rate' in metrics
        assert 0 <= metrics['accuracy'] <= 1


class TestIntegration:
    """Integration tests."""
    
    def test_full_preprocessing_pipeline(self):
        """Test complete preprocessing pipeline."""
        # Generate data
        data = create_sample_credit_data(200)
        
        # Preprocess
        preprocessor = DataPreprocessor()
        X, y, features = preprocessor.fit_transform(data, 'default')
        
        # Split
        X_train, X_test, y_train, y_test = preprocessor.split_data(X, y)
        
        # Validate
        assert X_train.shape[1] == X_test.shape[1]
        assert len(y_train) + len(y_test) == len(y)
        assert preprocessor.get_feature_info()['n_features'] == len(features)


if __name__ == '__main__':
    pytest.main([__file__, '-v'])
