"""
Data Preprocessing Module for Explainable AI System.
Handles data loading, cleaning, feature engineering, and preparation.
"""

import logging
from typing import Tuple, List, Optional, Dict, Any
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, LabelEncoder, OneHotEncoder
from sklearn.impute import SimpleImputer
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline


logger = logging.getLogger('ExplainableAI')


class DataPreprocessor:
    """
    Comprehensive data preprocessing for ML pipelines.
    
    Handles:
    - Missing value imputation
    - Categorical encoding
    - Feature scaling
    - Train/test splitting
    - Feature type detection
    """
    
    def __init__(self, config: dict = None):
        """
        Initialize preprocessor.
        
        Args:
            config: Configuration dictionary.
        """
        self.config = config or {}
        self.feature_names = None
        self.target_name = None
        self.categorical_columns = []
        self.numerical_columns = []
        self.preprocessor = None
        self.label_encoder = None
        self.is_fitted = False
    
    def detect_column_types(
        self,
        df: pd.DataFrame,
        target: str = None
    ) -> Tuple[List[str], List[str]]:
        """
        Automatically detect numerical and categorical columns.
        
        Args:
            df: Input DataFrame.
            target: Target column to exclude.
            
        Returns:
            Tuple of (numerical_columns, categorical_columns).
        """
        numerical = []
        categorical = []
        
        for col in df.columns:
            if col == target:
                continue
            
            if df[col].dtype in ['int64', 'float64']:
                # Check if actually categorical (few unique values)
                if df[col].nunique() < 10:
                    categorical.append(col)
                else:
                    numerical.append(col)
            else:
                categorical.append(col)
        
        self.numerical_columns = numerical
        self.categorical_columns = categorical
        
        logger.info(f"Detected {len(numerical)} numerical, {len(categorical)} categorical columns")
        
        return numerical, categorical
    
    def create_preprocessor(self) -> ColumnTransformer:
        """
        Create sklearn preprocessing pipeline.
        
        Returns:
            ColumnTransformer for preprocessing.
        """
        # Numerical pipeline
        numerical_pipeline = Pipeline([
            ('imputer', SimpleImputer(strategy='median')),
            ('scaler', StandardScaler())
        ])
        
        # Categorical pipeline
        categorical_pipeline = Pipeline([
            ('imputer', SimpleImputer(strategy='constant', fill_value='missing')),
            ('encoder', OneHotEncoder(handle_unknown='ignore', sparse_output=False))
        ])
        
        # Combine transformers
        self.preprocessor = ColumnTransformer(
            transformers=[
                ('num', numerical_pipeline, self.numerical_columns),
                ('cat', categorical_pipeline, self.categorical_columns)
            ],
            remainder='passthrough'
        )
        
        return self.preprocessor
    
    def fit_transform(
        self,
        df: pd.DataFrame,
        target: str
    ) -> Tuple[np.ndarray, np.ndarray, List[str]]:
        """
        Fit preprocessor and transform data.
        
        Args:
            df: Input DataFrame.
            target: Target column name.
            
        Returns:
            Tuple of (X_transformed, y, feature_names).
        """
        self.target_name = target
        
        # Separate features and target
        X = df.drop(columns=[target])
        y = df[target].values
        
        # Detect column types
        self.detect_column_types(df, target)
        
        # Create and fit preprocessor
        self.create_preprocessor()
        X_transformed = self.preprocessor.fit_transform(X)
        
        # Get feature names after transformation
        self.feature_names = self._get_feature_names()
        
        # Encode target if categorical
        if y.dtype == 'object':
            self.label_encoder = LabelEncoder()
            y = self.label_encoder.fit_transform(y)
        
        self.is_fitted = True
        
        logger.info(f"Preprocessed data: {X_transformed.shape[0]} samples, {X_transformed.shape[1]} features")
        
        return X_transformed, y, self.feature_names
    
    def transform(self, df: pd.DataFrame) -> np.ndarray:
        """
        Transform new data using fitted preprocessor.
        
        Args:
            df: Input DataFrame.
            
        Returns:
            Transformed feature array.
        """
        if not self.is_fitted:
            raise ValueError("Preprocessor not fitted. Call fit_transform first.")
        
        X = df.drop(columns=[self.target_name], errors='ignore')
        return self.preprocessor.transform(X)
    
    def _get_feature_names(self) -> List[str]:
        """Get feature names after transformation."""
        feature_names = []
        
        # Numerical features (keep original names)
        feature_names.extend(self.numerical_columns)
        
        # Categorical features (get encoded names from OneHotEncoder)
        if self.categorical_columns:
            cat_encoder = self.preprocessor.named_transformers_['cat'].named_steps['encoder']
            cat_features = cat_encoder.get_feature_names_out(self.categorical_columns)
            feature_names.extend(cat_features.tolist())
        
        return feature_names
    
    def split_data(
        self,
        X: np.ndarray,
        y: np.ndarray,
        test_size: float = 0.2,
        random_state: int = 42
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """
        Split data into train and test sets.
        
        Args:
            X: Feature array.
            y: Target array.
            test_size: Proportion for test set.
            random_state: Random seed.
            
        Returns:
            Tuple of (X_train, X_test, y_train, y_test).
        """
        return train_test_split(
            X, y,
            test_size=test_size,
            random_state=random_state,
            stratify=y if len(np.unique(y)) > 1 else None
        )
    
    def get_feature_info(self) -> Dict[str, Any]:
        """Get information about features."""
        return {
            'numerical_columns': self.numerical_columns,
            'categorical_columns': self.categorical_columns,
            'feature_names': self.feature_names,
            'n_features': len(self.feature_names) if self.feature_names else 0
        }


def create_sample_credit_data(n_samples: int = 1000) -> pd.DataFrame:
    """
    Create sample credit risk dataset for demonstration.
    
    Args:
        n_samples: Number of samples to generate.
        
    Returns:
        DataFrame with credit risk features.
    """
    np.random.seed(42)
    
    data = {
        'age': np.random.randint(18, 70, n_samples),
        'income': np.random.lognormal(10.5, 0.5, n_samples).astype(int),
        'employment_years': np.random.randint(0, 40, n_samples),
        'loan_amount': np.random.lognormal(10, 0.8, n_samples).astype(int),
        'credit_score': np.random.randint(300, 850, n_samples),
        'debt_to_income': np.random.uniform(0.1, 0.6, n_samples),
        'previous_defaults': np.random.choice([0, 1, 2, 3], n_samples, p=[0.7, 0.2, 0.08, 0.02]),
        'education': np.random.choice(['high_school', 'bachelors', 'masters', 'phd'], n_samples),
        'employment_type': np.random.choice(['full_time', 'part_time', 'self_employed', 'unemployed'], n_samples),
        'home_ownership': np.random.choice(['own', 'rent', 'mortgage'], n_samples),
        'gender': np.random.choice(['male', 'female'], n_samples)
    }
    
    df = pd.DataFrame(data)
    
    # Generate target based on features (with some noise)
    risk_score = (
        (df['credit_score'] < 600).astype(int) * 0.3 +
        (df['debt_to_income'] > 0.4).astype(int) * 0.2 +
        (df['previous_defaults'] > 0).astype(int) * 0.3 +
        (df['employment_type'] == 'unemployed').astype(int) * 0.2
    )
    
    df['default'] = (risk_score + np.random.uniform(-0.1, 0.1, n_samples) > 0.3).astype(int)
    
    return df


def create_sample_medical_data(n_samples: int = 1000) -> pd.DataFrame:
    """
    Create sample medical diagnosis dataset.
    
    Args:
        n_samples: Number of samples to generate.
        
    Returns:
        DataFrame with medical features.
    """
    np.random.seed(42)
    
    data = {
        'age': np.random.randint(18, 85, n_samples),
        'bmi': np.random.normal(26, 5, n_samples).clip(15, 50),
        'blood_pressure_systolic': np.random.normal(120, 15, n_samples).clip(90, 180),
        'blood_pressure_diastolic': np.random.normal(80, 10, n_samples).clip(60, 120),
        'cholesterol': np.random.normal(200, 40, n_samples).clip(100, 350),
        'glucose': np.random.normal(100, 25, n_samples).clip(60, 250),
        'smoking': np.random.choice(['never', 'former', 'current'], n_samples),
        'exercise_frequency': np.random.choice(['none', 'light', 'moderate', 'heavy'], n_samples),
        'family_history': np.random.choice([0, 1], n_samples, p=[0.7, 0.3]),
        'gender': np.random.choice(['male', 'female'], n_samples),
        'race': np.random.choice(['white', 'black', 'asian', 'hispanic', 'other'], n_samples)
    }
    
    df = pd.DataFrame(data)
    
    # Generate target (heart disease risk)
    risk_score = (
        (df['age'] > 55).astype(int) * 0.2 +
        (df['bmi'] > 30).astype(int) * 0.15 +
        (df['blood_pressure_systolic'] > 140).astype(int) * 0.2 +
        (df['cholesterol'] > 240).astype(int) * 0.15 +
        (df['smoking'] == 'current').astype(int) * 0.2 +
        df['family_history'] * 0.1
    )
    
    df['heart_disease'] = (risk_score + np.random.uniform(-0.1, 0.1, n_samples) > 0.35).astype(int)
    
    return df


def create_sample_hiring_data(n_samples: int = 1000) -> pd.DataFrame:
    """
    Create sample hiring decision dataset.
    
    Args:
        n_samples: Number of samples to generate.
        
    Returns:
        DataFrame with hiring features.
    """
    np.random.seed(42)
    
    data = {
        'years_experience': np.random.randint(0, 25, n_samples),
        'education_level': np.random.choice(['high_school', 'bachelors', 'masters', 'phd'], n_samples),
        'skills_score': np.random.randint(1, 100, n_samples),
        'interview_score': np.random.randint(1, 10, n_samples),
        'references_score': np.random.randint(1, 10, n_samples),
        'previous_companies': np.random.randint(0, 10, n_samples),
        'certifications': np.random.randint(0, 5, n_samples),
        'age': np.random.randint(22, 60, n_samples),
        'gender': np.random.choice(['male', 'female'], n_samples),
        'university_tier': np.random.choice(['tier1', 'tier2', 'tier3', 'other'], n_samples)
    }
    
    df = pd.DataFrame(data)
    
    # Generate target (hiring decision)
    hire_score = (
        (df['skills_score'] / 100) * 0.3 +
        (df['interview_score'] / 10) * 0.3 +
        (df['years_experience'] / 25) * 0.2 +
        (df['references_score'] / 10) * 0.2
    )
    
    df['hired'] = (hire_score + np.random.uniform(-0.1, 0.1, n_samples) > 0.5).astype(int)
    
    return df
