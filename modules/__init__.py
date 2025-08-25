"""
Customer Churn Prediction Modules

This package contains the core modules for customer churn prediction:
- data_preprocessing: Data cleaning and feature engineering
- model_training: Model training with MLflow integration
- model_inference: Model inference and prediction utilities
"""

__version__ = "1.0.0"
__author__ = "Vadiraj Gulur Krishna"

from .data_preprocessing import DataPreprocessor
from .model_training import ModelTrainer
from .model_inference import ModelInference

__all__ = ['DataPreprocessor', 'ModelTrainer', 'ModelInference']