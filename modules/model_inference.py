import pandas as pd
import numpy as np
import joblib
import mlflow
import mlflow.sklearn
import logging
from typing import Dict, List, Union
from config import Config
from modules.data_preprocessing import DataPreprocessor

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

class ModelInference:
    def __init__(self, model_path=None, preprocessor_path=None):
        self.model = None
        self.preprocessor = DataPreprocessor()
        self.model_loaded = False
        self.preprocessor_loaded = False
        
        if model_path:
            self.load_model(model_path)
        
        if preprocessor_path:
            self.load_preprocessor(preprocessor_path)
    
    def load_model(self, model_path):
        """Load trained model from disk"""
        try:
            self.model = joblib.load(model_path)
            self.model_loaded = True
            logger.info(f"Model loaded successfully from {model_path}")
            return True
        except Exception as e:
            logger.error(f"Error loading model from {model_path}: {str(e)}")
            return False
    
    def load_model_from_mlflow(self, model_name, model_version=None):
        """Load model from MLflow registry"""
        try:
            mlflow.set_tracking_uri(Config.MLFLOW_TRACKING_URI)
            
            if model_version:
                model_uri = f"models:/{model_name}/{model_version}"
            else:
                model_uri = f"models:/{model_name}/latest"
            
            self.model = mlflow.sklearn.load_model(model_uri)
            self.model_loaded = True
            logger.info(f"Model loaded from MLflow: {model_uri}")
            return True
        except Exception as e:
            logger.error(f"Error loading model from MLflow: {str(e)}")
            return False
    
    def load_preprocessor(self, preprocessor_path):
        """Load preprocessor from disk"""
        try:
            self.preprocessor.load_preprocessor(preprocessor_path)
            self.preprocessor_loaded = True
            logger.info(f"Preprocessor loaded successfully from {preprocessor_path}")
            return True
        except Exception as e:
            logger.error(f"Error loading preprocessor from {preprocessor_path}: {str(e)}")
            return False
    
    def validate_input(self, data: Union[Dict, pd.DataFrame]) -> pd.DataFrame:
        """Validate and convert input data to DataFrame"""
        logger.info("Validating the input")
        if isinstance(data, dict):
            # Single prediction
            df = pd.DataFrame([data])
        elif isinstance(data, pd.DataFrame):
            df = data.copy()
        elif isinstance(data, list):
            # Multiple predictions
            df = pd.DataFrame(data)
        else:
            raise ValueError("Input data must be dict, list, or pandas DataFrame")
        
        return df
    
    def preprocess_input(self, data: pd.DataFrame) -> pd.DataFrame:
        """Preprocess input data for prediction"""
        if not self.preprocessor_loaded:
            logger.warning("Preprocessor not loaded, using basic preprocessing")
            # Basic preprocessing without fitted transformers
            return self._basic_preprocess(data)
        
        try:
            # Use fitted preprocessor
            processed_data = self.preprocessor.preprocess_pipeline(
                data, target_col=None, fit=False
            )
            return processed_data
        except Exception as e:
            logger.error(f"Error in preprocessing: {str(e)}")
            logger.info("Falling back to basic preprocessing")
            return self._basic_preprocess(data)
    
    def _basic_preprocess(self, data: pd.DataFrame) -> pd.DataFrame:
        """Basic preprocessing for when fitted preprocessor is not available"""
        df = data.copy()
        
        # Handle missing values
        df = df.fillna(method='ffill').fillna(method='bfill')
        
        # Convert total_charges to numeric
        if 'total_charges' in df.columns:
            df['total_charges'] = pd.to_numeric(df['total_charges'], errors='coerce')
            df['total_charges'] = df['total_charges'].fillna(df['total_charges'].median())
        
        # Basic categorical encoding (for demonstration)
        categorical_cols = df.select_dtypes(include=['object']).columns
        for col in categorical_cols:
            df[col] = pd.Categorical(df[col]).codes
        
        return df
    
    def predict(self, data: Union[Dict, List, pd.DataFrame]) -> Dict:
        """Make predictions on input data"""
        if not self.model_loaded:
            raise ValueError("Model not loaded. Please load a model before making predictions.")
        
        try:
            # Validate and convert input
            logger.info(f"Processing samples for prediction 1111")
            df = self.validate_input(data)
            logger.info(f"Processing {len(df)} samples for prediction")
            
            # Preprocess data
            processed_df = self.preprocess_input(df)
            
            # Make predictions
            predictions = self.model.predict(processed_df)
            prediction_probabilities = self.model.predict_proba(processed_df)
            
            # Format results
            results = {
                'predictions': predictions.tolist(),
                'probabilities': prediction_probabilities.tolist(),
                'churn_probability': prediction_probabilities[:, 1].tolist(),
                'no_churn_probability': prediction_probabilities[:, 0].tolist(),
                'prediction_labels': ['Churn' if p == 1 else 'No Churn' for p in predictions]
            }
            
            # Add confidence scores
            confidence_scores = np.max(prediction_probabilities, axis=1)
            results['confidence_scores'] = confidence_scores.tolist()
            
            logger.info(f"Predictions completed successfully")
            return results
            
        except Exception as e:
            logger.error(f"Error during prediction: {str(e)}")
            raise e
    
    def predict_single(self, data: Dict) -> Dict:
        """Make prediction for a single sample"""
        print("Hereherehere")
        logger.info("Predict Single!!!")
        result = self.predict(data)
        
        # Return single prediction result
        single_result = {
            'prediction': result['predictions'][0],
            'churn_probability': result['churn_probability'][0],
            'no_churn_probability': result['no_churn_probability'][0],
            'prediction_label': result['prediction_labels'][0],
            'confidence_score': result['confidence_scores'][0]
        }
        
        return single_result
    
    def batch_predict(self, data_list: List[Dict]) -> List[Dict]:
        """Make predictions for multiple samples"""
        result = self.predict(data_list)
        
        # Format as list of individual results
        batch_results = []
        for i in range(len(result['predictions'])):
            single_result = {
                'prediction': result['predictions'][i],
                'churn_probability': result['churn_probability'][i],
                'no_churn_probability': result['no_churn_probability'][i],
                'prediction_label': result['prediction_labels'][i],
                'confidence_score': result['confidence_scores'][i]
            }
            batch_results.append(single_result)
        
        return batch_results
    
    def get_feature_importance(self, feature_names=None):
        """Get feature importance from the loaded model"""
        if not self.model_loaded:
            raise ValueError("Model not loaded")
        
        if not hasattr(self.model, 'feature_importances_'):
            return {"message": "Model does not support feature importance"}
        
        importances = self.model.feature_importances_
        
        if feature_names is None:
            feature_names = [f"feature_{i}" for i in range(len(importances))]
        
        feature_importance = pd.DataFrame({
            'feature': feature_names,
            'importance': importances
        }).sort_values('importance', ascending=False)
        
        return feature_importance.to_dict('records')
    
    def explain_prediction(self, data: Dict, top_features=5):
        """Provide explanation for a single prediction"""
        if not self.model_loaded:
            raise ValueError("Model not loaded")
        
        # Make prediction
        prediction_result = self.predict_single(data)
        
        # Get feature importance
        try:
            df = self.validate_input(data)
            processed_df = self.preprocess_input(df)
            feature_importance = self.get_feature_importance(processed_df.columns.tolist())
            
            explanation = {
                'prediction_result': prediction_result,
                'top_influential_features': feature_importance[:top_features],
                'input_features': data
            }
            
            return explanation
        except Exception as e:
            logger.warning(f"Could not generate explanation: {str(e)}")
            return {'prediction_result': prediction_result}
    
    def health_check(self):
        """Check if the inference system is ready"""
        status = {
            'model_loaded': self.model_loaded,
            'preprocessor_loaded': self.preprocessor_loaded,
            'ready_for_inference': self.model_loaded
        }
        
        if self.model_loaded:
            status['model_type'] = type(self.model).__name__
        
        return status