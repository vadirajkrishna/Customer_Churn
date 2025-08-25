import pandas as pd
import numpy as np
import mlflow
import mlflow.sklearn
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, roc_auc_score
from sklearn.metrics import classification_report, confusion_matrix
import joblib
import os
import logging
from config import Config

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

class ModelTrainer:
    def __init__(self):
        self.models = {
            'random_forest': RandomForestClassifier(
                n_estimators=100, 
                random_state=42, 
                max_depth=10,
                min_samples_split=5
            ),
            'gradient_boosting': GradientBoostingClassifier(
                n_estimators=100, 
                random_state=42,
                max_depth=6,
                learning_rate=0.1
            ),
            'logistic_regression': LogisticRegression(
                random_state=42, 
                max_iter=1000,
                C=1.0
            )
        }
        self.best_model = None
        self.best_model_name = None
        self.best_score = 0
    
    def evaluate_model(self, model, X_test, y_test):
        """Evaluate model performance"""
        y_pred = model.predict(X_test)
        y_pred_proba = model.predict_proba(X_test)[:, 1]
        
        metrics = {
            'accuracy': accuracy_score(y_test, y_pred),
            'precision': precision_score(y_test, y_pred),
            'recall': recall_score(y_test, y_pred),
            'f1_score': f1_score(y_test, y_pred),
            'roc_auc': roc_auc_score(y_test, y_pred_proba)
        }
        
        return metrics, y_pred, y_pred_proba
    
    def train_single_model(self, model_name, model, X_train, X_test, y_train, y_test):
        """Train a single model with MLflow tracking"""
        
        with mlflow.start_run(run_name=f"{model_name}_training") as run:
            logger.info(f"Training {model_name}")
            
            # Train the model
            model.fit(X_train, y_train)
            
            # Evaluate the model
            metrics, y_pred, y_pred_proba = self.evaluate_model(model, X_test, y_test)
            
            # Log parameters
            if hasattr(model, 'get_params'):
                params = model.get_params()
                for param_name, param_value in params.items():
                    mlflow.log_param(param_name, param_value)
            
            # Log metrics
            for metric_name, metric_value in metrics.items():
                mlflow.log_metric(metric_name, metric_value)
            
            # Log feature importance if available
            if hasattr(model, 'feature_importances_'):
                feature_importance = pd.DataFrame({
                    'feature': X_train.columns,
                    'importance': model.feature_importances_
                }).sort_values('importance', ascending=False)
                
                # Save feature importance plot
                import matplotlib.pyplot as plt
                plt.figure(figsize=(10, 8))
                plt.barh(feature_importance['feature'][:15], feature_importance['importance'][:15])
                plt.title(f'Top 15 Feature Importances - {model_name}')
                plt.xlabel('Importance')
                plt.tight_layout()
                plt.savefig(f'feature_importance_{model_name}.png')
                mlflow.log_artifact(f'feature_importance_{model_name}.png')
                plt.close()
            
            # Log model
            mlflow.sklearn.log_model(
                sk_model=model,
                artifact_path="model",
                registered_model_name=f"churn_{model_name}"
            )
            
            # Log classification report
            report = classification_report(y_test, y_pred, output_dict=True)
            mlflow.log_dict(report, "classification_report.json")
            
            logger.info(f"{model_name} - Accuracy: {metrics['accuracy']:.4f}, "
                       f"F1: {metrics['f1_score']:.4f}, ROC-AUC: {metrics['roc_auc']:.4f}")
            
            return model, metrics, run.info.run_id
    
    def train_all_models(self, X_train, X_test, y_train, y_test):
        """Train all models and track with MLflow"""
        
        # Set up MLflow
        mlflow.set_tracking_uri(Config.MLFLOW_TRACKING_URI)
        mlflow.set_experiment(Config.MLFLOW_EXPERIMENT_NAME)
        
        results = {}
        
        for model_name, model in self.models.items():
            try:
                trained_model, metrics, run_id = self.train_single_model(
                    model_name, model, X_train, X_test, y_train, y_test
                )
                
                results[model_name] = {
                    'model': trained_model,
                    'metrics': metrics,
                    'run_id': run_id
                }
                
                # Track best model
                if metrics['f1_score'] > self.best_score:
                    self.best_score = metrics['f1_score']
                    self.best_model = trained_model
                    self.best_model_name = model_name
                
            except Exception as e:
                logger.error(f"Error training {model_name}: {str(e)}")
                continue
        
        logger.info(f"Best model: {self.best_model_name} with F1-score: {self.best_score:.4f}")
        return results
    
    def hyperparameter_tuning(self, model_name, X_train, X_test, y_train, y_test):
        """Perform hyperparameter tuning for a specific model"""
        from sklearn.model_selection import GridSearchCV
        
        param_grids = {
            'random_forest': {
                'n_estimators': [50, 100, 200],
                'max_depth': [5, 10, 15, None],
                'min_samples_split': [2, 5, 10]
            },
            'gradient_boosting': {
                'n_estimators': [50, 100, 200],
                'max_depth': [3, 6, 9],
                'learning_rate': [0.01, 0.1, 0.2]
            },
            'logistic_regression': {
                'C': [0.1, 1.0, 10.0],
                'penalty': ['l1', 'l2'],
                'solver': ['liblinear', 'saga']
            }
        }
        
        if model_name not in param_grids:
            logger.error(f"No parameter grid defined for {model_name}")
            return None
        
        with mlflow.start_run(run_name=f"{model_name}_hyperparameter_tuning"):
            logger.info(f"Starting hyperparameter tuning for {model_name}")
            
            base_model = self.models[model_name]
            param_grid = param_grids[model_name]
            
            # Perform grid search
            grid_search = GridSearchCV(
                base_model,
                param_grid,
                cv=5,
                scoring='f1',
                n_jobs=-1,
                verbose=1
            )
            
            grid_search.fit(X_train, y_train)
            
            # Get best model
            best_model = grid_search.best_estimator_
            
            # Evaluate best model
            metrics, y_pred, y_pred_proba = self.evaluate_model(best_model, X_test, y_test)
            
            # Log best parameters
            for param_name, param_value in grid_search.best_params_.items():
                mlflow.log_param(f"best_{param_name}", param_value)
            
            # Log metrics
            for metric_name, metric_value in metrics.items():
                mlflow.log_metric(metric_name, metric_value)
            
            mlflow.log_metric("cv_best_score", grid_search.best_score_)
            
            # Log tuned model
            mlflow.sklearn.log_model(
                sk_model=best_model,
                artifact_path="tuned_model",
                registered_model_name=f"churn_{model_name}_tuned"
            )
            
            logger.info(f"Best parameters for {model_name}: {grid_search.best_params_}")
            logger.info(f"Best CV score: {grid_search.best_score_:.4f}")
            logger.info(f"Test F1 score: {metrics['f1_score']:.4f}")
            
            return best_model, metrics
    
    def save_best_model(self, path=None):
        """Save the best model to disk"""
        if self.best_model is None:
            logger.error("No trained model found to save")
            return False
        
        if path is None:
            os.makedirs(Config.MODEL_PATH, exist_ok=True)
            path = os.path.join(Config.MODEL_PATH, f"best_model_{self.best_model_name}.pkl")
        
        try:
            joblib.dump(self.best_model, path)
            logger.info(f"Best model ({self.best_model_name}) saved to {path}")
            return True
        except Exception as e:
            logger.error(f"Error saving model: {str(e)}")
            return False
    
    def load_model(self, path):
        """Load a model from disk"""
        try:
            model = joblib.load(path)
            logger.info(f"Model loaded from {path}")
            return model
        except Exception as e:
            logger.error(f"Error loading model: {str(e)}")
            return None
    
    def get_model_info(self):
        """Get information about the best model"""
        if self.best_model is None:
            return None
        
        info = {
            'model_name': self.best_model_name,
            'model_type': type(self.best_model).__name__,
            'best_score': self.best_score,
            'parameters': self.best_model.get_params() if hasattr(self.best_model, 'get_params') else {}
        }
        
        return info