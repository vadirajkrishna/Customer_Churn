import os
from dotenv import load_dotenv

load_dotenv()

class Config:
    # MLflow Configuration
    MLFLOW_TRACKING_URI = os.getenv('MLFLOW_TRACKING_URI', 'file:./mlruns')
    MLFLOW_EXPERIMENT_NAME = os.getenv('MLFLOW_EXPERIMENT_NAME', 'customer_churn_prediction')
    
    # Model Configuration
    MODEL_NAME = os.getenv('MODEL_NAME', 'best_model.pkl')
    MODEL_VERSION = os.getenv('MODEL_VERSION', '1')
    MODEL_PATH = os.getenv('MODEL_PATH', './models')
    
    # Data Configuration
    DATA_PATH = os.getenv('DATA_PATH', './data/customer_churn_dataset-testing-master.csv')
    
    # Flask Configuration
    FLASK_HOST = os.getenv('FLASK_HOST', '0.0.0.0')
    FLASK_PORT = int(os.getenv('FLASK_PORT', 5001))
    FLASK_DEBUG = os.getenv('FLASK_DEBUG', 'False').lower() == 'true'
    
    # Azure Configuration (for deployment)
    AZURE_STORAGE_CONNECTION_STRING = os.getenv('AZURE_STORAGE_CONNECTION_STRING', '')
    AZURE_CONTAINER_NAME = os.getenv('AZURE_CONTAINER_NAME', 'models')
    
    # Feature columns (based on your new dataset)
    FEATURE_COLUMNS = [
        'age', 'gender', 'tenure', 'usage_frequency', 'support_calls', 
        'payment_delay', 'subscription_type', 'contract_length', 'total_spend', 
        'last_interaction'
    ]
    
    # Original column names as they appear in your dataset
    ORIGINAL_COLUMNS = [
        'CustomerID', 'Age', 'Gender', 'Tenure', 'Usage_Frequency', 
        'Support_Calls', 'Payment_Delay', 'Subscription_Type', 
        'Contract_Length', 'Total_Spend', 'Last_Interaction', 'Churn'
    ]
    
    TARGET_COLUMN = 'churn'
    ID_COLUMN = 'customerid'