"""
Example script showing how to use the updated customer churn prediction system
with the new data structure: ['CustomerID', 'Age', 'Gender', 'Tenure', 
'Usage_Frequency', 'Support_Calls', 'Payment_Delay', 'Subscription_Type', 
'Contract_Length', 'Total_Spend', 'Last_Interaction', 'Churn']
"""

import pandas as pd
import numpy as np
from modules.data_preprocessing import DataPreprocessor
from modules.model_training import ModelTrainer
from modules.model_inference import ModelInference
import requests
import json

def load_your_data():
    """
    Replace this function with code to load your actual dataset
    Expected columns: ['CustomerID', 'Age', 'Gender', 'Tenure', 'Usage_Frequency', 
                      'Support_Calls', 'Payment_Delay', 'Subscription_Type', 
                      'Contract_Length', 'Total_Spend', 'Last_Interaction', 'Churn']
    """
    
    # Example: Loading from CSV
    # df = pd.read_csv('your_churn_data.csv')
    # return df
    
    # For demonstration, create sample data
    np.random.seed(42)
    n_samples = 500
    
    data = {
        'CustomerID': [f'CUST_{i:06d}' for i in range(1, n_samples + 1)],
        'Age': np.random.randint(18, 70, n_samples),
        'Gender': np.random.choice(['Male', 'Female'], n_samples),
        'Tenure': np.random.randint(1, 60, n_samples),
        'Usage_Frequency': np.random.randint(1, 50, n_samples),
        'Support_Calls': np.random.poisson(2, n_samples),
        'Payment_Delay': np.random.exponential(1, n_samples).astype(int),
        'Subscription_Type': np.random.choice(['Basic', 'Standard', 'Premium'], n_samples),
        'Contract_Length': np.random.choice(['Month-to-month', '1 Year', '2 Year'], n_samples),
        'Total_Spend': np.random.uniform(50, 2000, n_samples).round(2),
        'Last_Interaction': pd.date_range(start='2023-01-01', end='2024-01-01', periods=n_samples).strftime('%Y-%m-%d'),
        'Churn': np.random.choice([0, 1], n_samples)
    }
    
    return pd.DataFrame(data)

def preprocessing_example():
    """Demonstrate data preprocessing with new column structure"""
    print("=== Data Preprocessing Example ===")
    
    # Load data
    df = load_your_data()
    print(f"Original data shape: {df.shape}")
    print(f"Original columns: {list(df.columns)}")
    print("\nFirst few rows:")
    print(df.head())
    
    # Initialize preprocessor
    preprocessor = DataPreprocessor()
    
    # Show preprocessing steps
    print("\n1. Data Cleaning...")
    df_clean = preprocessor.clean_data(df)
    print(f"After cleaning: {df_clean.shape}")
    
    print("\n2. Feature Engineering...")
    df_features = preprocessor.engineer_features(df_clean)
    print(f"After feature engineering: {df_features.shape}")
    print(f"New columns added: {set(df_features.columns) - set(df_clean.columns)}")
    
    print("\n3. Complete preprocessing pipeline...")
    df_processed = preprocessor.preprocess_pipeline(df, target_col='churn', fit=True)
    print(f"Final processed shape: {df_processed.shape}")
    
    return preprocessor, df_processed

def training_example():
    """Demonstrate model training with new data structure"""
    print("\n=== Model Training Example ===")
    
    # Load and preprocess data
    df = load_your_data()
    preprocessor = DataPreprocessor()
    
    # Prepare train-test split
    X_train, X_test, y_train, y_test = preprocessor.prepare_train_test_split(
        df, target_col='churn', test_size=0.2, random_state=42
    )
    
    print(f"Training set: {X_train.shape}")
    print(f"Test set: {X_test.shape}")
    print(f"Feature columns: {list(X_train.columns)}")
    
    # Train models
    trainer = ModelTrainer()
    results = trainer.train_all_models(X_train, X_test, y_train, y_test)
    
    print(f"\nBest model: {trainer.best_model_name}")
    print(f"Best F1 score: {trainer.best_score:.4f}")
    
    return trainer, preprocessor

def inference_example():
    """Demonstrate inference with new data structure"""
    print("\n=== Inference Example ===")
    
    # Sample customer data with new structure
    sample_customer = {
        
            # 'customerid': 'CUST_999999',
            'age': 35,
            'gender': 'Male',
            'tenure': 24,
            'usage_frequency': 15,
            'support_calls': 3,
            'payment_delay': 2,
            'subscription_type': 'Premium',
            'contract_length': '1 Year',
            'total_spend': 1250.50,
            'last_interaction': 138
        
    }
    
    print("Sample customer data:")
    for key, value in sample_customer.items():
        print(f"  {key}: {value}")
    
    # Initialize inference engine (assuming models are trained and saved)
    inference_engine = ModelInference()
    
    # Load saved model and preprocessor (if available)
    try:
        inference_engine.load_model('./models/best_model.pkl')
        inference_engine.load_preprocessor('./models/preprocessor.pkl')
        
        # Make prediction
        result = inference_engine.predict_single(sample_customer)
        
        print(f"\nPrediction Results:")
        print(f"  Prediction: {result['prediction_label']}")
        print(f"  Churn Probability: {result['churn_probability']:.3f}")
        print(f"  Confidence: {result['confidence_score']:.3f}")
        
        # Get explanation
        explanation = inference_engine.explain_prediction(sample_customer, top_features=5)
        print(f"\nTop 5 Important Features:")
        for i, feature in enumerate(explanation.get('top_influential_features', [])[:5]):
            print(f"  {i+1}. {feature.get('feature', 'N/A')}: {feature.get('importance', 0):.3f}")
    
    except Exception as e:
        print(f"Model/Preprocessor not found: {e}")
        print("Please run training first: python train.py")

def api_client_example():
    """Demonstrate API usage with new data structure"""
    print("\n=== API Client Example ===")
    
    base_url = "http://localhost:5001"
    
    # Sample customer data
    customer_data = {
        'customerid': 'CUST_123456',
        'age': 42,
        'gender': 'Female',
        'tenure': 18,
        'usage_frequency': 22,
        'support_calls': 1,
        'payment_delay': 0,
        'subscription_type': 'Standard',
        'contract_length': '1 Year',
        'total_spend': 890.25,
        'last_interaction': 200
    }
    
    request_json = {k: v for k, v in customer_data.items() if k != "customerid"}


    try:
        # Health check
        health_response = requests.get(f"{base_url}/health")
        print(f"API Health: {health_response.status_code}")
        
        if health_response.status_code == 200:
            health_data = health_response.json()
            print(f"API Status: {health_data.get('status', 'Unknown')}")
        
        # Make prediction
        prediction_response = requests.post(
            f"{base_url}/predict",
            headers={'Content-Type': 'application/json'},
            data=json.dumps(request_json)
        )
        
        if prediction_response.status_code == 200:
            prediction_result = prediction_response.json()
            pred = prediction_result['prediction']
            
            print(f"\nAPI Prediction Results:")
            print(f"  Customer ID: {customer_data['customerid']}")
            print(f"  Prediction: {pred['prediction_label']}")
            print(f"  Churn Probability: {pred['churn_probability']:.3f}")
            print(f"  Confidence: {pred['confidence_score']:.3f}")
        else:
            print(f"API Error: {prediction_response.status_code}")
            print(prediction_response.text)
    
    except requests.exceptions.ConnectionError:
        print("API not running. Start it with: python app.py")
    except Exception as e:
        print(f"API request error: {e}")

def batch_prediction_example():
    """Demonstrate batch prediction with multiple customers"""
    print("\n=== Batch Prediction Example ===")
    
    # Sample batch of customers
    customers = [
        {
            'customerid': 'CUST_001',
            'age': 35,
            'gender': 'Male',
            'tenure': 24,
            'usage_frequency': 15,
            'support_calls': 40,
            'payment_delay': 50,
            'subscription_type': 'premium',
            'contract_length': '1 year',
            'total_spend': 1250.50,
            'last_interaction': 620
        },
        {
            'customerid': 'CUST_002',
            'age': 50,
            'gender': 'Female',
            'tenure': 36,
            'usage_frequency': 30,
            'support_calls': 40,
            'payment_delay': 0,
            'subscription_type': 'premium',
            'contract_length': '2 Year',
            'total_spend': 1800.0,
            'last_interaction': 620
        }
    ]
    
    json_requests = [
        {k: v for k, v in customer.items() if k != "customerid"}
        for customer in customers
    ]   

    try:
        base_url = "http://localhost:5001"
        response = requests.post(
            f"{base_url}/predict/batch",
            headers={'Content-Type': 'application/json'},
            data=json.dumps(json_requests)
        )
        
        if response.status_code == 200:
            results = response.json()
            print(f"Processed {results['count']} customers:")
            
            for i, (customer, prediction) in enumerate(zip(customers, results['predictions'])):
                print(f"\nCustomer {i+1} ({customer['customerid']}):")
                print(f"  Age: {customer['age']}, Tenure: {customer['tenure']}, Support Calls: {customer['support_calls']}")
                print(f"  Prediction: {prediction['prediction_label']}")
                print(f"  Churn Risk: {prediction['churn_probability']:.3f}")
        else:
            print(f"Batch prediction error: {response.status_code}")
    
    except requests.exceptions.ConnectionError:
        print("API not running. Start it with: python app.py")

def main():
    """Run all examples"""
    print("Customer Churn Prediction - Usage Examples")
    print("=" * 50)
    
    # 1. Data preprocessing
    # preprocessing_example()
    
    # 2. Model training (uncomment to run)
    # training_example()
    
    # 3. Local inference
    inference_example()
    
    # 4. API client
    api_client_example()
    
    # 5. Batch prediction
    batch_prediction_example()
    
    print("\n" + "=" * 50)
    print("Examples completed!")
    print("\nTo get started:")
    print("1. Run: python train.py (to train models)")
    print("2. Run: python app.py (to start API)")
    print("3. Use the API examples above")

if __name__ == "__main__":
    main()