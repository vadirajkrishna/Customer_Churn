import pandas as pd
import os
import logging
from modules.data_preprocessing import DataPreprocessor
from modules.model_training import ModelTrainer
from config import Config

# Setup logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

def create_sample_data():
    """Create sample churn dataset with the new column structure
    use this if you do not have a data to build and test the model
    """
    import numpy as np
    np.random.seed(42)
    
    n_samples = 1000
    
    # Generate sample data with the new column structure
    data = {
        'CustomerID': [f'CUST_{i:06d}' for i in range(1, n_samples + 1)],
        'Age': np.random.randint(18, 70, n_samples),
        'Gender': np.random.choice(['Male', 'Female'], n_samples),
        'Tenure': np.random.randint(1, 60, n_samples),  # Months with company
        'Usage_Frequency': np.random.randint(1, 50, n_samples),  # Usage per month
        'Support_Calls': np.random.poisson(2, n_samples),  # Average 2 calls per customer
        'Payment_Delay': np.random.exponential(1, n_samples).astype(int),  # Days of delay
        'Subscription_Type': np.random.choice(['Basic', 'Standard', 'Premium'], n_samples, p=[0.4, 0.4, 0.2]),
        'Contract_Length': np.random.choice(['Month-to-month', '1 Year', '2 Year'], n_samples, p=[0.5, 0.3, 0.2]),
        'Total_Spend': np.random.uniform(50, 2000, n_samples).round(2),
        'Last_Interaction': pd.date_range(start='2023-01-01', end='2024-01-01', periods=n_samples).strftime('%Y-%m-%d')
    }
    
    # Generate churn target with realistic logic
    churn_prob = np.zeros(n_samples)
    
    for i in range(n_samples):
        prob = 0.1  # Base probability
        
        # Higher churn for month-to-month contracts
        if data['Contract_Length'][i] == 'Month-to-month':
            prob += 0.25
        
        # Higher churn for customers with more support calls
        if data['Support_Calls'][i] > 3:
            prob += 0.2
        
        # Higher churn for payment delays
        if data['Payment_Delay'][i] > 5:
            prob += 0.2
        
        # Lower usage frequency increases churn
        if data['Usage_Frequency'][i] < 10:
            prob += 0.15
        
        # Short tenure customers more likely to churn
        if data['Tenure'][i] < 6:
            prob += 0.2
        
        # Age factor - very young or very old customers might churn more
        if data['Age'][i] < 25 or data['Age'][i] > 60:
            prob += 0.1
        
        # Low spenders might churn
        if data['Total_Spend'][i] < 200:
            prob += 0.15
        
        churn_prob[i] = min(prob, 0.8)  # Cap at 80%
    
    # Generate actual churn based on probabilities
    data['Churn'] = np.random.binomial(1, churn_prob, n_samples)
    
    # df = pd.DataFrame(data)
    # return df for x in data['churn']
    
    df = pd.DataFrame(data)
    return df

def main():
    """Main training pipeline"""
    logger.info("Starting customer churn model training pipeline")
    
    # Create data directory if it doesn't exist
    os.makedirs('./data', exist_ok=True)
    os.makedirs(Config.MODEL_PATH, exist_ok=True)
    
    # Load or create data
    if os.path.exists(Config.DATA_PATH):
        logger.info(f"Loading data from {Config.DATA_PATH}")
        df = pd.read_csv(Config.DATA_PATH)
        
        # # Convert column names: lowercase, replace spaces with underscores
        # df.columns = df.columns.str.strip().str.lower().str.replace(" ", "_")

    else:
        logger.info("Creating sample dataset")
        df = create_sample_data()
        df.to_csv(Config.DATA_PATH, index=False)
        logger.info(f"Sample data saved to {Config.DATA_PATH}")
    
    logger.info(f"Dataset shape: {df.shape}")
    logger.info(f"Churn distribution:\n{df['Churn'].value_counts()}")
    
    # Initialize preprocessor
    preprocessor = DataPreprocessor()
    
    # Prepare train-test split
    logger.info("Preparing train-test split...")
    X_train, X_test, y_train, y_test = preprocessor.prepare_train_test_split(
        df, target_col='churn', test_size=0.2, random_state=42
    )
    
    # Save preprocessor
    preprocessor_path = os.path.join(Config.MODEL_PATH, 'preprocessor.pkl')
    preprocessor.save_preprocessor(preprocessor_path)
    logger.info(f"Preprocessor saved to {preprocessor_path}")
    
    # Initialize trainer
    trainer = ModelTrainer()
    
    # Train all models
    logger.info("Training models...")
    results = trainer.train_all_models(X_train, X_test, y_train, y_test)
    
    # Display results
    logger.info("\n" + "="*50)
    logger.info("TRAINING RESULTS")
    logger.info("="*50)
    
    for model_name, result in results.items():
        metrics = result['metrics']
        logger.info(f"\n{model_name.upper()}:")
        logger.info(f"  Accuracy:  {metrics['accuracy']:.4f}")
        logger.info(f"  Precision: {metrics['precision']:.4f}")
        logger.info(f"  Recall:    {metrics['recall']:.4f}")
        logger.info(f"  F1-Score:  {metrics['f1_score']:.4f}")
        logger.info(f"  ROC-AUC:   {metrics['roc_auc']:.4f}")
    
    # Save best model
    logger.info(f"\nBest model: {trainer.best_model_name} (F1: {trainer.best_score:.4f})")
    
    best_model_path = os.path.join(Config.MODEL_PATH, 'best_model.pkl')
    trainer.save_best_model(best_model_path)
    
    # Optionally perform hyperparameter tuning on best model
    if len(results) > 0:
        logger.info(f"\nPerforming hyperparameter tuning on {trainer.best_model_name}...")
        tuned_model, tuned_metrics = trainer.hyperparameter_tuning(
            trainer.best_model_name, X_train, X_test, y_train, y_test
        )
        
        logger.info("\nTuned model results:")
        logger.info(f"  Accuracy:  {tuned_metrics['accuracy']:.4f}")
        logger.info(f"  F1-Score:  {tuned_metrics['f1_score']:.4f}")
        logger.info(f"  ROC-AUC:   {tuned_metrics['roc_auc']:.4f}")
        
        # Save tuned model if it's better
        if tuned_metrics['f1_score'] > trainer.best_score:
            import joblib
            tuned_model_path = os.path.join(Config.MODEL_PATH, 'best_model.pkl')
            joblib.dump(tuned_model, tuned_model_path)
            logger.info(f"Tuned model saved as best model (improved F1: {tuned_metrics['f1_score']:.4f})")
    
    # Model info
    model_info = trainer.get_model_info()
    if model_info:
        logger.info("\nFinal Model Information:")
        logger.info(f"  Model Name: {model_info['model_name']}")
        logger.info(f"  Model Type: {model_info['model_type']}")
        logger.info(f"  Best Score: {model_info['best_score']:.4f}")
    
    logger.info("\n" + "="*50)
    logger.info("TRAINING COMPLETED SUCCESSFULLY!")
    logger.info("="*50)
    logger.info(f"Models saved in: {Config.MODEL_PATH}")
    logger.info(f"MLflow tracking URI: {Config.MLFLOW_TRACKING_URI}")
    logger.info("You can now start the Flask API with: python app.py")

if __name__ == "__main__":
    main()