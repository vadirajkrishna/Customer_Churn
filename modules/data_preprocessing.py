import pandas as pd
import numpy as np
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.model_selection import train_test_split
from datetime import datetime
import logging

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

class DataPreprocessor:
    def __init__(self):
        self.scaler = StandardScaler()
        self.label_encoders = {}
        self.is_fitted = False
        
        # Define column mappings for the new dataset
        self.column_mapping = {
            'customer_id': 'CustomerID',
            'age': 'Age',
            'gender': 'Gender', 
            'tenure': 'Tenure',
            'usage_frequency': 'Usage_Frequency',
            'support_calls': 'Support_Calls',
            'payment_delay': 'Payment_Delay',
            'subscription_type': 'Subscription_Type',
            'contract_length': 'Contract_Length',
            'total_spend': 'Total_Spend',
            'last_interaction': 'Last_Interaction',
            'churn': 'Churn'
        }
        
    def clean_data(self, df):
        """Clean the dataset by handling missing values and data types"""
        logger.info("Starting data cleaning process")
        
        # Create a copy to avoid modifying original data
        df_clean = df.copy()
        
        # Standardize column names (convert to lowercase with underscores)
        column_name_map = {}
        for col in df_clean.columns:
            clean_name = col.lower().replace(' ', '_')
            column_name_map[col] = clean_name
        df_clean = df_clean.rename(columns=column_name_map)
        
        # Handle missing values with different strategies for different column types
        for col in df_clean.columns:
            if col == 'customerid':
                # Customer ID should not have missing values, but if it does, drop those rows
                if df_clean[col].isnull().any():
                    logger.warning(f"Found missing CustomerIDs, dropping {df_clean[col].isnull().sum()} rows")
                    df_clean = df_clean.dropna(subset=[col])
            
            elif col in ['age', 'tenure', 'usage_frequency', 'support_calls', 'payment_delay', 'total_spend']:
                # Numerical columns - fill with median
                if df_clean[col].isnull().any():
                    median_val = df_clean[col].median()
                    df_clean[col] = df_clean[col].fillna(median_val)
                    logger.info(f"Filled missing values in {col} with median: {median_val}")
            
            elif col in ['gender', 'subscription_type']:
                # Categorical columns - fill with mode
                if df_clean[col].isnull().any():
                    mode_val = df_clean[col].mode().iloc[0] if not df_clean[col].mode().empty else 'Unknown'
                    df_clean[col] = df_clean[col].fillna(mode_val)
                    logger.info(f"Filled missing values in {col} with mode: {mode_val}")
            
            elif col == 'contract_length':
                # Contract length - fill with median or most common value
                if df_clean[col].isnull().any():
                    if df_clean[col].dtype in ['int64', 'float64']:
                        fill_val = df_clean[col].median()
                    else:
                        fill_val = df_clean[col].mode().iloc[0] if not df_clean[col].mode().empty else 'Month-to-month'
                    df_clean[col] = df_clean[col].fillna(fill_val)
                    logger.info(f"Filled missing values in {col} with: {fill_val}")
            
            elif col == 'last_interaction':
                # Last interaction - handle as date or fill with most recent common date
                if df_clean[col].isnull().any():
                    if df_clean[col].dtype == 'object':
                        # Try to convert to datetime first
                        try:
                            df_clean[col] = pd.to_datetime(df_clean[col], errors='coerce')
                        except:
                            pass
                    
                    if df_clean[col].dtype == 'datetime64[ns]':
                        # Fill with median date
                        median_date = df_clean[col].median()
                        df_clean[col] = df_clean[col].fillna(median_date)
                    else:
                        # Fill with mode if still object
                        mode_val = df_clean[col].mode().iloc[0] if not df_clean[col].mode().empty else 'Unknown'
                        df_clean[col] = df_clean[col].fillna(mode_val)
                    
                    logger.info(f"Filled missing values in {col}")
        
        # Convert data types
        # Ensure numeric columns are properly typed
        numeric_cols = ['age', 'tenure', 'usage_frequency', 'support_calls', 'payment_delay', 'total_spend']
        for col in numeric_cols:
            if col in df_clean.columns:
                df_clean[col] = pd.to_numeric(df_clean[col], errors='coerce')
                # Fill any NaNs created by coercion
                if df_clean[col].isnull().any():
                    df_clean[col] = df_clean[col].fillna(df_clean[col].median())
        
        # Handle binary categorical variables
        binary_mappings = {
            'gender': {'Male': 1, 'Female': 0},
            # 'churn': {'Yes': 1, 'No': 0, 'True': 1, 'False': 0, 1: 1, 0: 0}
        }
        
        for col, mapping in binary_mappings.items():
            if col in df_clean.columns:
                # Convert to string first for consistent mapping
                df_clean[col] = df_clean[col].astype(str)
                df_clean[col] = df_clean[col].map(mapping)
                # Fill any unmapped values
                if df_clean[col].isnull().any():
                    mode_val = df_clean[col].mode().iloc[0] if not df_clean[col].mode().empty else 0
                    df_clean[col] = df_clean[col].fillna(mode_val)
        
        logger.info(f"Data cleaning completed. Shape: {df_clean.shape}")
        return df_clean
    
    def engineer_features(self, df):
        """Create new features from existing ones"""
        logger.info("Starting feature engineering")
        
        df_features = df.copy()
        
        # Age-based features
        if 'age' in df_features.columns:
            df_features['age_group'] = pd.cut(df_features['age'], 
                                            bins=[0, 25, 35, 45, 55, 100], 
                                            labels=['18-25', '26-35', '36-45', '46-55', '55+'])
            
            # Convert age groups to numeric for scaling
            age_group_map = {'18-25': 1, '26-35': 2, '36-45': 3, '46-55': 4, '55+': 5}
            df_features['age_group_numeric'] = df_features['age_group'].map(age_group_map)
        
        # Tenure-based features
        if 'tenure' in df_features.columns:
            df_features['tenure_group'] = pd.cut(df_features['tenure'], 
                                               bins=[0, 6, 12, 24, 36, 100], 
                                               labels=['0-6', '7-12', '13-24', '25-36', '37+'])
            
            # Convert tenure groups to numeric
            tenure_group_map = {'0-6': 1, '7-12': 2, '13-24': 3, '25-36': 4, '37+': 5}
            df_features['tenure_group_numeric'] = df_features['tenure_group'].map(tenure_group_map)
            
            # Tenure to age ratio
            if 'age' in df_features.columns:
                df_features['tenure_age_ratio'] = df_features['tenure'] / (df_features['age'] + 1)
        
        # Usage and spending patterns
        if 'total_spend' in df_features.columns and 'tenure' in df_features.columns:
            # Average spend per month
            df_features['avg_monthly_spend'] = df_features['total_spend'] / (df_features['tenure'] + 1)
            
            # Spending categories
            df_features['spend_category'] = pd.cut(df_features['total_spend'], 
                                                 bins=[0, 100, 500, 1000, 5000, float('inf')], 
                                                 labels=['Very Low', 'Low', 'Medium', 'High', 'Very High'])
            
            # Convert to numeric
            spend_cat_map = {'Very Low': 1, 'Low': 2, 'Medium': 3, 'High': 4, 'Very High': 5}
            df_features['spend_category_numeric'] = df_features['spend_category'].map(spend_cat_map)
        
        # Usage frequency patterns
        if 'usage_frequency' in df_features.columns:
            # Usage intensity groups
            df_features['usage_intensity'] = pd.cut(df_features['usage_frequency'], 
                                                  bins=[0, 5, 15, 30, 50, float('inf')], 
                                                  labels=['Very Low', 'Low', 'Medium', 'High', 'Very High'])
            
            usage_map = {'Very Low': 1, 'Low': 2, 'Medium': 3, 'High': 4, 'Very High': 5}
            df_features['usage_intensity_numeric'] = df_features['usage_intensity'].map(usage_map)
        
        # Support and service quality indicators
        if 'support_calls' in df_features.columns:
            # Support call categories
            df_features['support_level'] = pd.cut(df_features['support_calls'], 
                                                bins=[-1, 0, 2, 5, 10, float('inf')], 
                                                labels=['None', 'Low', 'Medium', 'High', 'Very High'])
            
            support_map = {'None': 0, 'Low': 1, 'Medium': 2, 'High': 3, 'Very High': 4}
            df_features['support_level_numeric'] = df_features['support_level'].map(support_map)
            
            # Support calls per tenure ratio
            if 'tenure' in df_features.columns:
                df_features['support_calls_per_tenure'] = df_features['support_calls'] / (df_features['tenure'] + 1)
        
        # Payment behavior
        if 'payment_delay' in df_features.columns:
            # Payment reliability
            df_features['payment_reliability'] = pd.cut(df_features['payment_delay'], 
                                                      bins=[-1, 0, 1, 3, 7, float('inf')], 
                                                      labels=['On Time', 'Slight Delay', 'Moderate Delay', 
                                                             'High Delay', 'Very High Delay'])
            
            payment_map = {'On Time': 0, 'Slight Delay': 1, 'Moderate Delay': 2, 
                          'High Delay': 3, 'Very High Delay': 4}
            df_features['payment_reliability_numeric'] = df_features['payment_reliability'].map(payment_map)
        
        # Last interaction recency (if it's a date)
        if 'last_interaction' in df_features.columns:
            try:
                # Try to convert to datetime if not already
                if df_features['last_interaction'].dtype == 'object':
                    df_features['last_interaction_date'] = pd.to_datetime(df_features['last_interaction'], errors='coerce')
                else:
                    df_features['last_interaction_date'] = df_features['last_interaction']
                
                # Calculate days since last interaction (using current date as reference)
                current_date = pd.Timestamp.now()
                df_features['days_since_last_interaction'] = (current_date - df_features['last_interaction_date']).dt.days
                
                # Recency categories
                df_features['interaction_recency'] = pd.cut(df_features['days_since_last_interaction'], 
                                                          bins=[-1, 7, 30, 90, 365, float('inf')], 
                                                          labels=['Very Recent', 'Recent', 'Moderate', 'Old', 'Very Old'])
                
                recency_map = {'Very Recent': 1, 'Recent': 2, 'Moderate': 3, 'Old': 4, 'Very Old': 5}
                df_features['interaction_recency_numeric'] = df_features['interaction_recency'].map(recency_map)
                
            except Exception as e:
                logger.warning(f"Could not process last_interaction as date: {e}")
        
        # Customer value score (composite feature)
        value_features = []
        if 'total_spend' in df_features.columns:
            value_features.append('total_spend')
        if 'tenure' in df_features.columns:
            value_features.append('tenure')
        if 'usage_frequency' in df_features.columns:
            value_features.append('usage_frequency')
        
        if len(value_features) >= 2:
            # Normalize features for composite score
            from sklearn.preprocessing import StandardScaler
            temp_scaler = StandardScaler()
            normalized_features = temp_scaler.fit_transform(df_features[value_features])
            df_features['customer_value_score'] = np.mean(normalized_features, axis=1)
        
        # Risk factors (high support calls + payment delays + low usage)
        risk_factors = 0
        if 'support_calls' in df_features.columns:
            risk_factors += (df_features['support_calls'] > df_features['support_calls'].quantile(0.75)).astype(int)
        if 'payment_delay' in df_features.columns:
            risk_factors += (df_features['payment_delay'] > 0).astype(int)
        if 'usage_frequency' in df_features.columns:
            risk_factors += (df_features['usage_frequency'] < df_features['usage_frequency'].quantile(0.25)).astype(int)
        
        df_features['risk_score'] = risk_factors
        
        logger.info("Feature engineering completed")
        df.to_csv('features.csv')
        return df_features
    
    def encode_categorical_features(self, df, fit=True):
        """Encode categorical features using label encoding"""
        logger.info("Encoding categorical features")
        
        df_encoded = df.copy()
        
        # Identify categorical columns (excluding already processed ones)
        categorical_cols = df_encoded.select_dtypes(include=['object', 'category']).columns.tolist()
        
        # Remove ID column and target from encoding
        exclude_cols = ['customerid', 'churn']
        categorical_cols = [col for col in categorical_cols if col not in exclude_cols]
        
        for col in categorical_cols:
            if fit:
                if col not in self.label_encoders:
                    self.label_encoders[col] = LabelEncoder()
                df_encoded[col] = self.label_encoders[col].fit_transform(df_encoded[col].astype(str))
            else:
                if col in self.label_encoders:
                    # Handle unseen categories
                    unique_vals = set(df_encoded[col].astype(str))
                    known_vals = set(self.label_encoders[col].classes_)
                    
                    if not unique_vals.issubset(known_vals):
                        # Add unknown category to encoder
                        new_categories = list(unique_vals - known_vals)
                        self.label_encoders[col].classes_ = np.append(
                            self.label_encoders[col].classes_, new_categories
                        )
                    
                    df_encoded[col] = self.label_encoders[col].transform(df_encoded[col].astype(str))
                else:
                    logger.warning(f"No encoder found for column {col}")
        
        logger.info("Categorical encoding completed")
        return df_encoded
    
    def scale_features(self, df, target_col='churn', fit=True):
        """Scale numerical features"""
        logger.info("Scaling numerical features")
        
        df_scaled = df.copy()
        
        # Separate features and target
        exclude_cols = ['customerid', target_col]
        
        if target_col in df_scaled.columns:
            X = df_scaled.drop(columns=[col for col in exclude_cols if col in df_scaled.columns])
            y = df_scaled[target_col]
        else:
            X = df_scaled.drop(columns=[col for col in exclude_cols if col in df_scaled.columns])
            y = None
        
        if fit:
            X_scaled = self.scaler.fit_transform(X)
            self.is_fitted = True
        else:
            if not self.is_fitted:
                raise ValueError("Scaler must be fitted before transform")
            X_scaled = self.scaler.transform(X)
        
        # Create scaled dataframe
        X_scaled_df = pd.DataFrame(X_scaled, columns=X.columns, index=X.index)
        
        # Add back ID and target columns if they exist
        if 'customerid' in df_scaled.columns:
            X_scaled_df['customerid'] = df_scaled['customerid'].values
        
        if y is not None:
            df_scaled = pd.concat([X_scaled_df, y], axis=1)
        else:
            df_scaled = X_scaled_df
        
        logger.info("Feature scaling completed")
        return df_scaled
    
    def preprocess_pipeline(self, df, target_col='churn', fit=True):
        """Complete preprocessing pipeline"""
        logger.info("Starting complete preprocessing pipeline")
        
        # Step 1: Clean data
        df_clean = self.clean_data(df)
        
        # Step 2: Engineer features
        df_features = self.engineer_features(df_clean)
        
        # Step 3: Encode categorical features
        df_encoded = self.encode_categorical_features(df_features, fit=fit)
        
        # Step 4: Scale features
        df_processed = self.scale_features(df_encoded, target_col=target_col, fit=fit)
        
        logger.info("Preprocessing pipeline completed")
        return df_processed
    
    def prepare_train_test_split(self, df, target_col='churn', test_size=0.2, random_state=42):
        """Prepare train-test split"""
        logger.info("Preparing train-test split")
        
        # Preprocess the data
        df_processed = self.preprocess_pipeline(df, target_col=target_col, fit=True)
        
        # Separate features and target
        exclude_cols = ['customerid', target_col]
        X = df_processed.drop(columns=[col for col in exclude_cols if col in df_processed.columns])
        y = df_processed[target_col]
        
        # Split the data
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=test_size, random_state=random_state, stratify=y
        )
        
        logger.info(f"Train set size: {X_train.shape[0]}, Test set size: {X_test.shape[0]}")
        logger.info(f"Feature columns: {list(X.columns)}")
        
        return X_train, X_test, y_train, y_test
    
    def prepare_single_prediction(self, data_dict, target_col='churn'):
        """Prepare single sample for prediction"""
        logger.info("Preparing single sample for prediction")
        
        # Convert dict to dataframe
        df = pd.DataFrame([data_dict])
        
        # Preprocess using fitted transformers
        df_processed = self.preprocess_pipeline(df, target_col=target_col, fit=False)
        
        # Remove ID and target columns
        exclude_cols = ['customerid', target_col]
        X = df_processed.drop(columns=[col for col in exclude_cols if col in df_processed.columns])
        
        logger.info("Single sample preparation completed")
        return X
    
    def save_preprocessor(self, path):
        """Save the preprocessor state"""
        import joblib
        preprocessor_state = {
            'scaler': self.scaler,
            'label_encoders': self.label_encoders,
            'is_fitted': self.is_fitted,
            'column_mapping': self.column_mapping
        }
        joblib.dump(preprocessor_state, path)
        logger.info(f"Preprocessor saved to {path}")
    
    def load_preprocessor(self, path):
        """Load the preprocessor state"""
        import joblib
        preprocessor_state = joblib.load(path)
        self.scaler = preprocessor_state['scaler']
        self.label_encoders = preprocessor_state['label_encoders']
        self.is_fitted = preprocessor_state['is_fitted']
        if 'column_mapping' in preprocessor_state:
            self.column_mapping = preprocessor_state['column_mapping']
        logger.info(f"Preprocessor loaded from {path}")
    
    def get_feature_info(self):
        """Get information about processed features"""
        info = {
            'is_fitted': self.is_fitted,
            'label_encoders': list(self.label_encoders.keys()),
            'column_mapping': self.column_mapping
        }
        
        if self.is_fitted and hasattr(self.scaler, 'feature_names_in_'):
            info['feature_names'] = list(self.scaler.feature_names_in_)
            
        return info