# Customer Churn Prediction ML Application

# Project: Customer Churn Prediction for a Telecom Subscription Company  

This project focuses on solving a critical business challenge for a telecom subscription company—**customer churn**. Using a dataset with customer demographics (age, gender, tenure), behavioral patterns (usage frequency, support calls), and financial attributes (payment delays, subscription type, spend), the model predicts churn risk and highlights revenue at stake.  

## Exploratory Data Analysis (EDA) Insights  

Exploratory analysis uncovered several critical insights across customer behavior, financial risk, and engagement patterns:  

- **Early Churn Risk**  
  - A significant portion of new customers leave within the first few months.  
  - Indicates gaps in onboarding, customer experience, and early engagement.  

- **Payment Delays as a Key Driver of Churn**  
  - Customers with frequent or prolonged payment delays are highly likely to churn.  
  - Suggests the need for proactive billing support, payment reminders, and flexible plans.  

- **Support Calls as an Indicator of Dissatisfaction**  
  - High support call frequency strongly correlates with increased churn risk.  
  - Highlights the importance of resolving issues efficiently and addressing root causes.  

- **Usage Patterns and Retention**  
  - Customers with higher engagement and frequent usage tend to stay longer.  
  - Low-usage segments represent an at-risk group requiring targeted retention efforts.  

- **Revenue at Risk and Financial Impact**  
  - A sizable share of revenue is concentrated among customers with high churn probability.  
  - Emphasizes the business urgency of timely interventions.  

- **Customer Segmentation and Cohorts**  
  - Tenure-based cohort analysis revealed behavioral differences between new, mid-term, and long-term customers.  
  - Each group requires tailored strategies to maximize retention.  

## Business-Focused Recommendations  

Based on these insights, targeted interventions were proposed:  

1. **Payment Interventions**  
   - Proactive billing support for customers with delayed payments.  
   - Introduce flexible payment plans and automated reminders.  

2. **Support Optimization**  
   - Assign dedicated customer success managers for customers with repeated support requests.  
   - Conduct root cause analysis to improve product/service quality.  

3. **Engagement Programs**  
   - Launch feature education and customer engagement campaigns for low-usage customers.  
   - Provide incentives and loyalty benefits to encourage sustained usage.  

4. **Onboarding Enhancements**  
   - Implement structured onboarding programs and early success check-ins.  
   - Reduce the likelihood of early churn by ensuring smooth product adoption.  

5. **VIP/Loyalty Programs**  
   - For high-value or premium customers, introduce loyalty rewards, account managers, and priority support.  

## Technical Solution  

The solution integrates machine learning and cloud deployment practices into an end-to-end application:  

- **Model Development**: Machine learning model for churn prediction built in Python.  
- **Experiment Tracking**: MLflow used to track training, experiments, and model versions.  
- **API Deployment**: Flask API developed for real-time inference.  
- **Containerization**: Model and API containerized using Docker for portability.  
- **Azure Deployment**: Containers registered in Azure Container Registry and deployed via Azure Container Instances.  
- **Scalability**: Ready for live training, monitoring, and inference in production environments.  

This project demonstrates how **data science, engineering, and business strategy** can work together to reduce churn, safeguard revenue, and improve customer retention in subscription-based businesses.  

## 🚀 Features

- **Complete ML Pipeline**: Data preprocessing, model training, and inference
- **MLflow Integration**: Experiment tracking and model registry
- **REST API**: Flask-based API for real-time predictions
- **Docker Support**: Containerized application for easy deployment
- **Azure Ready**: Pre-configured for Azure deployment
- **Multiple Models**: Random Forest, Gradient Boosting, and Logistic Regression
- **Feature Engineering**: Automated feature creation and preprocessing
- **Model Explainability**: Feature importance and prediction explanations

## 📁 Project Structure

```
├── app.py                      # Flask API for inference
├── train.py                    # Training pipeline
├── config.py                   # Configuration settings
├── requirements.txt            # Python dependencies
├── Dockerfile                  # Docker configuration
├── docker-compose.yml          # Docker compose configuration
├── .dockerignore              # Docker ignore file
├── modules/
│   ├── __init__.py
│   ├── data_preprocessing.py   # Data cleaning and feature engineering
│   ├── model_training.py       # Model training with MLflow
│   └── model_inference.py      # Inference utilities
├── data/
│   └── sample_churn_data.csv   # Sample dataset (auto-generated)
├── models/                     # Saved models directory
└── mlruns/                     # MLflow tracking directory
```

## 🛠 Installation

### Local Development

1. **Clone the repository**
```bash
git clone <repository-url>
cd customer-churn-prediction
```

2. **Create virtual environment**
```bash
python -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate
```

3. **Install dependencies**
```bash
pip install -r requirements.txt
```

### Docker Installation

1. **Build the Docker image**
```bash
docker build -t churn-prediction-api .
```

2. **Run with Docker Compose**
```bash
docker-compose up -d
```

## 🎯 Quick Start

### 1. Train the Model

```bash
# Train models with sample data
python train.py
```

This will:
- Create sample churn data if none exists
- Preprocess the data
- Train multiple ML models
- Track experiments with MLflow
- Save the best model and preprocessor

### 2. Start the API

```bash
# Start the Flask API
python app.py
```

The API will be available at `http://localhost:5000`

### 3. Make Predictions

```bash
# Health check
curl http://localhost:5000/health

# Single prediction with new data structure
curl -X POST http://localhost:5001/predict \
  -H "Content-Type: application/json" \
  -d '{
    "age": 35,
    "gender": "male",
    "tenure": 24,
    "usage_frequency": 15,
    "support_calls": 3,
    "payment_delay": 2,
    "subscription_type": "premium",
    "contract_length": "1 year",
    "total_spend": 1250.50,
    "last_interaction": 120
  }'
```

## 🔧 Configuration

### Environment Variables

Create a `.env` file in the project root:

```env
# Flask Configuration
FLASK_HOST=0.0.0.0
FLASK_PORT=5001
FLASK_DEBUG=false

# MLflow Configuration
MLFLOW_TRACKING_URI=file:./mlruns
MLFLOW_EXPERIMENT_NAME=customer_churn_prediction

# Model Configuration
MODEL_NAME=churn_model
MODEL_VERSION=1
MODEL_PATH=./models

# Data Configuration
DATA_PATH=./data/sample_churn_data.csv

# Azure Configuration (for deployment)
AZURE_STORAGE_CONNECTION_STRING=your_connection_string
AZURE_CONTAINER_NAME=models
```

# Feature Configuration

Modify `config.py` to customize feature columns. The system now supports:

```python
ORIGINAL_COLUMNS = [
    'CustomerID', 'Age', 'Gender', 'Tenure', 'Usage_Frequency', 
    'Support_Calls', 'Payment_Delay', 'Subscription_Type', 
    'Contract_Length', 'Total_Spend', 'Last_Interaction', 'Churn'
]

FEATURE_COLUMNS = [
    'age', 'gender', 'tenure', 'usage_frequency', 'support_calls', 
    'payment_delay', 'subscription_type', 'contract_length', 'total_spend', 
    'last_interaction'
]
```

## 📊 API Endpoints

### Health Check
- **GET** `/health` - Check API health status

### Predictions
- **POST** `/predict` - Single prediction
- **POST** `/predict/batch` - Batch predictions (max 1000 samples)
- **POST** `/predict/explain` - Prediction with explanation

### Model Information
- **GET** `/model/info` - Get model information
- **GET** `/features/importance` - Get feature importance

### Example API Responses

**Single Prediction Response:**
```json
{
  "success": true,
  "prediction": {
    "prediction": 1,
    "churn_probability": 0.73,
    "no_churn_probability": 0.27,
    "prediction_label": "Churn",
    "confidence_score": 0.73
  }
}
```

**Batch Prediction Response:**
```json
{
  "success": true,
  "predictions": [
    {
      "prediction": 1,
      "churn_probability": 0.73,
      "no_churn_probability": 0.27,
      "prediction_label": "Churn",
      "confidence_score": 0.73
    }
  ],
  "count": 1
}
```

## 🧪 Model Training

The training pipeline supports multiple algorithms:

- **Random Forest**: Ensemble method with feature importance
- **Gradient Boosting**: Boosting algorithm with high performance
- **Logistic Regression**: Linear model for interpretability

### Training Process

1. **Data Preprocessing**
   - Missing value imputation
   - Categorical encoding
   - Feature scaling
   - Feature engineering

2. **Model Training**
   - Cross-validation
   - Hyperparameter tuning
   - Model evaluation
   - MLflow tracking

3. **Model Selection**
   - F1-score based selection
   - Performance comparison
   - Best model saving

### Custom Training

```python
from modules import DataPreprocessor, ModelTrainer
import pandas as pd

# Load your data
df = pd.read_csv('your_data.csv')

# Initialize preprocessor and trainer
preprocessor = DataPreprocessor()
trainer = ModelTrainer()

# Prepare data
X_train, X_test, y_train, y_test = preprocessor.prepare_train_test_split(df)

# Train models
results = trainer.train_all_models(X_train, X_test, y_train, y_test)

# Save best model
trainer.save_best_model()
```

## 🔍 MLflow Integration

### Tracking Experiments

```bash
# Start MLflow UI
mlflow ui --backend-store-uri ./mlruns
```

Visit `http://localhost:5000` to view experiments.

### Model Registry

Models are automatically registered with MLflow during training:
- Model artifacts
- Parameters and metrics
- Feature importance plots
- Classification reports

## 🐳 Docker Deployment

### Local Docker Deployment

```bash
# Build and run
docker build -t churn-api .
docker run -p 5000:5000 churn-api

# Or use docker-compose
docker-compose up -d
```

### Production Docker Setup

```dockerfile
# Multi-stage build for production
FROM python:3.9-slim as builder
WORKDIR /app
COPY requirements.txt .
RUN pip install --user -r requirements.txt

FROM python:3.9-slim
WORKDIR /app
COPY --from=builder /root/.local /root/.local
COPY . .
ENV PATH=/root/.local/bin:$PATH
CMD ["gunicorn", "--bind", "0.0.0.0:5000", "app:app"]
```

## ☁️ Azure Deployment

### Quick Deployment to Azure Container Instances

```bash
# Build and push to Azure Container Registry
az acr build --registry myregistry --image churn-api .

# Deploy to ACI
az container create \
  --resource-group myResourceGroup \
  --name churn-api \
  --image myregistry.azurecr.io/churn-api \
  --cpu 1 --memory 2 \
  --ports 5000
```

### Azure App Service Deployment

<!-- ```bash
# Create App Service Plan
az appservice plan create --name myPlan --resource-group myRG --sku B1 --is-linux

# Create Web App
az webapp create --resource-group myRG --plan myPlan --name myApp \
  --deployment-container-image-name myregistry.azurecr.io/churn-api
``` -->

### Azure Deployment Steps
## Azure Deployment

#### Steps for pushing docker image to Azure Container Registry
```bash
az login
az acr login --name <your_registry_name>
docker buildx create --use 
builtdocker buildx build --platform linux/amd64 -t <image> . --load (I created my docker image on mac and had to specify the linux platform explicitly)
docker pull <image>
docker tag <image> <registry_name>.azurecr.io/samples/<tag_name>
docker push <registry_name>.azurecr.io/samples/<tag_name
```
#### Steps for creating Azure Container Instance
	1.	Easiest is to create Azure Container Instance from within the ACR.
	2.	Follow the steps, but keep in mind to open ports:
	•	5000 → mlflow runs
	•	5001 → app entry point (health, train, predict)

#### Some reference screenshots
1. Once the ACI is deployed we can see the **FQDN** to access the application.  
   ![ACI FQDN Screenshot](images/aci_fqdn.png)

2. To check **application health**.  
```
curl -X GET http://<FQDN>:5001/health
```
   ![Application Health Screenshot](images/aci_health.png)

3. For **inference**, check below screenshot.  
```
curl -X POST http://<FQDN>:5001/predict \
  -H "Content-Type: application/json" \
  -d '{
    "age": 35,
    "gender": "male",
    "tenure": 24,
    "usage_frequency": 15,
    "support_calls": 3,
    "payment_delay": 2,
    "subscription_type": "premium",
    "contract_length": "1 year",
    "total_spend": 1250.50,
    "last_interaction": 120
  }'
```
   ![Inference Screenshot](images/inference.png)

See the [Azure Deployment Guide](Azure-Deployment-Guide.md) for detailed instructions.

## 📈 Monitoring and Logging

### Application Monitoring

- Health check endpoint: `/health`
- Structured logging with Python logging
- Request/response tracking
- Model performance monitoring

### Production Monitoring

```python
# Add to your app.py for production monitoring
import logging
from opencensus.ext.azure.log_exporter import AzureLogHandler

# Configure Azure Application Insights
handler = AzureLogHandler(connection_string='your-connection-string')
logging.getLogger().addHandler(handler)
```

## 🧪 Testing

### Unit Tests

```bash
# Run unit tests
python -m pytest tests/

# Run with coverage
python -m pytest tests/ --cov=modules --cov-report=html
```

### Integration Tests

```bash
# Test API endpoints
python -m pytest tests/test_api.py

# Test model training
python -m pytest tests/test_training.py
```

### Load Testing

```bash
# Install locust
pip install locust

# Run load tests
locust -f tests/load_test.py --host=http://localhost:5001
```

## 🔧 Development

### Code Style

```bash
# Format code with black
black .

# Check with flake8
flake8 .

# Type checking with mypy
mypy modules/
```

### Pre-commit Hooks

```bash
# Install pre-commit
pip install pre-commit
pre-commit install

# Run on all files
pre-commit run --all-files
```

## 📚 Data Schema

### Expected Input Features

| Feature | Type | Description |
|---------|------|-------------|
| CustomerID | string | Unique customer identifier |
| Age | int | Customer age in years |
| Gender | string | Customer gender (Male/Female) |
| Tenure | int | Number of months with company |
| Usage_Frequency | int | Usage frequency per month |
| Support_Calls | int | Number of support calls made |
| Payment_Delay | int | Average payment delay in days |
| Subscription_Type | string | Type of subscription (Basic/Standard/Premium) |
| Contract_Length | string | Contract duration (Month-to-month/1 Year/2 Year) |
| Total_Spend | float | Total amount spent by customer |
| Last_Interaction | string | Date of last customer interaction (YYYY-MM-DD) |

### Target Variable

- **Churn**: Binary (1/0) - Whether customer churned

### Feature Engineering

The preprocessing pipeline automatically creates additional features:

- **Age Groups**: Categorical age segments
- **Tenure Groups**: Customer tenure segments  
- **Spending Categories**: Based on total spend amounts
- **Usage Intensity**: Based on usage frequency
- **Support Level**: Categorized support call frequency
- **Payment Reliability**: Based on payment delay patterns
- **Interaction Recency**: Days since last interaction
- **Customer Value Score**: Composite score based on multiple factors
- **Risk Score**: Composite risk indicator

## 🚨 Troubleshooting

### Common Issues

1. **Model not found error**
   ```bash
   # Train the model first
   python train.py
   ```

2. **Port already in use**
   ```bash
   # Kill process on port 5000
   lsof -ti:5000 | xargs kill -9
   ```

3. **Memory issues**
   - Reduce batch size in predictions
   - Increase Docker memory allocation
   - Use model quantization

4. **Preprocessing errors**
   - Check input data format
   - Ensure all required features are present
   - Verify data types match training data

### Debug Mode

```bash
# Run in debug mode
FLASK_DEBUG=true python app.py

# Enable verbose logging
LOG_LEVEL=DEBUG python app.py
```

## 🤝 Contributing

1. Fork the repository
2. Create a feature branch
3. Make your changes
4. Add tests
5. Run the test suite
6. Submit a pull request

## 📄 License

This project is licensed under the MIT License - see the LICENSE file for details.

<!-- ## 🙏 Acknowledgments

- MLflow for experiment tracking
- Flask for web framework
- Scikit-learn for machine learning
- Azure for cloud deployment
- Docker for containerization

## 📞 Support

For support and questions:
- Create an issue on GitHub
- Check the troubleshooting section
- Review the API documentation

---

**Happy Predicting! 🎯** -->