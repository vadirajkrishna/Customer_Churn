from flask import Flask, request, jsonify
from flask_cors import CORS
import logging
import os
from modules.model_inference import ModelInference
from config import Config

# Setup logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# Initialize Flask app
app = Flask(__name__)
CORS(app)

# Initialize inference engine
inference_engine = ModelInference()

# Load model on startup
def load_models():
    """Load models and preprocessor on application startup"""
    logger.info("Started model loading")
    global inference_engine
    
    try:
        # Try to load from MLflow first
        model_name = Config.MODEL_NAME
        model_version = Config.MODEL_VERSION
        
        if inference_engine.load_model_from_mlflow(model_name, model_version):
            logger.info("Model loaded from MLflow successfully")
        else:
            # Fallback to local model
            model_path = os.path.join(Config.MODEL_PATH, "best_model.pkl")
            if os.path.exists(model_path):
                inference_engine.load_model(model_path)
                logger.info("Model loaded from local file")
            else:
                logger.warning("No model found. Please train a model first.")
        
        # Load preprocessor
        preprocessor_path = os.path.join(Config.MODEL_PATH, "preprocessor.pkl")
        if os.path.exists(preprocessor_path):
            inference_engine.load_preprocessor(preprocessor_path)
            logger.info("Preprocessor loaded successfully")
        else:
            logger.warning("No preprocessor found. Using basic preprocessing.")
            
    except Exception as e:
        logger.error(f"Error loading models: {str(e)}")

@app.route('/', methods=['GET'])
def home():
    """Health check endpoint"""
    return jsonify({
        "message": "Customer Churn Prediction API",
        "version": "1.0.0",
        "status": "running"
    })

@app.route('/health', methods=['GET'])
def health_check():
    """Detailed health check endpoint"""
    try:
        status = inference_engine.health_check()
        return jsonify({
            "status": "healthy" if status['ready_for_inference'] else "not_ready",
            "details": status
        }), 200 if status['ready_for_inference'] else 503
    except Exception as e:
        return jsonify({
            "status": "error",
            "message": str(e)
        }), 500

@app.route('/predict', methods=['POST'])
def predict():
    """Single prediction endpoint"""
    try:
        
        # Get JSON data from request
        load_models()
        data = request.get_json()
        if not data:
            return jsonify({
                "error": "No JSON data provided"
            }), 400
        
        print("executed here")

        # Make prediction
        result = inference_engine.predict_single(data)
        
        print("executed here")


        return jsonify({
            "success": True,
            "prediction": result
        }), 200

        
        
    except ValueError as ve:
        return jsonify({
            "error": "Validation error",
            "message": str(ve)
        }), 400
    
        
    except Exception as e:
        logger.error(f"Prediction error: {str(e)}")
        return jsonify({
            "error": "Prediction failed",
            "message": str(e)
        }), 500

@app.route('/predict/batch', methods=['POST'])
def predict_batch():
    """Batch prediction endpoint"""
    try:
        # Get JSON data from request
        data = request.get_json()
        
        if not data or not isinstance(data, list):
            return jsonify({
                "error": "Expected a list of data samples"
            }), 400
        
        if len(data) > 1000:  # Limit batch size
            return jsonify({
                "error": "Batch size too large. Maximum 1000 samples allowed."
            }), 400
        
        # Make predictions
        results = inference_engine.batch_predict(data)
        
        return jsonify({
            "success": True,
            "predictions": results,
            "count": len(results)
        }), 200
        
    except ValueError as ve:
        return jsonify({
            "error": "Validation error",
            "message": str(ve)
        }), 400
    except Exception as e:
        logger.error(f"Batch prediction error: {str(e)}")
        return jsonify({
            "error": "Batch prediction failed",
            "message": str(e)
        }), 500

@app.route('/predict/explain', methods=['POST'])
def explain_prediction():
    """Prediction with explanation endpoint"""
    try:
        # Get JSON data from request
        data = request.get_json()
        
        if not data:
            return jsonify({
                "error": "No JSON data provided"
            }), 400
        
        # Get number of top features to explain
        top_features = request.args.get('top_features', 5, type=int)
        
        # Make prediction with explanation
        result = inference_engine.explain_prediction(data, top_features=top_features)
        
        return jsonify({
            "success": True,
            "explanation": result
        }), 200
        
    except ValueError as ve:
        return jsonify({
            "error": "Validation error",
            "message": str(ve)
        }), 400
    except Exception as e:
        logger.error(f"Explanation error: {str(e)}")
        return jsonify({
            "error": "Explanation failed",
            "message": str(e)
        }), 500

@app.route('/model/info', methods=['GET'])
def model_info():
    """Get model information"""
    try:
        if not inference_engine.model_loaded:
            return jsonify({
                "error": "No model loaded"
            }), 404
        
        info = {
            "model_type": type(inference_engine.model).__name__,
            "model_loaded": inference_engine.model_loaded,
            "preprocessor_loaded": inference_engine.preprocessor_loaded
        }
        
        # Add feature importance if available
        try:
            feature_importance = inference_engine.get_feature_importance()
            if isinstance(feature_importance, list):
                info["top_features"] = feature_importance[:10]
        except:
            pass
        
        return jsonify(info), 200
        
    except Exception as e:
        logger.error(f"Model info error: {str(e)}")
        return jsonify({
            "error": "Failed to get model info",
            "message": str(e)
        }), 500

@app.route('/features/importance', methods=['GET'])
def feature_importance():
    """Get feature importance from the model"""
    try:
        if not inference_engine.model_loaded:
            return jsonify({
                "error": "No model loaded"
            }), 404
        
        importance = inference_engine.get_feature_importance()
        
        return jsonify({
            "success": True,
            "feature_importance": importance
        }), 200
        
    except Exception as e:
        logger.error(f"Feature importance error: {str(e)}")
        return jsonify({
            "error": "Failed to get feature importance",
            "message": str(e)
        }), 500

@app.errorhandler(404)
def not_found(error):
    return jsonify({
        "error": "Endpoint not found",
        "message": "Please check the API documentation for available endpoints"
    }), 404

@app.errorhandler(500)
def internal_error(error):
    return jsonify({
        "error": "Internal server error",
        "message": "Please try again later"
    }), 500

# Load models on module import (this ensures they're loaded regardless of how the app starts)
logger.info("Application starting up...")
load_models()

# Add a startup check for additional safety
@app.before_request
def startup_check():
    """Run startup checks before first request"""
    logger.info("Running startup checks...")
    load_models()
    # if not models_loaded:
    #     logger.warning("Models not loaded during startup, attempting to load now...")
    #     load_models()

if __name__ == '__main__':
    # Load models on startup
    load_models()
    
    # Run the Flask app
    app.run(
        host=Config.FLASK_HOST,
        port=Config.FLASK_PORT,
        debug=Config.FLASK_DEBUG
    )