"""
Flask API for churn prediction model deployment.

Endpoints:
- GET /health: Health check
- POST /predict: Make churn predictions
- GET /features: Get feature names
"""

from flask import Flask, request, jsonify
import joblib
import numpy as np
import os
from pathlib import Path

# Initialize Flask app
app = Flask(__name__)

# Load artifacts on startup
print("[INFO] Loading model artifacts...")
try:
    model_path = Path(__file__).parent.parent / 'models' / 'churn_model.pkl'
    scaler_path = Path(__file__).parent.parent / 'models' / 'scaler.pkl'
    feature_names_path = Path(__file__).parent.parent / 'models' / 'feature_names.pkl'
    
    model = joblib.load(model_path)
    scaler = joblib.load(scaler_path)
    feature_names = joblib.load(feature_names_path)
    
    print(f"[SUCCESS] Model loaded: {type(model).__name__}")
    print(f"[SUCCESS] Scaler loaded")
    print(f"[SUCCESS] Feature names loaded: {len(feature_names)} features")
    model_loaded = True
except Exception as e:
    print(f"[ERROR] Failed to load artifacts: {e}")
    model = None
    scaler = None
    feature_names = []
    model_loaded = False


@app.route('/health', methods=['GET'])
def health():
    """Health check endpoint."""
    return jsonify({
        'status': 'healthy',
        'model_loaded': model_loaded
    }), 200


@app.route('/predict', methods=['POST'])
def predict():
    """Make churn prediction."""
    if not model_loaded:
        return jsonify({
            'error': 'Model not loaded'
        }), 500
    
    try:
        # Get input data
        data = request.get_json()
        
        if not data or 'features' not in data:
            return jsonify({
                'error': 'Missing "features" in request body'
            }), 400
        
        features = data['features']
        
        # Validate input
        if not isinstance(features, list):
            return jsonify({
                'error': 'Features must be a list'
            }), 400
        
        if len(features) != len(feature_names):
            return jsonify({
                'error': f'Expected {len(feature_names)} features, got {len(features)}'
            }), 400
        
        # Convert to numpy array and reshape
        features_array = np.array(features).reshape(1, -1)
        
        # Scale features
        features_scaled = scaler.transform(features_array)
        
        # Make prediction
        prediction = model.predict(features_scaled)[0]
        probability = model.predict_proba(features_scaled)[0][1]
        
        # Determine confidence level
        if probability > 0.7:
            confidence = 'high'
        elif probability > 0.4:
            confidence = 'medium'
        else:
            confidence = 'low'
        
        return jsonify({
            'churn_prediction': int(prediction),
            'churn_probability': float(probability),
            'confidence': confidence,
            'model_version': '1.0'
        }), 200
        
    except ValueError as e:
        return jsonify({
            'error': f'Invalid input format: {str(e)}'
        }), 400
    except Exception as e:
        return jsonify({
            'error': f'Prediction failed: {str(e)}'
        }), 500


@app.route('/features', methods=['GET'])
def get_features():
    """Get list of feature names."""
    return jsonify({
        'features': feature_names,
        'count': len(feature_names)
    }), 200


if __name__ == '__main__':
    print("[INFO] Starting Flask API server...")
    print("[INFO] API will be available at http://localhost:5000")
    app.run(debug=True, port=5000)

