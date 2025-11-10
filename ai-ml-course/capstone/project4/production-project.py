"""
Capstone Project 4: Production Project
Deployed ML application with web interface
"""

import numpy as np
from flask import Flask, request, jsonify, render_template_string
import json
import threading
import time
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LinearRegression
from sklearn.datasets import make_classification, make_regression
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
import joblib
import os


# Simple ML Models for demonstration
class SimpleClassifier:
    """Simple classification model"""
    
    def __init__(self):
        self.model = RandomForestClassifier(n_estimators=50, random_state=42)
        self.scaler = StandardScaler()
        self.is_fitted = False
    
    def fit(self, X, y):
        """Fit the model"""
        X_scaled = self.scaler.fit_transform(X)
        self.model.fit(X_scaled, y)
        self.is_fitted = True
        return self
    
    def predict(self, X):
        """Make predictions"""
        if not self.is_fitted:
            raise ValueError("Model must be fitted before prediction")
        X_scaled = self.scaler.transform(X)
        return self.model.predict(X_scaled)
    
    def predict_proba(self, X):
        """Predict class probabilities"""
        if not self.is_fitted:
            raise ValueError("Model must be fitted before prediction")
        X_scaled = self.scaler.transform(X)
        return self.model.predict_proba(X_scaled)


class SimpleRegressor:
    """Simple regression model"""
    
    def __init__(self):
        self.model = LinearRegression()
        self.scaler = StandardScaler()
        self.is_fitted = False
    
    def fit(self, X, y):
        """Fit the model"""
        X_scaled = self.scaler.fit_transform(X)
        self.model.fit(X_scaled, y)
        self.is_fitted = True
        return self
    
    def predict(self, X):
        """Make predictions"""
        if not self.is_fitted:
            raise ValueError("Model must be fitted before prediction")
        X_scaled = self.scaler.transform(X)
        return self.model.predict(X_scaled)


# Model Manager
class ModelManager:
    """Manage multiple models"""
    
    def __init__(self):
        self.models = {}
        self.model_metadata = {}
    
    def register_model(self, name, model, model_type, description=""):
        """Register a model"""
        self.models[name] = model
        self.model_metadata[name] = {
            'type': model_type,
            'description': description,
            'registered_at': time.time()
        }
        print(f"Model '{name}' registered successfully")
    
    def get_model(self, name):
        """Get a model by name"""
        return self.models.get(name)
    
    def list_models(self):
        """List all registered models"""
        return list(self.models.keys())
    
    def get_model_info(self, name):
        """Get model information"""
        if name in self.model_metadata:
            info = self.model_metadata[name].copy()
            info['name'] = name
            return info
        return None
    
    def save_model(self, name, filepath):
        """Save model to disk"""
        if name in self.models:
            joblib.dump(self.models[name], filepath)
            print(f"Model '{name}' saved to {filepath}")
            return True
        return False
    
    def load_model(self, name, filepath, model_type, description=""):
        """Load model from disk"""
        try:
            model = joblib.load(filepath)
            self.models[name] = model
            self.model_metadata[name] = {
                'type': model_type,
                'description': description,
                'registered_at': time.time()
            }
            print(f"Model '{name}' loaded from {filepath}")
            return True
        except Exception as e:
            print(f"Error loading model: {e}")
            return False


# Web Application
app = Flask(__name__)
model_manager = ModelManager()


# HTML Template for the web interface
HTML_TEMPLATE = """
<!DOCTYPE html>
<html>
<head>
    <title>ML Model Deployment - Production Project</title>
    <style>
        body { font-family: Arial, sans-serif; margin: 40px; background-color: #f5f5f5; }
        .container { max-width: 800px; margin: 0 auto; background-color: white; padding: 30px; border-radius: 10px; box-shadow: 0 0 10px rgba(0,0,0,0.1); }
        h1, h2 { color: #333; }
        .form-group { margin-bottom: 20px; }
        label { display: block; margin-bottom: 5px; font-weight: bold; }
        input, select { width: 100%; padding: 10px; border: 1px solid #ddd; border-radius: 5px; box-sizing: border-box; }
        button { background-color: #4CAF50; color: white; padding: 12px 20px; border: none; border-radius: 5px; cursor: pointer; font-size: 16px; }
        button:hover { background-color: #45a049; }
        .result { margin-top: 20px; padding: 15px; border-radius: 5px; background-color: #e8f5e8; }
        .error { background-color: #ffe8e8; color: #d00; }
        .model-list { margin-top: 30px; }
        .model-item { padding: 10px; border-bottom: 1px solid #eee; }
        .prediction-form { margin-top: 30px; }
        pre { background-color: #f8f8f8; padding: 15px; border-radius: 5px; overflow-x: auto; }
    </style>
</head>
<body>
    <div class="container">
        <h1>ML Model Deployment - Production Project</h1>
        <p>This is a demonstration of a deployed machine learning application with a web interface.</p>
        
        <div class="model-list">
            <h2>Available Models</h2>
            <div id="modelList">
                {% for model in models %}
                <div class="model-item">
                    <strong>{{ model.name }}</strong> ({{ model.type }})<br>
                    <small>{{ model.description }}</small>
                </div>
                {% endfor %}
            </div>
        </div>
        
        <div class="prediction-form">
            <h2>Make Prediction</h2>
            <form id="predictionForm">
                <div class="form-group">
                    <label for="modelSelect">Select Model:</label>
                    <select id="modelSelect" name="model" required>
                        <option value="">-- Select a model --</option>
                        {% for model in models %}
                        <option value="{{ model.name }}">{{ model.name }}</option>
                        {% endfor %}
                    </select>
                </div>
                
                <div class="form-group">
                    <label for="inputData">Input Data (comma-separated values):</label>
                    <input type="text" id="inputData" name="input" placeholder="e.g., 1.0, 2.0, 3.0, 4.0" required>
                </div>
                
                <button type="submit">Make Prediction</button>
            </form>
            
            <div id="predictionResult"></div>
        </div>
        
        <div class="api-info">
            <h2>API Endpoints</h2>
            <p>You can also use the REST API:</p>
            <pre>
GET  /api/models          - List all models
GET  /api/models/&lt;name&gt;   - Get model information
POST /api/predict/&lt;name&gt;  - Make prediction
            </pre>
        </div>
    </div>

    <script>
        document.getElementById('predictionForm').addEventListener('submit', function(e) {
            e.preventDefault();
            
            const modelName = document.getElementById('modelSelect').value;
            const inputData = document.getElementById('inputData').value;
            
            if (!modelName || !inputData) {
                showResult('Please fill in all fields', 'error');
                return;
            }
            
            // Convert input to array of numbers
            try {
                const inputArray = inputData.split(',').map(x => parseFloat(x.trim()));
                if (inputArray.some(isNaN)) {
                    throw new Error('Invalid number in input');
                }
                
                // Make API call
                fetch(`/api/predict/${modelName}`, {
                    method: 'POST',
                    headers: {
                        'Content-Type': 'application/json',
                    },
                    body: JSON.stringify({input: inputArray})
                })
                .then(response => response.json())
                .then(data => {
                    if (data.error) {
                        showResult(`Error: ${data.error}`, 'error');
                    } else {
                        showResult(`Prediction: ${JSON.stringify(data.prediction)}<br>Model: ${data.model}`, 'result');
                    }
                })
                .catch(error => {
                    showResult(`Error: ${error.message}`, 'error');
                });
                
            } catch (e) {
                showResult(`Error parsing input: ${e.message}`, 'error');
            }
        });
        
        function showResult(message, type) {
            const resultDiv = document.getElementById('predictionResult');
            resultDiv.innerHTML = `<div class="${type}">${message}</div>`;
        }
        
        // Load models on page load
        window.onload = function() {
            // Models are already rendered server-side
        };
    </script>
</body>
</html>
"""


@app.route('/')
def index():
    """Serve the main page"""
    models = []
    for name in model_manager.list_models():
        info = model_manager.get_model_info(name)
        if info:
            info['name'] = name
            models.append(info)
    
    return render_template_string(HTML_TEMPLATE, models=models)


@app.route('/api/models', methods=['GET'])
def list_models():
    """List all models"""
    models = []
    for name in model_manager.list_models():
        info = model_manager.get_model_info(name)
        if info:
            info['name'] = name
            models.append(info)
    
    return jsonify({'models': models})


@app.route('/api/models/<name>', methods=['GET'])
def get_model_info(name):
    """Get model information"""
    info = model_manager.get_model_info(name)
    if info:
        info['name'] = name
        return jsonify({'model': info})
    else:
        return jsonify({'error': f'Model {name} not found'}), 404


@app.route('/api/predict/<name>', methods=['POST'])
def predict(name):
    """Make prediction"""
    try:
        # Get model
        model = model_manager.get_model(name)
        if not model:
            return jsonify({'error': f'Model {name} not found'}), 404
        
        # Get input data
        data = request.get_json()
        if not data or 'input' not in data:
            return jsonify({'error': 'Missing input data'}), 400
        
        input_data = np.array(data['input']).reshape(1, -1)
        
        # Make prediction
        prediction = model.predict(input_data)
        
        # For classification, also get probabilities if available
        if hasattr(model, 'predict_proba'):
            try:
                probabilities = model.predict_proba(input_data)
                return jsonify({
                    'model': name,
                    'input': data['input'],
                    'prediction': prediction.tolist(),
                    'probabilities': probabilities.tolist()
                })
            except:
                pass
        
        return jsonify({
            'model': name,
            'input': data['input'],
            'prediction': prediction.tolist()
        })
        
    except Exception as e:
        return jsonify({'error': str(e)}), 400


# Data Generator for training models
class DataGenerator:
    """Generate sample data for training"""
    
    @staticmethod
    def generate_classification_data(n_samples=1000, n_features=10, n_classes=3):
        """Generate classification data"""
        X, y = make_classification(
            n_samples=n_samples,
            n_features=n_features,
            n_classes=n_classes,
            n_informative=n_features//2,
            n_redundant=n_features//4,
            random_state=42
        )
        return X, y
    
    @staticmethod
    def generate_regression_data(n_samples=1000, n_features=10):
        """Generate regression data"""
        X, y = make_regression(
            n_samples=n_samples,
            n_features=n_features,
            noise=0.1,
            random_state=42
        )
        return X, y


def train_and_register_models():
    """Train sample models and register them"""
    print("Training and registering sample models...")
    
    # Train classification model
    print("  Training classification model...")
    X_clf, y_clf = DataGenerator.generate_classification_data(1000, 10, 3)
    X_train_clf, X_test_clf, y_train_clf, y_test_clf = train_test_split(
        X_clf, y_clf, test_size=0.2, random_state=42
    )
    
    clf_model = SimpleClassifier()
    clf_model.fit(X_train_clf, y_train_clf)
    
    # Evaluate
    clf_pred = clf_model.predict(X_test_clf)
    accuracy = np.mean(clf_pred == y_test_clf)
    print(f"  Classification model accuracy: {accuracy:.4f}")
    
    # Register model
    model_manager.register_model(
        'iris_classifier',
        clf_model,
        'classification',
        'Random Forest classifier trained on synthetic data'
    )
    
    # Train regression model
    print("  Training regression model...")
    X_reg, y_reg = DataGenerator.generate_regression_data(1000, 10)
    X_train_reg, X_test_reg, y_train_reg, y_test_reg = train_test_split(
        X_reg, y_reg, test_size=0.2, random_state=42
    )
    
    reg_model = SimpleRegressor()
    reg_model.fit(X_train_reg, y_train_reg)
    
    # Evaluate
    reg_pred = reg_model.predict(X_test_reg)
    mse = np.mean((reg_pred - y_test_reg) ** 2)
    print(f"  Regression model MSE: {mse:.4f}")
    
    # Register model
    model_manager.register_model(
        'house_price_predictor',
        reg_model,
        'regression',
        'Linear regression model for house price prediction'
    )
    
    print("Model training and registration completed.")


def demonstrate_production_project():
    """Demonstrate the production project"""
    print("Production Project - Capstone Project 4")
    print("=====================================")
    
    # Train and register models
    train_and_register_models()
    
    # Show available models
    print("\nAvailable models:")
    for name in model_manager.list_models():
        info = model_manager.get_model_info(name)
        print(f"  - {name}: {info['type']} - {info['description']}")
    
    # Example API usage
    print("\nExample API usage:")
    print("  GET  /api/models          # List all models")
    print("  GET  /api/models/iris_classifier   # Get model info")
    print("  POST /api/predict/iris_classifier  # Make prediction")
    print("    Body: {\"input\": [5.1, 3.5, 1.4, 0.2, 1.1, 2.2, 3.3, 4.4, 5.5, 6.6]}")
    
    # Start web server
    print("\nStarting web server...")
    print("Access the application at: http://localhost:5000")
    print("Press Ctrl+C to stop the server")
    
    # Run the Flask app
    app.run(host='localhost', port=5000, debug=False, use_reloader=False)


if __name__ == "__main__":
    demonstrate_production_project()