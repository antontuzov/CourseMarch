"""
Deployment and Containerization Examples with Python
Week 12: Deployment & MLOps
"""

import numpy as np
import json
import pickle
import joblib
from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.datasets import make_classification, make_regression
import os
import base64
import zlib


class ModelSerializer:
    """Model serialization and deserialization utilities"""
    
    @staticmethod
    def save_model_sklearn(model, filepath):
        """Save sklearn model using joblib"""
        joblib.dump(model, filepath)
        print(f"Model saved to {filepath}")
    
    @staticmethod
    def load_model_sklearn(filepath):
        """Load sklearn model using joblib"""
        model = joblib.load(filepath)
        print(f"Model loaded from {filepath}")
        return model
    
    @staticmethod
    def save_model_pickle(model, filepath):
        """Save model using pickle"""
        with open(filepath, 'wb') as f:
            pickle.dump(model, f)
        print(f"Model saved to {filepath}")
    
    @staticmethod
    def load_model_pickle(filepath):
        """Load model using pickle"""
        with open(filepath, 'rb') as f:
            model = pickle.load(f)
        print(f"Model loaded from {filepath}")
        return model
    
    @staticmethod
    def serialize_model_base64(model):
        """Serialize model to base64 string"""
        serialized = pickle.dumps(model)
        compressed = zlib.compress(serialized)
        encoded = base64.b64encode(compressed).decode('utf-8')
        return encoded
    
    @staticmethod
    def deserialize_model_base64(encoded_model):
        """Deserialize model from base64 string"""
        decoded = base64.b64decode(encoded_model.encode('utf-8'))
        decompressed = zlib.decompress(decoded)
        model = pickle.loads(decompressed)
        return model


class ModelDeployment:
    """Model deployment utilities"""
    
    def __init__(self):
        self.models = {}
    
    def register_model(self, name, model):
        """Register a model for deployment"""
        self.models[name] = model
        print(f"Model '{name}' registered for deployment")
    
    def get_model(self, name):
        """Get registered model"""
        return self.models.get(name)
    
    def list_models(self):
        """List all registered models"""
        return list(self.models.keys())
    
    def predict(self, model_name, input_data):
        """Make prediction with registered model"""
        model = self.models.get(model_name)
        if not model:
            raise ValueError(f"Model '{model_name}' not found")
        
        if hasattr(model, 'predict'):
            return model.predict([input_data])[0]
        else:
            raise ValueError(f"Model '{model_name}' does not have predict method")


class DockerDeployment:
    """Docker deployment examples"""
    
    @staticmethod
    def generate_dockerfile(model_type="sklearn"):
        """Generate Dockerfile for model deployment"""
        dockerfile_content = f"""# Dockerfile for ML Model Deployment
FROM python:3.9-slim

# Set working directory
WORKDIR /app

# Install system dependencies
RUN apt-get update && apt-get install -y \\
    gcc \\
    && rm -rf /var/lib/apt/lists/*

# Install Python dependencies
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# Copy application code
COPY . .

# Expose port
EXPOSE 8080

# Run the application
CMD ["python", "app.py"]
"""
        return dockerfile_content
    
    @staticmethod
    def generate_requirements(model_type="sklearn"):
        """Generate requirements.txt for model deployment"""
        if model_type == "sklearn":
            requirements_content = """numpy>=1.21.0
scikit-learn>=1.0.0
flask>=2.0.0
joblib>=1.0.0
"""
        else:
            requirements_content = """numpy>=1.21.0
flask>=2.0.0
"""
        return requirements_content
    
    @staticmethod
    def generate_flask_app():
        """Generate Flask app for model serving"""
        flask_app_content = """from flask import Flask, request, jsonify
import joblib
import numpy as np

app = Flask(__name__)

# Load model (assuming it's saved as model.joblib)
model = joblib.load('model.joblib')

@app.route('/health', methods=['GET'])
def health():
    return jsonify({'status': 'healthy'})

@app.route('/predict', methods=['POST'])
def predict():
    try:
        # Get input data
        data = request.get_json()
        input_data = data['input']
        
        # Make prediction
        prediction = model.predict([input_data])
        
        # Return result
        return jsonify({
            'prediction': prediction.tolist(),
            'model_type': str(type(model).__name__)
        })
    except Exception as e:
        return jsonify({'error': str(e)}), 400

if __name__ == '__main__':
    app.run(host='0.0.0.0', port=8080, debug=False)
"""
        return flask_app_content


class CloudDeployment:
    """Cloud deployment examples"""
    
    @staticmethod
    def generate_aws_lambda_function():
        """Generate AWS Lambda function for model deployment"""
        lambda_content = """import json
import joblib
import numpy as np
import boto3
import os

# Load model from S3 or local file
def load_model():
    # Option 1: Load from local file (if packaged with deployment)
    try:
        model = joblib.load('model.joblib')
        return model
    except:
        # Option 2: Load from S3
        s3 = boto3.client('s3')
        s3.download_file('your-bucket', 'model.joblib', '/tmp/model.joblib')
        model = joblib.load('/tmp/model.joblib')
        return model

# Initialize model outside handler for reuse
model = load_model()

def lambda_handler(event, context):
    try:
        # Parse input
        input_data = event['input']
        input_array = np.array(input_data).reshape(1, -1)
        
        # Make prediction
        prediction = model.predict(input_array)
        
        # Return result
        return {
            'statusCode': 200,
            'body': json.dumps({
                'prediction': prediction.tolist(),
                'model_type': str(type(model).__name__)
            })
        }
    except Exception as e:
        return {
            'statusCode': 400,
            'body': json.dumps({'error': str(e)})
        }
"""
        return lambda_content
    
    @staticmethod
    def generate_gcp_function():
        """Generate Google Cloud Function for model deployment"""
        gcp_content = """import functions_framework
import joblib
import numpy as np
import json

# Load model at cold start
model = joblib.load('model.joblib')

@functions_framework.http
def predict(request):
    # Handle CORS
    if request.method == 'OPTIONS':
        headers = {
            'Access-Control-Allow-Origin': '*',
            'Access-Control-Allow-Methods': 'GET, POST',
            'Access-Control-Allow-Headers': 'Content-Type',
        }
        return ('', 204, headers)
    
    # Set CORS headers for the main request
    headers = {
        'Access-Control-Allow-Origin': '*'
    }
    
    try:
        # Parse request
        request_json = request.get_json(silent=True)
        input_data = request_json['input']
        input_array = np.array(input_data).reshape(1, -1)
        
        # Make prediction
        prediction = model.predict(input_array)
        
        # Return result
        response = {
            'prediction': prediction.tolist(),
            'model_type': str(type(model).__name__)
        }
        
        return (json.dumps(response), 200, headers)
    except Exception as e:
        response = {'error': str(e)}
        return (json.dumps(response), 400, headers)
"""
        return gcp_content


def train_sample_models():
    """Train sample models for deployment examples"""
    print("Training sample models...")
    
    # Train regression model
    X_reg, y_reg = make_regression(n_samples=100, n_features=5, noise=0.1, random_state=42)  # type: ignore
    
    reg_model = LinearRegression()
    reg_model.fit(X_reg, y_reg)
    
    # Train classification model
    X_clf, y_clf = make_classification(n_samples=100, n_features=4, n_classes=3, 
                                      n_redundant=0, n_clusters_per_class=1, random_state=42)  # type: ignore
    clf_model = RandomForestClassifier(n_estimators=10, random_state=42)
    clf_model.fit(X_clf, y_clf)
    
    return reg_model, clf_model


def demonstrate_deployment():
    """Demonstrate deployment concepts"""
    print("Model Deployment and Serialization Examples")
    print("==========================================")
    
    # Train sample models
    reg_model, clf_model = train_sample_models()
    
    # Model serialization
    print("\n1. Model Serialization:")
    serializer = ModelSerializer()
    
    # Save and load with joblib
    serializer.save_model_sklearn(reg_model, "regression_model.joblib")
    loaded_reg_model = serializer.load_model_sklearn("regression_model.joblib")
    
    # Save and load with pickle
    serializer.save_model_pickle(clf_model, "classifier_model.pkl")
    loaded_clf_model = serializer.load_model_pickle("classifier_model.pkl")
    
    # Serialize to base64
    encoded_model = serializer.serialize_model_base64(reg_model)
    print(f"Serialized model length: {len(encoded_model)} characters")
    
    decoded_model = serializer.deserialize_model_base64(encoded_model)
    print("Model successfully deserialized from base64")
    
    # Model deployment
    print("\n2. Model Deployment:")
    deployment = ModelDeployment()
    deployment.register_model("regression", reg_model)
    deployment.register_model("classifier", clf_model)
    
    print("Registered models:", deployment.list_models())
    
    # Test predictions
    sample_input_reg = [1.0, 2.0, 3.0, 4.0, 5.0]
    sample_input_clf = [1.0, 2.0, 3.0, 4.0]
    
    reg_prediction = deployment.predict("regression", sample_input_reg)
    clf_prediction = deployment.predict("classifier", sample_input_clf)
    
    print(f"Regression prediction for {sample_input_reg}: {reg_prediction}")
    print(f"Classification prediction for {sample_input_clf}: {clf_prediction}")
    
    # Docker deployment
    print("\n3. Docker Deployment:")
    docker = DockerDeployment()
    
    # Generate Dockerfile
    dockerfile = docker.generate_dockerfile()
    print("Generated Dockerfile:")
    print(dockerfile[:200] + "..." if len(dockerfile) > 200 else dockerfile)
    
    # Generate requirements
    requirements = docker.generate_requirements()
    print("\nGenerated requirements.txt:")
    print(requirements)
    
    # Generate Flask app
    flask_app = docker.generate_flask_app()
    print("\nGenerated Flask app:")
    print(flask_app[:200] + "..." if len(flask_app) > 200 else flask_app)
    
    # Cloud deployment
    print("\n4. Cloud Deployment:")
    
    # AWS Lambda function
    lambda_func = CloudDeployment.generate_aws_lambda_function()
    print("Generated AWS Lambda function:")
    print(lambda_func[:200] + "..." if len(lambda_func) > 200 else lambda_func)
    
    # GCP function
    gcp_func = CloudDeployment.generate_gcp_function()
    print("\nGenerated Google Cloud Function:")
    print(gcp_func[:200] + "..." if len(gcp_func) > 200 else gcp_func)
    
    # Cleanup
    for file in ["regression_model.joblib", "classifier_model.pkl"]:
        if os.path.exists(file):
            os.remove(file)
            print(f"Cleaned up {file}")


if __name__ == "__main__":
    demonstrate_deployment()