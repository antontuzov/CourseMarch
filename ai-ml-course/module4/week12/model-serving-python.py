"""
Model Serving Implementation with Python
Week 12: Deployment & MLOps
"""

import numpy as np
from http.server import HTTPServer, BaseHTTPRequestHandler
import json
import urllib.parse
from urllib.parse import urlparse
import threading
import time
from sklearn.linear_model import LinearRegression
from sklearn.cluster import KMeans


class SimpleLinearRegression:
    """Simple linear regression model for demonstration"""
    
    def __init__(self):
        # Pre-trained model parameters
        self.weights = np.array([0.5, 0.3])
        self.bias = 0.1
    
    def predict(self, input_data):
        """Make prediction"""
        if not isinstance(input_data, (list, np.ndarray)):
            raise ValueError("Input must be a list or numpy array")
        
        input_array = np.array(input_data)
        if input_array.shape[0] != self.weights.shape[0]:
            raise ValueError(f"Input must have {self.weights.shape[0]} features")
        
        prediction = self.bias + np.dot(self.weights, input_array)
        return float(prediction)
    
    def get_model_info(self):
        """Get model information"""
        return {
            "model_type": "Linear Regression",
            "input_dimensions": int(self.weights.shape[0]),
            "parameters": {
                "weights": self.weights.tolist(),
                "bias": float(self.bias)
            }
        }


class SimpleClassifier:
    """Simple classification model using K-means approach"""
    
    def __init__(self):
        # Pre-trained model parameters for 3 classes
        self.centroids = np.array([
            [1.0, 1.0],  # Class 0
            [5.0, 5.0],  # Class 1
            [1.0, 5.0]   # Class 2
        ])
    
    def predict(self, input_data):
        """Predict class"""
        if not isinstance(input_data, (list, np.ndarray)):
            raise ValueError("Input must be a list or numpy array")
        
        input_array = np.array(input_data)
        if input_array.shape[0] != 2:
            raise ValueError("Input must have 2 features")
        
        # Find closest centroid
        distances = np.sqrt(np.sum((self.centroids - input_array)**2, axis=1))
        predicted_class = int(np.argmin(distances))
        return predicted_class
    
    def get_model_info(self):
        """Get model information"""
        return {
            "model_type": "K-Means Classifier",
            "num_classes": int(self.centroids.shape[0]),
            "centroids": [{"class": int(i), "centroid": centroid.tolist()} 
                         for i, centroid in enumerate(self.centroids)]
        }


class ModelRegistry:
    """Model registry to manage multiple models"""
    
    def __init__(self):
        self.models = {}
        self.load_models()
    
    def load_models(self):
        """Load pre-trained models"""
        # Load regression model
        regression_model = SimpleLinearRegression()
        self.models['regression'] = regression_model
        
        # Load classification model
        classification_model = SimpleClassifier()
        self.models['classification'] = classification_model
        
        print("Loaded models into registry:")
        print(f"  - regression: {regression_model.get_model_info()['model_type']}")
        print(f"  - classification: {classification_model.get_model_info()['model_type']}")
    
    def get_model(self, name):
        """Get model by name"""
        return self.models.get(name)
    
    def list_models(self):
        """List all models"""
        return list(self.models.keys())
    
    def get_model_info(self, name):
        """Get model info"""
        model = self.models.get(name)
        if not model:
            raise ValueError(f"Model '{name}' not found")
        return model.get_model_info()


def create_model_request_handler(registry):
    class ModelRequestHandler(BaseHTTPRequestHandler):
        """HTTP request handler for model serving"""
        
        def __init__(self, *args, **kwargs):
            self.registry = registry
            super().__init__(*args, **kwargs)
        
        def do_OPTIONS(self):
            """Handle CORS preflight requests"""
            self.send_response(200)
            self.send_header('Access-Control-Allow-Origin', '*')
            self.send_header('Access-Control-Allow-Methods', 'GET, POST, OPTIONS')
            self.send_header('Access-Control-Allow-Headers', 'Content-Type')
            self.end_headers()
        
        def do_GET(self):
            """Handle GET requests"""
            parsed_path = urlparse(self.path)
            path = parsed_path.path
            
            try:
                if path == '/models':
                    self.handle_list_models()
                elif path.startswith('/models/'):
                    model_name = path.split('/')[2]
                    self.handle_get_model_info(model_name)
                elif path == '/health':
                    self.handle_health_check()
                else:
                    self.handle_not_found()
            except Exception as e:
                self.handle_error(e)
        
        def do_POST(self):
            """Handle POST requests"""
            parsed_path = urlparse(self.path)
            path = parsed_path.path
            
            try:
                if path.startswith('/predict/'):
                    model_name = path.split('/')[2]
                    self.handle_predict(model_name)
                else:
                    self.handle_not_found()
            except Exception as e:
                self.handle_error(e)
        
        def handle_list_models(self):
            """Handle list models request"""
            models = self.registry.list_models()
            self.send_json_response(200, {"models": models})
        
        def handle_get_model_info(self, model_name):
            """Handle get model info request"""
            try:
                model_info = self.registry.get_model_info(model_name)
                self.send_json_response(200, {"model": model_name, "info": model_info})
            except ValueError as e:
                self.send_json_response(404, {"error": str(e)})
        
        def handle_predict(self, model_name):
            """Handle prediction request"""
            try:
                # Read request body
                content_length = int(self.headers['Content-Length'])
                post_data = self.rfile.read(content_length)
                request_data = json.loads(post_data.decode('utf-8'))
                
                input_data = request_data.get('input')
                if input_data is None:
                    self.send_json_response(400, {"error": "Missing input data"})
                    return
                
                model = self.registry.get_model(model_name)
                if not model:
                    self.send_json_response(404, {"error": f"Model '{model_name}' not found"})
                    return
                
                prediction = model.predict(input_data)
                self.send_json_response(200, {
                    "model": model_name,
                    "input": input_data,
                    "prediction": prediction
                })
            except json.JSONDecodeError:
                self.send_json_response(400, {"error": "Invalid JSON"})
            except Exception as e:
                self.send_json_response(400, {"error": str(e)})
        
        def handle_health_check(self):
            """Handle health check request"""
            import time
            self.send_json_response(200, {
                "status": "healthy",
                "timestamp": time.time(),
            })
        
        def handle_not_found(self):
            """Handle not found"""
            self.send_json_response(404, {"error": "Not Found"})
        
        def handle_error(self, error):
            """Handle errors"""
            print(f"Server error: {error}")
            self.send_json_response(500, {"error": "Internal Server Error"})
        
        def send_json_response(self, status_code, data):
            """Send JSON response"""
            self.send_response(status_code)
            self.send_header('Content-Type', 'application/json')
            self.send_header('Access-Control-Allow-Origin', '*')
            self.end_headers()
            self.wfile.write(json.dumps(data, indent=2).encode('utf-8'))
    
    return ModelRequestHandler


class ModelServer:
    """Model server for serving ML models"""
    
    def __init__(self, port=8080):
        self.port = port
        self.registry = ModelRegistry()
        self.server = None
        self.thread = None
    
    def start(self):
        """Start the server"""
        # Create request handler with registry
        HandlerClass = create_model_request_handler(self.registry)
        
        self.server = HTTPServer(('localhost', self.port), HandlerClass)
        
        print(f"Model Server running at http://localhost:{self.port}/")
        print("Available endpoints:")
        print("  GET  /models                  - List all models")
        print("  GET  /models/{name}           - Get model info")
        print("  POST /predict/{name}          - Make prediction")
        print("  GET  /health                  - Health check")
        
        # Start server in a separate thread
        self.thread = threading.Thread(target=self.server.serve_forever)
        self.thread.daemon = True
        self.thread.start()
    
    def stop(self):
        """Stop the server"""
        if self.server:
            self.server.shutdown()
            self.server.server_close()
            print("Model server stopped")


class ModelClient:
    """Client for testing the model server"""
    
    def __init__(self, base_url="http://localhost:8080"):
        self.base_url = base_url
        import urllib.request
        self.urlopen = urllib.request.urlopen
        self.Request = urllib.request.Request
    
    def list_models(self):
        """List models"""
        import urllib.request
        url = f"{self.base_url}/models"
        with urllib.request.urlopen(url) as response:
            return json.loads(response.read().decode('utf-8'))
    
    def get_model_info(self, model_name):
        """Get model info"""
        import urllib.request
        url = f"{self.base_url}/models/{model_name}"
        with urllib.request.urlopen(url) as response:
            return json.loads(response.read().decode('utf-8'))
    
    def predict(self, model_name, input_data):
        """Make prediction"""
        import urllib.request
        import urllib.parse
        url = f"{self.base_url}/predict/{model_name}"
        
        data = json.dumps({"input": input_data}).encode('utf-8')
        req = urllib.request.Request(url, data=data, 
                                   headers={'Content-Type': 'application/json'})
        
        with urllib.request.urlopen(req) as response:
            return json.loads(response.read().decode('utf-8'))
    
    def health_check(self):
        """Health check"""
        import urllib.request
        url = f"{self.base_url}/health"
        with urllib.request.urlopen(url) as response:
            return json.loads(response.read().decode('utf-8'))


def demonstrate_model_serving():
    """Demonstrate model serving"""
    print("Model Serving Implementation with Python")
    print("==================================")
    
    # Create and start model server
    print("\n1. Starting Model Server...")
    server = ModelServer(8081)  # Use different port to avoid conflict
    server.start()
    
    # Give server time to start
    time.sleep(1)
    
    # Create client for testing
    print("\n2. Testing Model Server with Client...")
    client = ModelClient('http://localhost:8081')
    
    try:
        # Test health check
        response = client.health_check()
        print("Health check response:", response)
        
        # Test list models
        response = client.list_models()
        print("Available models:", response["models"])
        
        # Test regression model
        response = client.predict('regression', [2.0, 3.0])
        print("Regression prediction:", response)
        
        # Test classification model
        response = client.predict('classification', [2.0, 2.0])
        print("Classification prediction:", response)
        
        # Test model info
        response = client.get_model_info('regression')
        print("Regression model info:", response["info"])
        
    except Exception as e:
        print(f"Error during testing: {e}")
    
    # Show model registry
    print("\n3. Model Registry Details:")
    registry = ModelRegistry()
    models = registry.list_models()
    
    for model_name in models:
        try:
            info = registry.get_model_info(model_name)
            print(f"  {model_name}:")
            print(f"    Type: {info['model_type']}")
            if 'input_dimensions' in info:
                print(f"    Input dimensions: {info['input_dimensions']}")
            if 'num_classes' in info:
                print(f"    Number of classes: {info['num_classes']}")
        except Exception as e:
            print(f"    Error getting info for {model_name}: {e}")
    
    # Show sample predictions
    print("\n4. Sample Predictions:")
    regression_model = SimpleLinearRegression()
    classification_model = SimpleClassifier()
    
    print("Regression model:")
    print(f"  Input [1.0, 1.0] -> Prediction: {regression_model.predict([1.0, 1.0])}")
    print(f"  Input [2.0, 3.0] -> Prediction: {regression_model.predict([2.0, 3.0])}")
    
    print("Classification model:")
    print(f"  Input [1.0, 1.0] -> Class: {classification_model.predict([1.0, 1.0])}")
    print(f"  Input [5.0, 5.0] -> Class: {classification_model.predict([5.0, 5.0])}")
    print(f"  Input [1.0, 5.0] -> Class: {classification_model.predict([1.0, 5.0])}")
    
    # Stop server
    print("\n5. Stopping Model Server...")
    server.stop()


if __name__ == "__main__":
    # Run server
    server = ModelServer(8081)
    server.start()
    
    try:
        print("Server running. Press Ctrl+C to stop.")
        while True:
            time.sleep(1)
    except KeyboardInterrupt:
        print("\nShutting down server...")
        server.stop()