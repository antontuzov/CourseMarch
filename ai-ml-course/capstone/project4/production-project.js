/**
 * Capstone Project 4: Production Project
 * Deployed ML application with web interface using Node.js
 */

const http = require('http');
const url = require('url');
const fs = require('fs');

// Simple ML Models for demonstration
class SimpleClassifier {
  constructor() {
    // Pre-trained model parameters for demonstration
    this.centroids = [
      [1.0, 1.0, 1.0, 1.0],  // Class 0
      [5.0, 5.0, 5.0, 5.0],  // Class 1
      [1.0, 5.0, 1.0, 5.0]   // Class 2
    ];
    this.isFitted = true;
  }

  predict(input) {
    if (!this.isFitted) {
      throw new Error("Model must be fitted before prediction");
    }
    
    if (!Array.isArray(input)) {
      throw new Error("Input must be an array");
    }
    
    // Find closest centroid
    let minDistance = Infinity;
    let predictedClass = -1;
    
    for (let i = 0; i < this.centroids.length; i++) {
      const centroid = this.centroids[i];
      if (input.length !== centroid.length) {
        throw new Error(`Input must have ${centroid.length} features`);
      }
      
      let distance = 0;
      for (let j = 0; j < input.length; j++) {
        distance += Math.pow(input[j] - centroid[j], 2);
      }
      distance = Math.sqrt(distance);
      
      if (distance < minDistance) {
        minDistance = distance;
        predictedClass = i;
      }
    }
    
    return predictedClass;
  }

  predict_proba(input) {
    if (!this.isFitted) {
      throw new Error("Model must be fitted before prediction");
    }
    
    if (!Array.isArray(input)) {
      throw new Error("Input must be an array");
    }
    
    // Calculate distances to all centroids
    const distances = [];
    for (let i = 0; i < this.centroids.length; i++) {
      const centroid = this.centroids[i];
      if (input.length !== centroid.length) {
        throw new Error(`Input must have ${centroid.length} features`);
      }
      
      let distance = 0;
      for (let j = 0; j < input.length; j++) {
        distance += Math.pow(input[j] - centroid[j], 2);
      }
      distance = Math.sqrt(distance);
      distances.push(distance);
    }
    
    // Convert distances to probabilities (inverse distance weighting)
    const invertedDistances = distances.map(d => 1 / (d + 1e-8)); // Add small value to avoid division by zero
    const sumInverted = invertedDistances.reduce((sum, val) => sum + val, 0);
    const probabilities = invertedDistances.map(d => d / sumInverted);
    
    return probabilities;
  }
}

class SimpleRegressor {
  constructor() {
    // Pre-trained model parameters for demonstration
    this.weights = [0.5, 0.3, 0.2, 0.1, 0.4];
    this.bias = 0.1;
    this.isFitted = true;
  }

  predict(input) {
    if (!this.isFitted) {
      throw new Error("Model must be fitted before prediction");
    }
    
    if (!Array.isArray(input)) {
      throw new Error("Input must be an array");
    }
    
    if (input.length !== this.weights.length) {
      throw new Error(`Input must have ${this.weights.length} features`);
    }
    
    let prediction = this.bias;
    for (let i = 0; i < this.weights.length; i++) {
      prediction += this.weights[i] * input[i];
    }
    
    return prediction;
  }
}

// Model Manager
class ModelManager {
  constructor() {
    this.models = new Map();
    this.modelMetadata = new Map();
  }

  registerModel(name, model, modelType, description = "") {
    this.models.set(name, model);
    this.modelMetadata.set(name, {
      type: modelType,
      description: description,
      registeredAt: Date.now()
    });
    console.log(`Model '${name}' registered successfully`);
  }

  getModel(name) {
    return this.models.get(name);
  }

  listModels() {
    return Array.from(this.models.keys());
  }

  getModelInfo(name) {
    if (this.modelMetadata.has(name)) {
      const info = { ...this.modelMetadata.get(name) };
      info.name = name;
      return info;
    }
    return null;
  }
}

// Create model manager instance
const modelManager = new ModelManager();

// HTML Template for the web interface
const HTML_TEMPLATE = `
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
                <!-- Model list will be populated by JavaScript -->
            </div>
        </div>
        
        <div class="prediction-form">
            <h2>Make Prediction</h2>
            <form id="predictionForm">
                <div class="form-group">
                    <label for="modelSelect">Select Model:</label>
                    <select id="modelSelect" name="model" required>
                        <option value="">-- Select a model --</option>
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
        // Fetch and display models
        fetch('/api/models')
            .then(response => response.json())
            .then(data => {
                const modelList = document.getElementById('modelList');
                const modelSelect = document.getElementById('modelSelect');
                
                data.models.forEach(model => {
                    // Add to model list
                    const modelItem = document.createElement('div');
                    modelItem.className = 'model-item';
                    modelItem.innerHTML = \`<strong>\${model.name}</strong> (\${model.type})<br><small>\${model.description}</small>\`;
                    modelList.appendChild(modelItem);
                    
                    // Add to select dropdown
                    const option = document.createElement('option');
                    option.value = model.name;
                    option.textContent = model.name;
                    modelSelect.appendChild(option);
                });
            })
            .catch(error => {
                console.error('Error fetching models:', error);
            });
        
        // Handle form submission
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
                fetch(\`/api/predict/\${modelName}\`, {
                    method: 'POST',
                    headers: {
                        'Content-Type': 'application/json',
                    },
                    body: JSON.stringify({input: inputArray})
                })
                .then(response => response.json())
                .then(data => {
                    if (data.error) {
                        showResult(\`Error: \${data.error}\`, 'error');
                    } else {
                        let resultText = \`Prediction: \${JSON.stringify(data.prediction)}<br>Model: \${data.model}\`;
                        if (data.probabilities) {
                            resultText += \`<br>Probabilities: \${JSON.stringify(data.probabilities)}\`;
                        }
                        showResult(resultText, 'result');
                    }
                })
                .catch(error => {
                    showResult(\`Error: \${error.message}\`, 'error');
                });
                
            } catch (e) {
                showResult(\`Error parsing input: \${e.message}\`, 'error');
            }
        });
        
        function showResult(message, type) {
            const resultDiv = document.getElementById('predictionResult');
            resultDiv.innerHTML = \`<div class="\${type}">\${message}</div>\`;
        }
    </script>
</body>
</html>
`;

// HTTP Request Handler
class RequestHandler {
  constructor(modelManager) {
    this.modelManager = modelManager;
  }

  handleRequest(req, res) {
    const parsedUrl = url.parse(req.url, true);
    const pathname = parsedUrl.pathname;
    const method = req.method;

    // Set CORS headers
    res.setHeader('Access-Control-Allow-Origin', '*');
    res.setHeader('Access-Control-Allow-Methods', 'GET, POST, OPTIONS');
    res.setHeader('Access-Control-Allow-Headers', 'Content-Type');

    // Handle preflight requests
    if (method === 'OPTIONS') {
      res.writeHead(200);
      res.end();
      return;
    }

    try {
      if (method === 'GET' && pathname === '/') {
        this.handleMainPage(req, res);
      } else if (method === 'GET' && pathname === '/api/models') {
        this.handleListModels(req, res);
      } else if (method === 'GET' && pathname.startsWith('/api/models/')) {
        const modelName = pathname.split('/')[3];
        this.handleGetModelInfo(req, res, modelName);
      } else if (method === 'POST' && pathname.startsWith('/api/predict/')) {
        const modelName = pathname.split('/')[3];
        this.handlePredict(req, res, modelName);
      } else {
        this.handleNotFound(req, res);
      }
    } catch (error) {
      this.handleError(req, res, error);
    }
  }

  handleMainPage(req, res) {
    res.writeHead(200, { 'Content-Type': 'text/html' });
    res.end(HTML_TEMPLATE);
  }

  handleListModels(req, res) {
    const models = [];
    for (const name of this.modelManager.listModels()) {
      const info = this.modelManager.getModelInfo(name);
      if (info) {
        info.name = name;
        models.push(info);
      }
    }
    
    this.sendJsonResponse(res, 200, { models });
  }

  handleGetModelInfo(req, res, modelName) {
    const info = this.modelManager.getModelInfo(modelName);
    if (info) {
      info.name = modelName;
      this.sendJsonResponse(res, 200, { model: info });
    } else {
      this.sendJsonResponse(res, 404, { error: `Model ${modelName} not found` });
    }
  }

  handlePredict(req, res, modelName) {
    let body = '';
    
    req.on('data', chunk => {
      body += chunk.toString();
    });
    
    req.on('end', () => {
      try {
        const requestData = JSON.parse(body);
        const input = requestData.input;
        
        if (!input) {
          this.sendJsonResponse(res, 400, { error: 'Missing input data' });
          return;
        }
        
        const model = this.modelManager.getModel(modelName);
        if (!model) {
          this.sendJsonResponse(res, 404, { error: `Model '${modelName}' not found` });
          return;
        }
        
        const prediction = model.predict(input);
        
        // For classification, also get probabilities if available
        const response = {
          model: modelName,
          input: input,
          prediction: prediction
        };
        
        if (typeof model.predict_proba === 'function') {
          try {
            const probabilities = model.predict_proba(input);
            response.probabilities = probabilities;
          } catch (e) {
            // Ignore if probabilities cannot be computed
          }
        }
        
        this.sendJsonResponse(res, 200, response);
      } catch (error) {
        this.sendJsonResponse(res, 400, { error: `Invalid JSON: ${error.message}` });
      }
    });
  }

  handleNotFound(req, res) {
    this.sendJsonResponse(res, 404, { error: 'Not Found' });
  }

  handleError(req, res, error) {
    console.error('Server error:', error);
    this.sendJsonResponse(res, 500, { error: 'Internal Server Error' });
  }

  sendJsonResponse(res, statusCode, data) {
    res.writeHead(statusCode, { 'Content-Type': 'application/json' });
    res.end(JSON.stringify(data, null, 2));
  }
}

// Train and register sample models
function trainAndRegisterModels() {
  console.log("Training and registering sample models...");
  
  // Create and register classification model
  console.log("  Creating classification model...");
  const clfModel = new SimpleClassifier();
  
  // Register model
  modelManager.registerModel(
    'iris_classifier',
    clfModel,
    'classification',
    'Simple classifier trained on synthetic data'
  );
  
  // Create and register regression model
  console.log("  Creating regression model...");
  const regModel = new SimpleRegressor();
  
  // Register model
  modelManager.registerModel(
    'house_price_predictor',
    regModel,
    'regression',
    'Simple regression model for house price prediction'
  );
  
  console.log("Model creation and registration completed.");
}

// Web Server
class WebServer {
  constructor(port = 3000) {
    this.port = port;
    this.requestHandler = new RequestHandler(modelManager);
    this.server = null;
  }

  start() {
    this.server = http.createServer((req, res) => {
      this.requestHandler.handleRequest(req, res);
    });
    
    this.server.listen(this.port, () => {
      console.log("Production Project - Capstone Project 4");
      console.log("=====================================");
      console.log(`Server running at http://localhost:${this.port}/`);
      console.log("Available endpoints:");
      console.log("  GET  /                     - Main web interface");
      console.log("  GET  /api/models           - List all models");
      console.log("  GET  /api/models/{name}    - Get model information");
      console.log("  POST /api/predict/{name}   - Make prediction");
      console.log("Press Ctrl+C to stop the server");
    });
  }

  stop() {
    if (this.server) {
      this.server.close(() => {
        console.log('Server stopped');
      });
    }
  }
}

function demonstrateProductionProject() {
  // Train and register models
  trainAndRegisterModels();
  
  // Show available models
  console.log("\nAvailable models:");
  for (const name of modelManager.listModels()) {
    const info = modelManager.getModelInfo(name);
    console.log(`  - ${name}: ${info.type} - ${info.description}`);
  }
  
  // Example API usage
  console.log("\nExample API usage:");
  console.log("  GET  /api/models          # List all models");
  console.log("  GET  /api/models/iris_classifier   # Get model info");
  console.log("  POST /api/predict/iris_classifier  # Make prediction");
  console.log("    Body: {\"input\": [5.1, 3.5, 1.4, 0.2]}");
  
  // Start web server
  console.log("\nStarting web server...");
  const server = new WebServer(3000);
  server.start();
  
  // Handle graceful shutdown
  process.on('SIGINT', () => {
    console.log('\nShutting down server...');
    server.stop();
    process.exit(0);
  });
}

// Run demonstration if this file is executed directly
if (typeof require !== 'undefined' && require.main === module) {
  demonstrateProductionProject();
}

// Export classes for use in other modules
if (typeof module !== 'undefined' && module.exports) {
  module.exports = { 
    SimpleClassifier, 
    SimpleRegressor, 
    ModelManager, 
    RequestHandler, 
    WebServer,
    demonstrateProductionProject
  };
}