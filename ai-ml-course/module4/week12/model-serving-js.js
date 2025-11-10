// Model Serving Implementation with Node.js
// Week 12: Deployment & MLOps

// Simple HTTP server for model serving
const http = require('http');
const url = require('url');

// Simple ML model implementation (linear regression for demonstration)
class SimpleLinearRegression {
  constructor() {
    // Pre-trained model parameters
    this.weights = [0.5, 0.3];
    this.bias = 0.1;
  }

  // Make prediction
  predict(input) {
    if (!Array.isArray(input) || input.length !== this.weights.length) {
      throw new Error(`Input must be an array of length ${this.weights.length}`);
    }
    
    let prediction = this.bias;
    for (let i = 0; i < this.weights.length; i++) {
      prediction += this.weights[i] * input[i];
    }
    
    return prediction;
  }

  // Get model info
  getModelInfo() {
    return {
      modelType: 'Linear Regression',
      inputDimensions: this.weights.length,
      parameters: {
        weights: [...this.weights],
        bias: this.bias
      }
    };
  }
}

// Simple classification model
class SimpleClassifier {
  constructor() {
    // Pre-trained model parameters for 3 classes
    this.centroids = [
      [1.0, 1.0],  // Class 0
      [5.0, 5.0],  // Class 1
      [1.0, 5.0]   // Class 2
    ];
  }

  // Predict class
  predict(input) {
    if (!Array.isArray(input) || input.length !== 2) {
      throw new Error('Input must be an array of length 2');
    }
    
    let minDistance = Infinity;
    let predictedClass = -1;
    
    // Find closest centroid
    for (let i = 0; i < this.centroids.length; i++) {
      const centroid = this.centroids[i];
      const distance = Math.sqrt(
        Math.pow(input[0] - centroid[0], 2) + 
        Math.pow(input[1] - centroid[1], 2)
      );
      
      if (distance < minDistance) {
        minDistance = distance;
        predictedClass = i;
      }
    }
    
    return predictedClass;
  }

  // Get model info
  getModelInfo() {
    return {
      modelType: 'K-Means Classifier',
      numClasses: this.centroids.length,
      centroids: this.centroids.map((c, i) => ({ class: i, centroid: [...c] }))
    };
  }
}

// Model registry
class ModelRegistry {
  constructor() {
    this.models = new Map();
    this.loadModels();
  }

  // Load pre-trained models
  loadModels() {
    // Load regression model
    const regressionModel = new SimpleLinearRegression();
    this.models.set('regression', regressionModel);
    
    // Load classification model
    const classificationModel = new SimpleClassifier();
    this.models.set('classification', classificationModel);
    
    console.log('Loaded models into registry:');
    console.log(`  - regression: ${regressionModel.getModelInfo().modelType}`);
    console.log(`  - classification: ${classificationModel.getModelInfo().modelType}`);
  }

  // Get model by name
  getModel(name) {
    return this.models.get(name);
  }

  // List all models
  listModels() {
    return Array.from(this.models.keys());
  }

  // Get model info
  getModelInfo(name) {
    const model = this.models.get(name);
    if (!model) {
      throw new Error(`Model '${name}' not found`);
    }
    return model.getModelInfo();
  }
}

// Model server
class ModelServer {
  constructor(port = 8080) {
    this.port = port;
    this.registry = new ModelRegistry();
    this.server = null;
  }

  // Start the server
  start() {
    this.server = http.createServer((req, res) => {
      this.handleRequest(req, res);
    });
    
    this.server.listen(this.port, () => {
      console.log(`Model Server running at http://localhost:${this.port}/`);
      console.log('Available endpoints:');
      console.log('  GET  /models                  - List all models');
      console.log('  GET  /models/{name}           - Get model info');
      console.log('  POST /predict/{name}          - Make prediction');
      console.log('  GET  /health                  - Health check');
    });
  }

  // Handle HTTP requests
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
      // Route requests
      if (method === 'GET' && pathname === '/models') {
        this.handleListModels(req, res);
      } else if (method === 'GET' && pathname.startsWith('/models/')) {
        const modelName = pathname.split('/')[2];
        this.handleGetModelInfo(req, res, modelName);
      } else if (method === 'POST' && pathname.startsWith('/predict/')) {
        const modelName = pathname.split('/')[2];
        this.handlePredict(req, res, modelName);
      } else if (method === 'GET' && pathname === '/health') {
        this.handleHealthCheck(req, res);
      } else {
        this.handleNotFound(req, res);
      }
    } catch (error) {
      this.handleError(req, res, error);
    }
  }

  // Handle list models request
  handleListModels(req, res) {
    const models = this.registry.listModels();
    this.sendJsonResponse(res, 200, { models });
  }

  // Handle get model info request
  handleGetModelInfo(req, res, modelName) {
    try {
      const modelInfo = this.registry.getModelInfo(modelName);
      this.sendJsonResponse(res, 200, { model: modelName, info: modelInfo });
    } catch (error) {
      this.sendJsonResponse(res, 404, { error: error.message });
    }
  }

  // Handle prediction request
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
        
        const model = this.registry.getModel(modelName);
        if (!model) {
          this.sendJsonResponse(res, 404, { error: `Model '${modelName}' not found` });
          return;
        }
        
        const prediction = model.predict(input);
        this.sendJsonResponse(res, 200, { 
          model: modelName, 
          input: input,
          prediction: prediction 
        });
      } catch (error) {
        this.sendJsonResponse(res, 400, { error: `Invalid JSON: ${error.message}` });
      }
    });
  }

  // Handle health check request
  handleHealthCheck(req, res) {
    this.sendJsonResponse(res, 200, { 
      status: 'healthy',
      timestamp: new Date().toISOString(),
      uptime: process.uptime()
    });
  }

  // Handle not found
  handleNotFound(req, res) {
    this.sendJsonResponse(res, 404, { error: 'Not Found' });
  }

  // Handle errors
  handleError(req, res, error) {
    console.error('Server error:', error);
    this.sendJsonResponse(res, 500, { error: 'Internal Server Error' });
  }

  // Send JSON response
  sendJsonResponse(res, statusCode, data) {
    res.writeHead(statusCode, { 'Content-Type': 'application/json' });
    res.end(JSON.stringify(data, null, 2));
  }

  // Stop the server
  stop() {
    if (this.server) {
      this.server.close(() => {
        console.log('Model server stopped');
      });
    }
  }
}

// Client for testing the model server
class ModelClient {
  constructor(baseUrl = 'http://localhost:8080') {
    this.baseUrl = baseUrl;
  }

  // List models
  async listModels() {
    const response = await fetch(`${this.baseUrl}/models`);
    return response.json();
  }

  // Get model info
  async getModelInfo(modelName) {
    const response = await fetch(`${this.baseUrl}/models/${modelName}`);
    return response.json();
  }

  // Make prediction
  async predict(modelName, input) {
    const response = await fetch(`${this.baseUrl}/predict/${modelName}`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ input })
    });
    return response.json();
  }

  // Health check
  async healthCheck() {
    const response = await fetch(`${this.baseUrl}/health`);
    return response.json();
  }
}

// Demonstration of model serving
function demonstrateModelServing() {
  console.log("Model Serving Implementation with Node.js");
  console.log("==================================");

  // Create and start model server
  console.log("\n1. Starting Model Server...");
  const server = new ModelServer(8080);
  server.start();
  
  // Give server time to start
  setTimeout(() => {
    // Create client for testing
    console.log("\n2. Testing Model Server with Client...");
    const client = new ModelClient('http://localhost:8080');
    
    // Test health check
    client.healthCheck()
      .then(response => {
        console.log("Health check response:", response);
      })
      .catch(error => {
        console.error("Health check failed:", error);
      });
    
    // Test list models
    client.listModels()
      .then(response => {
        console.log("Available models:", response.models);
      })
      .catch(error => {
        console.error("List models failed:", error);
      });
    
    // Test regression model
    client.predict('regression', [2.0, 3.0])
      .then(response => {
        console.log("Regression prediction:", response);
      })
      .catch(error => {
        console.error("Regression prediction failed:", error);
      });
    
    // Test classification model
    client.predict('classification', [2.0, 2.0])
      .then(response => {
        console.log("Classification prediction:", response);
      })
      .catch(error => {
        console.error("Classification prediction failed:", error);
      });
    
    // Test model info
    client.getModelInfo('regression')
      .then(response => {
        console.log("Regression model info:", response.info);
      })
      .catch(error => {
        console.error("Get model info failed:", error);
      });
    
    // Stop server after tests
    setTimeout(() => {
      console.log("\n3. Stopping Model Server...");
      server.stop();
    }, 3000);
    
  }, 1000);
  
  // Show model registry
  console.log("\n4. Model Registry Details:");
  const registry = new ModelRegistry();
  const models = registry.listModels();
  
  models.forEach(modelName => {
    try {
      const info = registry.getModelInfo(modelName);
      console.log(`  ${modelName}:`);
      console.log(`    Type: ${info.modelType}`);
      if (info.inputDimensions) {
        console.log(`    Input dimensions: ${info.inputDimensions}`);
      }
      if (info.numClasses) {
        console.log(`    Number of classes: ${info.numClasses}`);
      }
    } catch (error) {
      console.error(`    Error getting info for ${modelName}:`, error.message);
    }
  });
  
  // Show sample predictions
  console.log("\n5. Sample Predictions:");
  const regressionModel = new SimpleLinearRegression();
  const classificationModel = new SimpleClassifier();
  
  console.log("Regression model:");
  console.log(`  Input [1.0, 1.0] -> Prediction: ${regressionModel.predict([1.0, 1.0])}`);
  console.log(`  Input [2.0, 3.0] -> Prediction: ${regressionModel.predict([2.0, 3.0])}`);
  
  console.log("Classification model:");
  console.log(`  Input [1.0, 1.0] -> Class: ${classificationModel.predict([1.0, 1.0])}`);
  console.log(`  Input [5.0, 5.0] -> Class: ${classificationModel.predict([5.0, 5.0])}`);
  console.log(`  Input [1.0, 5.0] -> Class: ${classificationModel.predict([1.0, 5.0])}`);
}

// Run server if this file is executed directly
if (require.main === module) {
  const server = new ModelServer(8080);
  server.start();
  
  // Handle graceful shutdown
  process.on('SIGINT', () => {
    console.log('\nShutting down server...');
    server.stop();
    process.exit(0);
  });
}

// Export for use in other modules
if (typeof module !== 'undefined' && module.exports) {
  module.exports = { 
    SimpleLinearRegression, 
    SimpleClassifier, 
    ModelRegistry, 
    ModelServer, 
    ModelClient,
    demonstrateModelServing
  };
}