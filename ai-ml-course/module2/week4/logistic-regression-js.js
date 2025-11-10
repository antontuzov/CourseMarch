// Logistic Regression Implementation from Scratch
// Week 4: Supervised Learning I

class LogisticRegression {
  constructor(learningRate = 0.01, iterations = 1000) {
    this.learningRate = learningRate;
    this.iterations = iterations;
    this.weights = null;
    this.bias = null;
    this.costHistory = [];
  }

  // Sigmoid activation function
  static sigmoid(z) {
    // Clip z to prevent overflow
    const clippedZ = Math.max(Math.min(z, 30), -30);
    return 1 / (1 + Math.exp(-clippedZ));
  }

  // Fit the model using gradient descent
  fit(X, y) {
    const nSamples = X.length;
    const nFeatures = X[0].length;
    
    // Initialize weights and bias
    this.weights = new Array(nFeatures).fill(0);
    this.bias = 0;
    this.costHistory = [];
    
    // Gradient descent
    for (let i = 0; i < this.iterations; i++) {
      // Forward pass: make predictions
      const linearPred = X.map(sample => {
        let pred = this.bias;
        for (let j = 0; j < this.weights.length; j++) {
          pred += this.weights[j] * sample[j];
        }
        return pred;
      });
      
      const yPred = linearPred.map(pred => LogisticRegression.sigmoid(pred));
      
      // Calculate cost (log loss)
      let cost = 0;
      for (let j = 0; j < nSamples; j++) {
        // Avoid log(0) by adding small epsilon
        const epsilon = 1e-15;
        const yHat = Math.max(epsilon, Math.min(1 - epsilon, yPred[j]));
        cost += -(y[j] * Math.log(yHat) + (1 - y[j]) * Math.log(1 - yHat));
      }
      cost /= nSamples;
      this.costHistory.push(cost);
      
      // Calculate gradients
      const dw = new Array(nFeatures).fill(0);
      let db = 0;
      
      for (let j = 0; j < nSamples; j++) {
        const error = yPred[j] - y[j];
        db += error;
        for (let k = 0; k < nFeatures; k++) {
          dw[k] += error * X[j][k];
        }
      }
      
      // Average gradients
      db /= nSamples;
      for (let k = 0; k < nFeatures; k++) {
        dw[k] /= nSamples;
      }
      
      // Update parameters
      for (let k = 0; k < nFeatures; k++) {
        this.weights[k] -= this.learningRate * dw[k];
      }
      this.bias -= this.learningRate * db;
    }
    
    return this;
  }

  // Make predictions (probabilities)
  predict_proba(X) {
    if (!this.weights || !this.bias) {
      throw new Error("Model not trained yet. Call fit() first.");
    }
    
    return X.map(sample => {
      let linearPred = this.bias;
      for (let i = 0; i < this.weights.length; i++) {
        linearPred += this.weights[i] * sample[i];
      }
      return LogisticRegression.sigmoid(linearPred);
    });
  }

  // Make binary predictions
  predict(X, threshold = 0.5) {
    const probabilities = this.predict_proba(X);
    return probabilities.map(prob => prob >= threshold ? 1 : 0);
  }

  // Calculate accuracy
  accuracy(X, y, threshold = 0.5) {
    const predictions = this.predict(X, threshold);
    const correct = predictions.filter((pred, i) => pred === y[i]).length;
    return correct / y.length;
  }

  // Get model parameters
  getParams() {
    return {
      weights: [...this.weights],
      bias: this.bias
    };
  }
}

// Regularized logistic regression
class RegularizedLogisticRegression extends LogisticRegression {
  constructor(learningRate = 0.01, iterations = 1000, regularization = 'ridge', alpha = 0.01) {
    super(learningRate, iterations);
    this.regularization = regularization; // 'ridge', 'lasso'
    this.alpha = alpha; // regularization strength
  }

  // Fit with regularization
  fit(X, y) {
    const nSamples = X.length;
    const nFeatures = X[0].length;
    
    // Initialize weights and bias
    this.weights = new Array(nFeatures).fill(0);
    this.bias = 0;
    this.costHistory = [];
    
    // Gradient descent with regularization
    for (let i = 0; i < this.iterations; i++) {
      // Forward pass: make predictions
      const linearPred = X.map(sample => {
        let pred = this.bias;
        for (let j = 0; j < this.weights.length; j++) {
          pred += this.weights[j] * sample[j];
        }
        return pred;
      });
      
      const yPred = linearPred.map(pred => LogisticRegression.sigmoid(pred));
      
      // Calculate cost with regularization
      let cost = 0;
      for (let j = 0; j < nSamples; j++) {
        // Avoid log(0) by adding small epsilon
        const epsilon = 1e-15;
        const yHat = Math.max(epsilon, Math.min(1 - epsilon, yPred[j]));
        cost += -(y[j] * Math.log(yHat) + (1 - y[j]) * Math.log(1 - yHat));
      }
      cost /= nSamples;
      
      // Add regularization term
      if (this.regularization === 'ridge') {
        const l2Penalty = this.weights.reduce((sum, w) => sum + w * w, 0);
        cost += this.alpha * l2Penalty;
      } else if (this.regularization === 'lasso') {
        const l1Penalty = this.weights.reduce((sum, w) => sum + Math.abs(w), 0);
        cost += this.alpha * l1Penalty;
      }
      
      this.costHistory.push(cost);
      
      // Calculate gradients
      const dw = new Array(nFeatures).fill(0);
      let db = 0;
      
      for (let j = 0; j < nSamples; j++) {
        const error = yPred[j] - y[j];
        db += error;
        for (let k = 0; k < nFeatures; k++) {
          dw[k] += error * X[j][k];
        }
      }
      
      // Average gradients
      db /= nSamples;
      for (let k = 0; k < nFeatures; k++) {
        dw[k] /= nSamples;
      }
      
      // Add regularization gradient
      if (this.regularization === 'ridge') {
        for (let k = 0; k < nFeatures; k++) {
          dw[k] += 2 * this.alpha * this.weights[k];
        }
      } else if (this.regularization === 'lasso') {
        for (let k = 0; k < nFeatures; k++) {
          dw[k] += this.alpha * (this.weights[k] > 0 ? 1 : -1);
        }
      }
      
      // Update parameters
      for (let k = 0; k < nFeatures; k++) {
        this.weights[k] -= this.learningRate * dw[k];
      }
      this.bias -= this.learningRate * db;
    }
    
    return this;
  }
}

// Generate sample data for binary classification
function generateLogisticData(nSamples = 100) {
  const X = [];
  const y = [];
  
  for (let i = 0; i < nSamples; i++) {
    const x1 = Math.random() * 10;
    const x2 = Math.random() * 10;
    
    // Create a linear boundary: if 2*x1 + 3*x2 - 15 > 0, then class 1, else class 0
    const boundary = 2 * x1 + 3 * x2 - 15;
    const probability = 1 / (1 + Math.exp(-boundary)); // Sigmoid transformation
    const classLabel = Math.random() < probability ? 1 : 0;
    
    X.push([x1, x2]);
    y.push(classLabel);
  }
  
  return { X, y };
}

// Demonstration of logistic regression
function demonstrateLogisticRegression() {
  console.log("Logistic Regression Implementation from Scratch");
  console.log("==========================================");

  // Generate sample data
  console.log("\n1. Generating sample data...");
  const { X, y } = generateLogisticData(1000);
  
  // Split data into train and test sets
  const splitIndex = Math.floor(X.length * 0.8);
  const XTrain = X.slice(0, splitIndex);
  const yTrain = y.slice(0, splitIndex);
  const XTest = X.slice(splitIndex);
  const yTest = y.slice(splitIndex);
  
  console.log(`Training set size: ${XTrain.length}`);
  console.log(`Test set size: ${XTest.length}`);

  // Train logistic regression model
  console.log("\n2. Training logistic regression model...");
  const model = new LogisticRegression(0.01, 1000);
  model.fit(XTrain, yTrain);
  
  // Make predictions
  console.log("\n3. Making predictions...");
  const yPred = model.predict(XTest);
  const yPredProba = model.predict_proba(XTest);
  
  // Evaluate model
  console.log("\n4. Evaluating model...");
  const accuracy = model.accuracy(XTest, yTest);
  console.log(`Accuracy: ${(accuracy * 100).toFixed(2)}%`);
  
  // Show model parameters
  const params = model.getParams();
  console.log("\n5. Model parameters:");
  console.log(`Weights: [${params.weights.map(w => w.toFixed(5)).join(', ')}]`);
  console.log(`Bias: ${params.bias.toFixed(5)}`);
  
  // Train regularized model
  console.log("\n6. Training regularized (Ridge) model...");
  const ridgeModel = new RegularizedLogisticRegression(0.01, 1000, 'ridge', 0.01);
  ridgeModel.fit(XTrain, yTrain);
  
  const ridgeAccuracy = ridgeModel.accuracy(XTest, yTest);
  console.log(`Ridge model accuracy: ${(ridgeAccuracy * 100).toFixed(2)}%`);
  
  const ridgeParams = ridgeModel.getParams();
  console.log("Ridge model parameters:");
  console.log(`Weights: [${ridgeParams.weights.map(w => w.toFixed(5)).join(', ')}]`);
  console.log(`Bias: ${ridgeParams.bias.toFixed(5)}`);
  
  // Show some predictions
  console.log("\n7. Sample predictions:");
  for (let i = 0; i < 5; i++) {
    console.log(`  Sample ${i+1}: Features=[${XTest[i].join(', ')}], Actual=${yTest[i]}, Predicted=${yPred[i]}, Probability=${yPredProba[i].toFixed(5)}`);
  }
}

// Run demonstrations if this file is executed directly
if (typeof require !== 'undefined' && require.main === module) {
  demonstrateLogisticRegression();
}

// Export for use in other modules
if (typeof module !== 'undefined' && module.exports) {
  module.exports = { LogisticRegression, RegularizedLogisticRegression, generateLogisticData };
}