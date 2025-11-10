// Linear Regression Implementation from Scratch
// Week 4: Supervised Learning I

class LinearRegression {
  constructor() {
    this.weights = null;
    this.bias = null;
    this.costHistory = [];
  }

  // Mean Squared Error cost function
  static meanSquaredError(yTrue, yPred) {
    const squaredErrors = yTrue.map((trueVal, i) => Math.pow(trueVal - yPred[i], 2));
    return squaredErrors.reduce((sum, val) => sum + val, 0) / yTrue.length;
  }

  // Fit the model using gradient descent
  fit(X, y, learningRate = 0.01, iterations = 1000) {
    const nSamples = X.length;
    const nFeatures = X[0].length;
    
    // Initialize weights and bias
    this.weights = new Array(nFeatures).fill(0);
    this.bias = 0;
    this.costHistory = [];
    
    // Gradient descent
    for (let i = 0; i < iterations; i++) {
      // Forward pass: make predictions
      const yPred = this.predict(X);
      
      // Calculate cost
      const cost = LinearRegression.meanSquaredError(y, yPred);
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
        this.weights[k] -= learningRate * dw[k];
      }
      this.bias -= learningRate * db;
    }
    
    return this;
  }

  // Make predictions
  predict(X) {
    if (!this.weights || !this.bias) {
      throw new Error("Model not trained yet. Call fit() first.");
    }
    
    return X.map(sample => {
      let prediction = this.bias;
      for (let i = 0; i < this.weights.length; i++) {
        prediction += this.weights[i] * sample[i];
      }
      return prediction;
    });
  }

  // Calculate R-squared score
  score(X, y) {
    const yPred = this.predict(X);
    const yMean = y.reduce((sum, val) => sum + val, 0) / y.length;
    
    const totalSumSquares = y.reduce((sum, val) => sum + Math.pow(val - yMean, 2), 0);
    const residualSumSquares = y.reduce((sum, val, i) => sum + Math.pow(val - yPred[i], 2), 0);
    
    return 1 - (residualSumSquares / totalSumSquares);
  }

  // Get model parameters
  getParams() {
    return {
      weights: [...this.weights],
      bias: this.bias
    };
  }
}

// Polynomial features for non-linear relationships
class PolynomialFeatures {
  constructor(degree = 2) {
    this.degree = degree;
  }

  // Transform features to polynomial features
  transform(X) {
    if (this.degree === 1) return X;
    
    const nSamples = X.length;
    const nFeatures = X[0].length;
    
    // For degree 2, we add x^2 terms and interaction terms
    if (this.degree === 2) {
      const transformed = [];
      
      for (let i = 0; i < nSamples; i++) {
        const sample = X[i];
        const newSample = [...sample]; // Original features
        
        // Add squared terms
        for (let j = 0; j < nFeatures; j++) {
          newSample.push(sample[j] * sample[j]);
        }
        
        // Add interaction terms
        for (let j = 0; j < nFeatures; j++) {
          for (let k = j + 1; k < nFeatures; k++) {
            newSample.push(sample[j] * sample[k]);
          }
        }
        
        transformed.push(newSample);
      }
      
      return transformed;
    }
    
    // For higher degrees, return original features (simplified)
    return X;
  }
}

// Regularization techniques
class RegularizedLinearRegression extends LinearRegression {
  constructor(regularization = 'ridge', alpha = 0.01) {
    super();
    this.regularization = regularization; // 'ridge', 'lasso', or 'elasticnet'
    this.alpha = alpha; // regularization strength
  }

  // Fit with regularization
  fit(X, y, learningRate = 0.01, iterations = 1000) {
    const nSamples = X.length;
    const nFeatures = X[0].length;
    
    // Initialize weights and bias
    this.weights = new Array(nFeatures).fill(0);
    this.bias = 0;
    this.costHistory = [];
    
    // Gradient descent with regularization
    for (let i = 0; i < iterations; i++) {
      // Forward pass: make predictions
      const yPred = this.predict(X);
      
      // Calculate cost with regularization
      let cost = LinearRegression.meanSquaredError(y, yPred);
      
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
        this.weights[k] -= learningRate * dw[k];
      }
      this.bias -= learningRate * db;
    }
    
    return this;
  }
}

// Generate sample data for testing
function generateLinearData(nSamples = 100, noise = 0.5) {
  const X = [];
  const y = [];
  
  for (let i = 0; i < nSamples; i++) {
    const x1 = Math.random() * 10;
    const x2 = Math.random() * 10;
    const trueValue = 2 * x1 + 3 * x2 + 1; // True relationship: y = 2*x1 + 3*x2 + 1
    const noisyValue = trueValue + (Math.random() - 0.5) * noise * 2;
    
    X.push([x1, x2]);
    y.push(noisyValue);
  }
  
  return { X, y };
}

// Demonstration of linear regression
function demonstrateLinearRegression() {
  console.log("Linear Regression Implementation from Scratch");
  console.log("==========================================");

  // Generate sample data
  console.log("\n1. Generating sample data...");
  const { X, y } = generateLinearData(100, 0.5);
  
  // Split data into train and test sets
  const splitIndex = Math.floor(X.length * 0.8);
  const XTrain = X.slice(0, splitIndex);
  const yTrain = y.slice(0, splitIndex);
  const XTest = X.slice(splitIndex);
  const yTest = y.slice(splitIndex);
  
  console.log(`Training set size: ${XTrain.length}`);
  console.log(`Test set size: ${XTest.length}`);

  // Train linear regression model
  console.log("\n2. Training linear regression model...");
  const model = new LinearRegression();
  model.fit(XTrain, yTrain, 0.01, 1000);
  
  // Make predictions
  console.log("\n3. Making predictions...");
  const yPred = model.predict(XTest);
  
  // Evaluate model
  console.log("\n4. Evaluating model...");
  const score = model.score(XTest, yTest);
  console.log(`R-squared score: ${score.toFixed(5)}`);
  
  // Show model parameters
  const params = model.getParams();
  console.log("\n5. Model parameters:");
  console.log(`Weights: [${params.weights.map(w => w.toFixed(5)).join(', ')}]`);
  console.log(`Bias: ${params.bias.toFixed(5)}`);
  console.log("True parameters: [2.00000, 3.00000], bias: 1.00000");
  
  // Train regularized model
  console.log("\n6. Training regularized (Ridge) model...");
  const ridgeModel = new RegularizedLinearRegression('ridge', 0.01);
  ridgeModel.fit(XTrain, yTrain, 0.01, 1000);
  
  const ridgeScore = ridgeModel.score(XTest, yTest);
  console.log(`Ridge model R-squared score: ${ridgeScore.toFixed(5)}`);
  
  const ridgeParams = ridgeModel.getParams();
  console.log("Ridge model parameters:");
  console.log(`Weights: [${ridgeParams.weights.map(w => w.toFixed(5)).join(', ')}]`);
  console.log(`Bias: ${ridgeParams.bias.toFixed(5)}`);
}

// Run demonstrations if this file is executed directly
if (typeof require !== 'undefined' && require.main === module) {
  demonstrateLinearRegression();
}

// Export for use in other modules
if (typeof module !== 'undefined' && module.exports) {
  module.exports = { LinearRegression, PolynomialFeatures, RegularizedLinearRegression, generateLinearData };
}