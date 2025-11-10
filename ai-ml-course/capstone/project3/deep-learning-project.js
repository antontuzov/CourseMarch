/**
 * Capstone Project 3: Deep Learning Project
 * Implementation of neural networks from scratch and using popular frameworks
 */

// Neural Network from Scratch
class NeuralNetwork {
  /**
   * Initialize neural network
   * @param {number[]} layers - List of integers representing number of neurons in each layer
   * @param {number} learningRate - Learning rate for gradient descent
   * @param {string} activation - Activation function ('relu', 'sigmoid', 'tanh')
   */
  constructor(layers, learningRate = 0.01, activation = 'relu') {
    this.layers = layers;
    this.learningRate = learningRate;
    this.activation = activation;
    this.weights = [];
    this.biases = [];
    this.activations = [];
    this.initializeParameters();
  }

  /** Initialize weights and biases */
  initializeParameters() {
    for (let i = 0; i < this.layers.length - 1; i++) {
      // Xavier initialization
      const w = this.randn([this.layers[i], this.layers[i + 1]])
        .map(val => val * Math.sqrt(2.0 / this.layers[i]));
      const b = new Array(this.layers[i + 1]).fill(0);
      this.weights.push(w);
      this.biases.push(b);
    }
  }

  /** Generate random normal distributed values */
  randn(shape) {
    const result = [];
    if (shape.length === 1) {
      for (let i = 0; i < shape[0]; i++) {
        // Box-Muller transform for normal distribution
        const u1 = Math.random();
        const u2 = Math.random();
        const z0 = Math.sqrt(-2.0 * Math.log(u1)) * Math.cos(2.0 * Math.PI * u2);
        result.push(z0);
      }
    } else if (shape.length === 2) {
      for (let i = 0; i < shape[0]; i++) {
        const row = [];
        for (let j = 0; j < shape[1]; j++) {
          const u1 = Math.random();
          const u2 = Math.random();
          const z0 = Math.sqrt(-2.0 * Math.log(u1)) * Math.cos(2.0 * Math.PI * u2);
          row.push(z0);
        }
        result.push(row);
      }
    }
    return result;
  }

  /** Apply activation function */
  activate(z, activationType) {
    if (activationType === 'relu') {
      return z.map(val => Math.max(0, val));
    } else if (activationType === 'sigmoid') {
      // Clip z to prevent overflow
      return z.map(val => {
        const clipped = Math.max(-500, Math.min(500, val));
        return 1 / (1 + Math.exp(-clipped));
      });
    } else if (activationType === 'tanh') {
      return z.map(Math.tanh);
    } else if (activationType === 'softmax') {
      // For numerical stability
      const maxVal = Math.max(...z);
      const expZ = z.map(val => Math.exp(val - maxVal));
      const sumExpZ = expZ.reduce((sum, val) => sum + val, 0);
      return expZ.map(val => val / sumExpZ);
    } else {
      return z; // Linear activation
    }
  }

  /** Compute derivative of activation function */
  activateDerivative(z, activationType) {
    if (activationType === 'relu') {
      return z.map(val => val > 0 ? 1 : 0);
    } else if (activationType === 'sigmoid') {
      const s = this.activate(z, 'sigmoid');
      return s.map((val, i) => val * (1 - val));
    } else if (activationType === 'tanh') {
      return z.map(val => 1 - Math.tanh(val) ** 2);
    } else {
      return z.map(() => 1); // Derivative of linear is 1
    }
  }

  /** Matrix multiplication */
  matmul(a, b) {
    const result = [];
    for (let i = 0; i < a.length; i++) {
      const row = [];
      for (let j = 0; j < b[0].length; j++) {
        let sum = 0;
        for (let k = 0; k < b.length; k++) {
          sum += a[i][k] * b[k][j];
        }
        row.push(sum);
      }
      result.push(row);
    }
    return result;
  }

  /** Matrix addition */
  matadd(a, b) {
    if (typeof b[0] === 'number') {
      // b is a vector
      return a.map((row, i) => row.map((val, j) => val + (b[j] || 0)));
    } else {
      // b is a matrix
      return a.map((row, i) => row.map((val, j) => val + b[i][j]));
    }
  }

  /** Element-wise multiplication */
  matmulElement(a, b) {
    return a.map((row, i) => row.map((val, j) => val * b[i][j]));
  }

  /** Transpose matrix */
  transpose(matrix) {
    const result = [];
    for (let i = 0; i < matrix[0].length; i++) {
      const row = [];
      for (let j = 0; j < matrix.length; j++) {
        row.push(matrix[j][i]);
      }
      result.push(row);
    }
    return result;
  }

  /** Forward propagation through the network */
  forwardPropagation(X) {
    this.activations = [X];
    let A = X;

    for (let i = 0; i < this.weights.length; i++) {
      const Z = this.matadd(this.matmul(A, this.weights[i]), this.biases[i]);

      // Use softmax for output layer in classification
      let activationType = this.activation;
      if (i === this.weights.length - 1 && this.layers[this.layers.length - 1] > 1) {
        activationType = 'softmax';
      }

      A = this.activate(Z, activationType);
      this.activations.push(A);
    }

    return this.activations[this.activations.length - 1];
  }

  /** Compute cost function */
  computeCost(yTrue, yPred) {
    const m = yTrue.length;

    if (yTrue[0].length === 1) {
      // Binary classification
      // Clip predictions to prevent log(0)
      const clippedPred = yPred.map(row => [
        Math.max(1e-15, Math.min(1 - 1e-15, row[0]))
      ]);
      let cost = 0;
      for (let i = 0; i < m; i++) {
        cost += -(yTrue[i][0] * Math.log(clippedPred[i][0]) + 
                 (1 - yTrue[i][0]) * Math.log(1 - clippedPred[i][0]));
      }
      return cost / m;
    } else {
      // Multi-class classification
      // Clip predictions to prevent log(0)
      const clippedPred = yPred.map(row => 
        row.map(val => Math.max(1e-15, Math.min(1 - 1e-15, val)))
      );
      let cost = 0;
      for (let i = 0; i < m; i++) {
        for (let j = 0; j < yTrue[i].length; j++) {
          cost += -yTrue[i][j] * Math.log(clippedPred[i][j]);
        }
      }
      return cost / m;
    }
  }

  /** Backward propagation to compute gradients */
  backwardPropagation(yTrue) {
    const m = yTrue.length;
    const grads = {};

    // Initialize gradient computation
    let dA = this.activations[this.activations.length - 1].map((row, i) => 
      row.map((val, j) => val - yTrue[i][j])
    );

    // Backpropagate through layers
    for (let i = this.weights.length - 1; i >= 0; i--) {
      const Z = this.matadd(
        this.matmul(this.activations[i], this.weights[i]), 
        this.biases[i]
      );

      // Determine activation type
      let activationType = this.activation;
      if (i === this.weights.length - 1 && this.layers[this.layers.length - 1] > 1) {
        activationType = 'softmax';
      }

      const dZ = this.matmulElement(dA, this.activateDerivative(Z, activationType));
      
      // Compute gradients
      const dW = this.matmul(this.transpose(this.activations[i]), dZ).map(row => 
        row.map(val => val / m)
      );
      const db = dZ.reduce((sum, row) => 
        row.map((val, j) => (sum[j] || 0) + val), []
      ).map(val => val / m);
      
      dA = this.matmul(dZ, this.transpose(this.weights[i]));

      // Store gradients
      grads[`dW${i + 1}`] = dW;
      grads[`db${i + 1}`] = db;
    }

    return grads;
  }

  /** Update weights and biases using gradient descent */
  updateParameters(grads) {
    for (let i = 0; i < this.weights.length; i++) {
      // Update weights
      for (let j = 0; j < this.weights[i].length; j++) {
        for (let k = 0; k < this.weights[i][j].length; k++) {
          this.weights[i][j][k] -= this.learningRate * grads[`dW${i + 1}`][j][k];
        }
      }
      
      // Update biases
      for (let j = 0; j < this.biases[i].length; j++) {
        this.biases[i][j] -= this.learningRate * grads[`db${i + 1}`][j];
      }
    }
  }

  /** Train the neural network */
  fit(X, y, epochs = 1000, verbose = true) {
    const costs = [];

    for (let i = 0; i < epochs; i++) {
      // Forward propagation
      const yPred = this.forwardPropagation(X);

      // Compute cost
      const cost = this.computeCost(y, yPred);
      costs.push(cost);

      // Backward propagation
      const grads = this.backwardPropagation(y);

      // Update parameters
      this.updateParameters(grads);

      // Print cost every 100 epochs
      if (verbose && i % 100 === 0) {
        console.log(`Cost after epoch ${i}: ${cost.toFixed(4)}`);
      }
    }

    return costs;
  }

  /** Make predictions */
  predict(X) {
    const yPred = this.forwardPropagation(X);

    if (yPred[0].length === 1) {
      // Binary classification
      return yPred.map(row => row[0] > 0.5 ? 1 : 0);
    } else {
      // Multi-class classification
      return yPred.map(row => {
        let maxIndex = 0;
        for (let i = 1; i < row.length; i++) {
          if (row[i] > row[maxIndex]) {
            maxIndex = i;
          }
        }
        return maxIndex;
      });
    }
  }

  /** Predict class probabilities */
  predictProba(X) {
    return this.forwardPropagation(X);
  }
}

// Convolutional Neural Network Layer
class ConvLayer {
  /**
   * Simple convolutional layer implementation
   * @param {number} numFilters - Number of filters
   * @param {number} filterSize - Size of filters
   */
  constructor(numFilters = 8, filterSize = 3) {
    this.numFilters = numFilters;
    this.filterSize = filterSize;
    // Initialize filters with random values
    this.filters = [];
    for (let i = 0; i < numFilters; i++) {
      const filter = [];
      for (let j = 0; j < filterSize; j++) {
        const row = [];
        for (let k = 0; k < filterSize; k++) {
          row.push(Math.random() / (filterSize * filterSize));
        }
        filter.push(row);
      }
      this.filters.push(filter);
    }
  }

  /** Generate all possible image regions using valid padding */
  *iterateRegions(image) {
    const h = image.length;
    const w = image[0].length;
    for (let i = 0; i < h - this.filterSize + 1; i++) {
      for (let j = 0; j < w - this.filterSize + 1; j++) {
        const imRegion = [];
        for (let k = 0; k < this.filterSize; k++) {
          const row = [];
          for (let l = 0; l < this.filterSize; l++) {
            row.push(image[i + k][j + l]);
          }
          imRegion.push(row);
        }
        yield { imRegion, i, j };
      }
    }
  }

  /** Forward pass of convolutional layer */
  forward(input) {
    this.lastInput = input;
    const h = input.length;
    const w = input[0].length;
    const output = [];
    
    // Initialize output array
    for (let i = 0; i < h - this.filterSize + 1; i++) {
      const row = [];
      for (let j = 0; j < w - this.filterSize + 1; j++) {
        const depth = [];
        for (let k = 0; k < this.numFilters; k++) {
          depth.push(0);
        }
        row.push(depth);
      }
      output.push(row);
    }
    
    // Apply convolution
    for (const { imRegion, i, j } of this.iterateRegions(input)) {
      for (let f = 0; f < this.numFilters; f++) {
        let sum = 0;
        for (let k = 0; k < this.filterSize; k++) {
          for (let l = 0; l < this.filterSize; l++) {
            sum += imRegion[k][l] * this.filters[f][k][l];
          }
        }
        output[i][j][f] = sum;
      }
    }
    
    return output;
  }
}

class MaxPoolLayer {
  /**
   * Simple max pooling layer implementation
   * @param {number} poolSize - Size of pooling window
   */
  constructor(poolSize = 2) {
    this.poolSize = poolSize;
  }

  /** Generate non-overlapping image regions to pool over */
  *iterateRegions(image) {
    const h = image.length;
    const w = image[0].length;
    const newH = Math.floor(h / this.poolSize);
    const newW = Math.floor(w / this.poolSize);
    
    for (let i = 0; i < newH; i++) {
      for (let j = 0; j < newW; j++) {
        const imRegion = [];
        for (let k = 0; k < this.poolSize; k++) {
          const row = [];
          for (let l = 0; l < this.poolSize; l++) {
            const rowIndex = i * this.poolSize + k;
            const colIndex = j * this.poolSize + l;
            if (rowIndex < h && colIndex < w) {
              row.push(image[rowIndex][colIndex]);
            } else {
              row.push([]);
            }
          }
          imRegion.push(row);
        }
        yield { imRegion, i, j };
      }
    }
  }

  /** Forward pass of max pooling layer */
  forward(input) {
    this.lastInput = input;
    const h = input.length;
    const w = input[0].length;
    const numFilters = input[0][0].length;
    const newH = Math.floor(h / this.poolSize);
    const newW = Math.floor(w / this.poolSize);
    
    const output = [];
    
    // Initialize output array
    for (let i = 0; i < newH; i++) {
      const row = [];
      for (let j = 0; j < newW; j++) {
        const depth = [];
        for (let k = 0; k < numFilters; k++) {
          depth.push(0);
        }
        row.push(depth);
      }
      output.push(row);
    }
    
    // Apply max pooling
    for (const { imRegion, i, j } of this.iterateRegions(input)) {
      for (let f = 0; f < numFilters; f++) {
        let maxVal = -Infinity;
        for (let k = 0; k < this.poolSize; k++) {
          for (let l = 0; l < this.poolSize; l++) {
            if (k < imRegion.length && l < imRegion[k].length && f < imRegion[k][l].length) {
              maxVal = Math.max(maxVal, imRegion[k][l][f]);
            }
          }
        }
        output[i][j][f] = maxVal;
      }
    }
    
    return output;
  }
}

// Data Generator for demonstration
class DataGenerator {
  /** Generate sample classification data */
  static generateClassificationData(nSamples = 1000, nFeatures = 20, nClasses = 3) {
    // Generate random data for demonstration
    const X = [];
    const y = [];
    
    for (let i = 0; i < nSamples; i++) {
      const row = [];
      for (let j = 0; j < nFeatures; j++) {
        row.push(Math.random() * 10 - 5); // Random values between -5 and 5
      }
      X.push(row);
      
      // Generate random class label
      y.push(Math.floor(Math.random() * nClasses));
    }
    
    // One-hot encode labels for multi-class
    const yEncoded = [];
    for (let i = 0; i < nSamples; i++) {
      const row = new Array(nClasses).fill(0);
      row[y[i]] = 1;
      yEncoded.push(row);
    }
    
    return { X, y, yEncoded };
  }

  /** Generate sample regression data */
  static generateRegressionData(nSamples = 1000, nFeatures = 20) {
    const X = [];
    const y = [];
    
    for (let i = 0; i < nSamples; i++) {
      const row = [];
      for (let j = 0; j < nFeatures; j++) {
        row.push(Math.random() * 10 - 5); // Random values between -5 and 5
      }
      X.push(row);
      
      // Generate target value as a linear combination with noise
      let target = 0;
      for (let j = 0; j < Math.min(5, nFeatures); j++) {
        target += row[j] * (Math.random() * 2 - 1);
      }
      target += Math.random() * 0.1; // Add noise
      y.push(target);
    }
    
    return { X, y };
  }
}

// Training and Evaluation Utilities
class ModelTrainer {
  /** Train neural network and evaluate */
  static trainNeuralNetwork(XTrain, yTrain, XTest, yTest, layers, epochs = 1000) {
    // Initialize and train network
    const nn = new NeuralNetwork(layers, 0.01, 'relu');
    const costs = nn.fit(XTrain, yTrain, epochs, false);
    
    // Make predictions
    const trainPred = nn.predict(XTrain);
    const testPred = nn.predict(XTest);
    
    // Calculate accuracies (for classification)
    let trainAcc = 0;
    let testAcc = 0;
    
    if (yTrain[0].length > 1) {
      // Multi-class classification
      const yTrainClasses = yTrain.map(row => {
        let maxIndex = 0;
        for (let i = 1; i < row.length; i++) {
          if (row[i] > row[maxIndex]) {
            maxIndex = i;
          }
        }
        return maxIndex;
      });
      
      const yTestClasses = yTest.map(row => {
        let maxIndex = 0;
        for (let i = 1; i < row.length; i++) {
          if (row[i] > row[maxIndex]) {
            maxIndex = i;
          }
        }
        return maxIndex;
      });
      
      trainAcc = yTrainClasses.filter((val, i) => val === trainPred[i]).length / yTrainClasses.length;
      testAcc = yTestClasses.filter((val, i) => val === testPred[i]).length / yTestClasses.length;
    } else {
      // Binary classification
      const yTrainFlat = yTrain.map(row => row[0]);
      const yTestFlat = yTest.map(row => row[0]);
      
      trainAcc = yTrainFlat.filter((val, i) => val === trainPred[i]).length / yTrainFlat.length;
      testAcc = yTestFlat.filter((val, i) => val === testPred[i]).length / yTestFlat.length;
    }
    
    return { nn, costs, trainAcc, testAcc };
  }
}

// Simple train-test split function
function trainTestSplit(X, y, testSize = 0.2) {
  const nSamples = X.length;
  const nTest = Math.floor(nSamples * testSize);
  const indices = Array.from({ length: nSamples }, (_, i) => i);
  
  // Shuffle indices
  for (let i = indices.length - 1; i > 0; i--) {
    const j = Math.floor(Math.random() * (i + 1));
    [indices[i], indices[j]] = [indices[j], indices[i]];
  }
  
  const testIndices = indices.slice(0, nTest);
  const trainIndices = indices.slice(nTest);
  
  const XTrain = trainIndices.map(i => X[i]);
  const XTest = testIndices.map(i => X[i]);
  const yTrain = trainIndices.map(i => y[i]);
  const yTest = testIndices.map(i => y[i]);
  
  return { XTrain, XTest, yTrain, yTest };
}

function demonstrateDeepLearning() {
  console.log("Deep Learning Project - Capstone Project 3");
  console.log("========================================");
  
  // Part 1: Neural Network from Scratch
  console.log("\nPART 1: Neural Network from Scratch");
  console.log("-".repeat(40));
  
  // Generate sample data
  console.log("Generating sample classification data...");
  const { X, y, yEncoded } = DataGenerator.generateClassificationData(1000, 20, 3);
  
  // Split data
  const { XTrain, XTest, yTrain, yTest } = trainTestSplit(X, yEncoded, 0.2);
  const { XTrain: XTrainOrig, XTest: XTestOrig, yTrain: yTrainOrig, yTest: yTestOrig } = trainTestSplit(X, y, 0.2);
  
  console.log(`Training set size: ${XTrain.length}`);
  console.log(`Test set size: ${XTest.length}`);
  console.log(`Number of features: ${XTrain[0].length}`);
  console.log(`Number of classes: ${yEncoded[0].length}`);
  
  // Train neural network
  console.log("\nTraining neural network...");
  const layers = [20, 16, 8, 3]; // Input -> Hidden -> Hidden -> Output
  const { nn, costs, trainAcc, testAcc } = ModelTrainer.trainNeuralNetwork(
    XTrain, yTrain, XTest, yTest, layers, 1000
  );
  
  console.log(`Training accuracy: ${trainAcc.toFixed(4)}`);
  console.log(`Test accuracy: ${testAcc.toFixed(4)}`);
  
  // Show some costs
  console.log(`Initial cost: ${costs[0].toFixed(4)}`);
  console.log(`Final cost: ${costs[costs.length - 1].toFixed(4)}`);
  
  // Part 2: CNN Concepts
  console.log("\n\nPART 2: Convolutional Neural Network Concepts");
  console.log("-".repeat(45));
  
  // Demonstrate CNN layers with sample data
  // Create a simple 5x5 image for demonstration
  const sampleImage = [
    [1, 2, 3, 4, 5],
    [6, 7, 8, 9, 10],
    [11, 12, 13, 14, 15],
    [16, 17, 18, 19, 20],
    [21, 22, 23, 24, 25]
  ];
  
  console.log("Sample 5x5 image:");
  sampleImage.forEach(row => console.log(row.join(' ')));
  
  // Convolutional layer
  const convLayer = new ConvLayer(2, 3); // 2 filters of size 3x3
  const convOutput = convLayer.forward(sampleImage);
  console.log(`\nConvolutional layer output shape: ${convOutput.length}x${convOutput[0].length}x${convOutput[0][0].length}`);
  console.log("First filter output (3x3):");
  convOutput.forEach((row, i) => {
    const values = row.map(cell => cell[0].toFixed(2));
    console.log(values.join(' '));
  });
  
  // Max pooling layer
  const poolLayer = new MaxPoolLayer(2);
  const poolOutput = poolLayer.forward(convOutput);
  console.log(`\nMax pooling output shape: ${poolOutput.length}x${poolOutput[0].length}x${poolOutput[0][0].length}`);
  console.log("Pooled output:");
  poolOutput.forEach((row, i) => {
    const values = row.map(cell => cell[0].toFixed(2));
    console.log(values.join(' '));
  });
  
  // Part 3: Regression with Neural Networks
  console.log("\n\nPART 3: Regression with Neural Networks");
  console.log("-".repeat(40));
  
  // Generate regression data
  console.log("Generating sample regression data...");
  const { X: XReg, y: yReg } = DataGenerator.generateRegressionData(1000, 10);
  
  // Reshape y for neural network
  const yRegReshaped = yReg.map(val => [val]);
  
  // Split data
  const { XTrain: XTrainReg, XTest: XTestReg, yTrain: yTrainReg, yTest: yTestReg } = 
    trainTestSplit(XReg, yRegReshaped, 0.2);
  
  console.log(`Training set size: ${XTrainReg.length}`);
  console.log(`Test set size: ${XTestReg.length}`);
  console.log(`Number of features: ${XTrainReg[0].length}`);
  
  // Train regression neural network
  console.log("\nTraining regression neural network...");
  const regLayers = [10, 8, 4, 1]; // Input -> Hidden -> Hidden -> Output
  const { nn: regNN, costs: regCosts, trainAcc: trainMSE, testAcc: testMSE } = 
    ModelTrainer.trainNeuralNetwork(XTrainReg, yTrainReg, XTestReg, yTestReg, regLayers, 1000);
  
  console.log(`Training completed. Final cost: ${regCosts[regCosts.length - 1].toFixed(4)}`);
  
  // Summary
  console.log("\n\nSUMMARY");
  console.log("=".repeat(50));
  console.log("The Deep Learning Project demonstrates key concepts in neural networks:");
  console.log("1. Neural network implementation from scratch with backpropagation");
  console.log("2. Different activation functions (ReLU, Sigmoid, Softmax)");
  console.log("3. Forward and backward propagation algorithms");
  console.log("4. Convolutional neural network concepts (convolution, pooling)");
  console.log("5. Application to both classification and regression tasks");
  console.log("6. Training visualization and performance evaluation");
  
  console.log("\nThe implementation shows how deep learning models work under the hood,");
  console.log("providing insights into the mathematics and algorithms that power modern AI systems.");
}

// Run demonstration if this file is executed directly
if (typeof require !== 'undefined' && require.main === module) {
  demonstrateDeepLearning();
}

// Export classes for use in other modules
if (typeof module !== 'undefined' && module.exports) {
  module.exports = { 
    NeuralNetwork, 
    ConvLayer, 
    MaxPoolLayer, 
    DataGenerator, 
    ModelTrainer 
  };
}