// Neural Network Implementation from Scratch
// Week 7: Neural Networks Fundamentals

class NeuralNetwork {
  constructor(layers, learningRate = 0.01) {
    this.layers = layers; // Array of layer sizes [input, hidden1, hidden2, ..., output]
    this.learningRate = learningRate;
    this.weights = [];
    this.biases = [];
    this.activations = [];
    this.initializeNetwork();
  }

  // Initialize network weights and biases
  initializeNetwork() {
    // Initialize weights and biases for each layer
    for (let i = 0; i < this.layers.length - 1; i++) {
      const inputSize = this.layers[i];
      const outputSize = this.layers[i + 1];
      
      // Initialize weights with Xavier/Glorot initialization
      const weights = [];
      for (let j = 0; j < outputSize; j++) {
        const row = [];
        for (let k = 0; k < inputSize; k++) {
          // Xavier initialization: random values scaled by sqrt(1/input_size)
          const weight = (Math.random() - 0.5) * 2 * Math.sqrt(1 / inputSize);
          row.push(weight);
        }
        weights.push(row);
      }
      this.weights.push(weights);
      
      // Initialize biases to zero
      const biases = new Array(outputSize).fill(0);
      this.biases.push(biases);
    }
  }

  // Activation functions
  static sigmoid(x) {
    // Clip x to prevent overflow
    const clippedX = Math.max(Math.min(x, 30), -30);
    return 1 / (1 + Math.exp(-clippedX));
  }

  static sigmoidDerivative(x) {
    const s = NeuralNetwork.sigmoid(x);
    return s * (1 - s);
  }

  static relu(x) {
    return Math.max(0, x);
  }

  static reluDerivative(x) {
    return x > 0 ? 1 : 0;
  }

  static tanh(x) {
    return Math.tanh(x);
  }

  static tanhDerivative(x) {
    const t = Math.tanh(x);
    return 1 - t * t;
  }

  // Mean Squared Error loss function
  static mseLoss(yTrue, yPred) {
    let sum = 0;
    for (let i = 0; i < yTrue.length; i++) {
      sum += Math.pow(yTrue[i] - yPred[i], 2);
    }
    return sum / yTrue.length;
  }

  // Forward propagation
  forwardPropagation(input) {
    this.activations = [input]; // Store activations for each layer
    let current = input;
    
    // Propagate through each layer
    for (let i = 0; i < this.weights.length; i++) {
      const layerWeights = this.weights[i];
      const layerBiases = this.biases[i];
      const next = [];
      
      // Calculate weighted sum for each neuron in this layer
      for (let j = 0; j < layerWeights.length; j++) {
        let sum = layerBiases[j];
        for (let k = 0; k < layerWeights[j].length; k++) {
          sum += layerWeights[j][k] * current[k];
        }
        
        // Apply activation function (sigmoid for output layer, relu for hidden layers)
        const activation = (i === this.weights.length - 1) ? 
                          NeuralNetwork.sigmoid(sum) : 
                          NeuralNetwork.relu(sum);
        next.push(activation);
      }
      
      current = next;
      this.activations.push(current);
    }
    
    return current;
  }

  // Backward propagation
  backwardPropagation(input, target) {
    const nLayers = this.weights.length;
    const deltas = new Array(nLayers);
    
    // Calculate output layer delta
    const output = this.activations[nLayers];
    const outputDelta = [];
    for (let i = 0; i < output.length; i++) {
      const error = target[i] - output[i];
      outputDelta.push(error * NeuralNetwork.sigmoidDerivative(this.activations[nLayers][i]));
    }
    deltas[nLayers - 1] = outputDelta;
    
    // Calculate hidden layer deltas
    for (let i = nLayers - 2; i >= 0; i--) {
      const layerDelta = [];
      const currentActivations = this.activations[i + 1];
      
      for (let j = 0; j < currentActivations.length; j++) {
        let error = 0;
        const nextDeltas = deltas[i + 1];
        const nextWeights = this.weights[i + 1];
        
        for (let k = 0; k < nextDeltas.length; k++) {
          error += nextDeltas[k] * nextWeights[k][j];
        }
        
        layerDelta.push(error * NeuralNetwork.reluDerivative(currentActivations[j]));
      }
      
      deltas[i] = layerDelta;
    }
    
    // Update weights and biases
    for (let i = 0; i < nLayers; i++) {
      const layerActivations = this.activations[i];
      const layerDeltas = deltas[i];
      const layerWeights = this.weights[i];
      const layerBiases = this.biases[i];
      
      for (let j = 0; j < layerWeights.length; j++) {
        for (let k = 0; k < layerWeights[j].length; k++) {
          layerWeights[j][k] += this.learningRate * layerDeltas[j] * layerActivations[k];
        }
        layerBiases[j] += this.learningRate * layerDeltas[j];
      }
    }
  }

  // Train the network
  train(X, y, epochs = 1000) {
    const losses = [];
    
    for (let epoch = 0; epoch < epochs; epoch++) {
      let totalLoss = 0;
      
      // Train on each sample
      for (let i = 0; i < X.length; i++) {
        const input = X[i];
        const target = y[i];
        
        // Forward propagation
        const output = this.forwardPropagation(input);
        
        // Calculate loss
        totalLoss += NeuralNetwork.mseLoss(target, output);
        
        // Backward propagation
        this.backwardPropagation(input, target);
      }
      
      // Average loss for this epoch
      const avgLoss = totalLoss / X.length;
      losses.push(avgLoss);
      
      // Print progress
      if (epoch % 100 === 0) {
        console.log(`Epoch ${epoch}, Loss: ${avgLoss.toFixed(6)}`);
      }
    }
    
    return losses;
  }

  // Predict on new data
  predict(X) {
    return X.map(input => this.forwardPropagation(input));
  }

  // Calculate accuracy for classification tasks
  accuracy(X, y) {
    const predictions = this.predict(X);
    let correct = 0;
    
    for (let i = 0; i < predictions.length; i++) {
      // For binary classification, threshold at 0.5
      const pred = predictions[i].map(p => p > 0.5 ? 1 : 0);
      const actual = y[i];
      
      // Check if prediction matches target
      let match = true;
      for (let j = 0; j < pred.length; j++) {
        if (pred[j] !== actual[j]) {
          match = false;
          break;
        }
      }
      
      if (match) correct++;
    }
    
    return correct / predictions.length;
  }
}

// Generate sample data for XOR problem (non-linearly separable)
function generateXORData(nSamples = 1000) {
  const X = [];
  const y = [];
  
  for (let i = 0; i < nSamples; i++) {
    const a = Math.random() > 0.5 ? 1 : 0;
    const b = Math.random() > 0.5 ? 1 : 0;
    const output = a ^ b; // XOR operation
    
    X.push([a, b]);
    y.push([output]);
  }
  
  return { X, y };
}

// Generate sample data for multi-class classification
function generateMultiClassData(nSamples = 1000) {
  const X = [];
  const y = [];
  
  for (let i = 0; i < nSamples; i++) {
    const x1 = Math.random() * 10;
    const x2 = Math.random() * 10;
    
    // Create 3 classes based on regions
    let classLabel;
    if (x1 < 3 && x2 < 3) {
      classLabel = 0;
    } else if (x1 > 7 && x2 > 7) {
      classLabel = 1;
    } else {
      classLabel = 2;
    }
    
    // One-hot encode the label
    const oneHot = [0, 0, 0];
    oneHot[classLabel] = 1;
    
    X.push([x1, x2]);
    y.push(oneHot);
  }
  
  return { X, y };
}

// Demonstration of neural network
function demonstrateNeuralNetwork() {
  console.log("Neural Network Implementation from Scratch");
  console.log("======================================");

  // XOR Problem (non-linearly separable)
  console.log("\n1. Solving XOR Problem:");
  console.log("----------------------");
  
  // Generate XOR data
  const { X: xorX, y: xorY } = generateXORData(1000);
  
  // Split data into train and test sets
  const splitIndex = Math.floor(xorX.length * 0.8);
  const XTrain = xorX.slice(0, splitIndex);
  const yTrain = xorY.slice(0, splitIndex);
  const XTest = xorX.slice(splitIndex);
  const yTest = xorY.slice(splitIndex);
  
  console.log(`Training set size: ${XTrain.length}`);
  console.log(`Test set size: ${XTest.length}`);

  // Create and train neural network
  // Architecture: 2 input -> 4 hidden -> 1 output
  console.log("\nTraining neural network...");
  const nn = new NeuralNetwork([2, 4, 1], 0.1);
  const losses = nn.train(XTrain, yTrain, 1000);
  
  // Evaluate model
  const trainAccuracy = nn.accuracy(XTrain, yTrain);
  const testAccuracy = nn.accuracy(XTest, yTest);
  
  console.log(`\nXOR Problem Results:`);
  console.log(`  Final training loss: ${losses[losses.length - 1].toFixed(6)}`);
  console.log(`  Training accuracy: ${(trainAccuracy * 100).toFixed(2)}%`);
  console.log(`  Test accuracy: ${(testAccuracy * 100).toFixed(2)}%`);
  
  // Show some predictions
  console.log(`\nSample predictions on test set:`);
  const testPredictions = nn.predict(XTest.slice(0, 5));
  for (let i = 0; i < 5; i++) {
    const input = XTest[i];
    const actual = yTest[i][0];
    const predicted = testPredictions[i][0];
    const predictedClass = predicted > 0.5 ? 1 : 0;
    console.log(`  Input: [${input.join(', ')}] -> Actual: ${actual}, Predicted: ${predicted.toFixed(4)} (${predictedClass})`);
  }

  // Multi-class Classification
  console.log("\n\n2. Multi-class Classification:");
  console.log("-----------------------------");
  
  // Generate multi-class data
  const { X: multiX, y: multiY } = generateMultiClassData(1000);
  
  // Split data
  const splitIndex2 = Math.floor(multiX.length * 0.8);
  const XTrain2 = multiX.slice(0, splitIndex2);
  const yTrain2 = multiY.slice(0, splitIndex2);
  const XTest2 = multiX.slice(splitIndex2);
  const yTest2 = multiY.slice(splitIndex2);
  
  console.log(`Training set size: ${XTrain2.length}`);
  console.log(`Test set size: ${XTest2.length}`);

  // Create and train neural network
  // Architecture: 2 input -> 8 hidden -> 3 output
  console.log("\nTraining neural network...");
  const nn2 = new NeuralNetwork([2, 8, 3], 0.01);
  const losses2 = nn2.train(XTrain2, yTrain2, 1000);
  
  // Evaluate model
  const trainAccuracy2 = nn2.accuracy(XTrain2, yTrain2);
  const testAccuracy2 = nn2.accuracy(XTest2, yTest2);
  
  console.log(`\nMulti-class Classification Results:`);
  console.log(`  Final training loss: ${losses2[losses2.length - 1].toFixed(6)}`);
  console.log(`  Training accuracy: ${(trainAccuracy2 * 100).toFixed(2)}%`);
  console.log(`  Test accuracy: ${(testAccuracy2 * 100).toFixed(2)}%`);
  
  // Show some predictions
  console.log(`\nSample predictions on test set:`);
  const testPredictions2 = nn2.predict(XTest2.slice(0, 5));
  for (let i = 0; i < 5; i++) {
    const input = XTest2[i];
    const actual = yTest2[i];
    const predicted = testPredictions2[i];
    
    // Convert to class labels
    const actualClass = actual.indexOf(Math.max(...actual));
    const predictedClass = predicted.indexOf(Math.max(...predicted));
    
    console.log(`  Input: [${input.join(', ')}] -> Actual: ${actualClass}, Predicted: ${predictedClass}`);
    console.log(`    Predicted probabilities: [${predicted.map(p => p.toFixed(4)).join(', ')}]`);
  }
}

// Run demonstrations if this file is executed directly
if (typeof require !== 'undefined' && require.main === module) {
  demonstrateNeuralNetwork();
}

// Export for use in other modules
if (typeof module !== 'undefined' && module.exports) {
  module.exports = { NeuralNetwork, generateXORData, generateMultiClassData };
}