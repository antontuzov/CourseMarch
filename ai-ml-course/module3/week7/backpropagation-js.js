// Detailed Backpropagation Implementation
// Week 7: Neural Networks Fundamentals

class DetailedNeuralNetwork {
  constructor(layers, learningRate = 0.01, activation = 'sigmoid') {
    this.layers = layers;
    this.learningRate = learningRate;
    this.activation = activation;
    this.weights = [];
    this.biases = [];
    this.initializeNetwork();
  }

  // Initialize network weights and biases
  initializeNetwork() {
    for (let i = 0; i < this.layers.length - 1; i++) {
      const inputSize = this.layers[i];
      const outputSize = this.layers[i + 1];
      
      // Initialize weights with Xavier/Glorot initialization
      const weights = [];
      for (let j = 0; j < outputSize; j++) {
        const row = [];
        for (let k = 0; k < inputSize; k++) {
          const weight = (Math.random() - 0.5) * 2 * Math.sqrt(1 / inputSize);
          row.push(weight);
        }
        weights.push(row);
      }
      this.weights.push(weights);
      
      // Initialize biases to small random values
      const biases = [];
      for (let j = 0; j < outputSize; j++) {
        biases.push((Math.random() - 0.5) * 0.1);
      }
      this.biases.push(biases);
    }
  }

  // Activation functions and their derivatives
  activate(x, func = this.activation) {
    switch (func) {
      case 'sigmoid':
        return 1 / (1 + Math.exp(-Math.max(Math.min(x, 30), -30))); // Clip to prevent overflow
      case 'relu':
        return Math.max(0, x);
      case 'tanh':
        return Math.tanh(x);
      default:
        return x;
    }
  }

  activateDerivative(x, func = this.activation) {
    switch (func) {
      case 'sigmoid':
        const s = this.activate(x, 'sigmoid');
        return s * (1 - s);
      case 'relu':
        return x > 0 ? 1 : 0;
      case 'tanh':
        const t = Math.tanh(x);
        return 1 - t * t;
      default:
        return 1;
    }
  }

  // Forward propagation with detailed steps
  forwardPropagation(input) {
    // Store all values for backpropagation
    const zValues = []; // Weighted inputs before activation
    const activations = [input]; // Activations after applying activation function
    
    let current = input;
    
    for (let i = 0; i < this.weights.length; i++) {
      const layerWeights = this.weights[i];
      const layerBiases = this.biases[i];
      const zLayer = []; // Weighted inputs for this layer
      const aLayer = []; // Activations for this layer
      
      // Calculate weighted sum for each neuron
      for (let j = 0; j < layerWeights.length; j++) {
        let z = layerBiases[j];
        for (let k = 0; k < layerWeights[j].length; k++) {
          z += layerWeights[j][k] * current[k];
        }
        zLayer.push(z);
        
        // Apply activation function
        const activationFunc = (i === this.weights.length - 1) ? this.activation : 'relu';
        const a = this.activate(z, activationFunc);
        aLayer.push(a);
      }
      
      zValues.push(zLayer);
      activations.push(aLayer);
      current = aLayer;
    }
    
    return {
      output: current,
      zValues: zValues,
      activations: activations
    };
  }

  // Backward propagation with detailed steps
  backwardPropagation(input, target, forwardResult) {
    const { zValues, activations } = forwardResult;
    const nLayers = this.weights.length;
    
    // Initialize gradients
    const weightGradients = [];
    const biasGradients = [];
    
    // Calculate output layer error
    const outputLayerIndex = nLayers - 1;
    const outputActivations = activations[activations.length - 1];
    const outputZs = zValues[outputLayerIndex];
    
    // Output layer deltas (error terms)
    const outputDeltas = [];
    for (let i = 0; i < outputActivations.length; i++) {
      // For regression: delta = (output - target) * activation_derivative
      // For binary classification with sigmoid: delta = (output - target)
      const error = outputActivations[i] - target[i];
      const derivative = this.activateDerivative(outputZs[i], this.activation);
      outputDeltas.push(error * derivative);
    }
    
    // Store deltas for each layer
    const deltas = [outputDeltas];
    
    // Calculate hidden layer deltas (backpropagate error)
    for (let i = nLayers - 2; i >= 0; i--) {
      const currentDeltas = [];
      const currentZs = zValues[i];
      const nextWeights = this.weights[i + 1];
      const nextDeltas = deltas[deltas.length - 1];
      
      for (let j = 0; j < currentZs.length; j++) {
        let error = 0;
        // Sum up contributions from next layer
        for (let k = 0; k < nextDeltas.length; k++) {
          error += nextDeltas[k] * nextWeights[k][j];
        }
        
        // Multiply by activation derivative
        const derivative = this.activateDerivative(currentZs[j], 'relu');
        currentDeltas.push(error * derivative);
      }
      
      deltas.unshift(currentDeltas); // Add to beginning since we're going backwards
    }
    
    // Calculate gradients for weights and biases
    for (let i = 0; i < nLayers; i++) {
      const layerWeights = this.weights[i];
      const layerDeltas = deltas[i];
      const layerActivations = activations[i];
      
      // Weight gradients: ∂L/∂w = δ * a_prev
      const layerWeightGradients = [];
      for (let j = 0; j < layerWeights.length; j++) {
        const neuronGradients = [];
        for (let k = 0; k < layerWeights[j].length; k++) {
          const gradient = layerDeltas[j] * layerActivations[k];
          neuronGradients.push(gradient);
        }
        layerWeightGradients.push(neuronGradients);
      }
      weightGradients.push(layerWeightGradients);
      
      // Bias gradients: ∂L/∂b = δ
      biasGradients.push([...layerDeltas]);
    }
    
    return {
      weightGradients: weightGradients,
      biasGradients: biasGradients
    };
  }

  // Update weights and biases using gradients
  updateParameters(gradients) {
    const { weightGradients, biasGradients } = gradients;
    
    for (let i = 0; i < this.weights.length; i++) {
      const layerWeights = this.weights[i];
      const layerBiases = this.biases[i];
      const layerWeightGrads = weightGradients[i];
      const layerBiasGrads = biasGradients[i];
      
      // Update weights: w = w - learning_rate * ∂L/∂w
      for (let j = 0; j < layerWeights.length; j++) {
        for (let k = 0; k < layerWeights[j].length; k++) {
          layerWeights[j][k] -= this.learningRate * layerWeightGrads[j][k];
        }
      }
      
      // Update biases: b = b - learning_rate * ∂L/∂b
      for (let j = 0; j < layerBiases.length; j++) {
        layerBiases[j] -= this.learningRate * layerBiasGrads[j];
      }
    }
  }

  // Train the network
  train(X, y, epochs = 1000, verbose = true) {
    const losses = [];
    
    for (let epoch = 0; epoch < epochs; epoch++) {
      let totalLoss = 0;
      
      // Train on each sample (stochastic gradient descent)
      for (let i = 0; i < X.length; i++) {
        const input = X[i];
        const target = y[i];
        
        // Forward propagation
        const forwardResult = this.forwardPropagation(input);
        const output = forwardResult.output;
        
        // Calculate loss (Mean Squared Error)
        let sampleLoss = 0;
        for (let j = 0; j < output.length; j++) {
          sampleLoss += Math.pow(target[j] - output[j], 2);
        }
        sampleLoss /= output.length;
        totalLoss += sampleLoss;
        
        // Backward propagation
        const gradients = this.backwardPropagation(input, target, forwardResult);
        
        // Update parameters
        this.updateParameters(gradients);
      }
      
      // Average loss for this epoch
      const avgLoss = totalLoss / X.length;
      losses.push(avgLoss);
      
      // Print progress
      if (verbose && epoch % 100 === 0) {
        console.log(`Epoch ${epoch}, Loss: ${avgLoss.toFixed(6)}`);
      }
    }
    
    return losses;
  }

  // Predict on new data
  predict(X) {
    return X.map(input => this.forwardPropagation(input).output);
  }

  // Calculate accuracy for classification tasks
  accuracy(X, y) {
    const predictions = this.predict(X);
    let correct = 0;
    
    for (let i = 0; i < predictions.length; i++) {
      const pred = predictions[i];
      const actual = y[i];
      
      // For binary classification
      if (pred.length === 1) {
        const predClass = pred[0] > 0.5 ? 1 : 0;
        if (predClass === actual[0]) correct++;
      } 
      // For multi-class classification
      else {
        const predClass = pred.indexOf(Math.max(...pred));
        const actualClass = actual.indexOf(Math.max(...actual));
        if (predClass === actualClass) correct++;
      }
    }
    
    return correct / predictions.length;
  }

  // Get network parameters
  getParameters() {
    return {
      weights: this.weights.map(layer => layer.map(neuron => [...neuron])),
      biases: this.biases.map(layer => [...layer])
    };
  }
}

// Generate sample data for regression
function generateRegressionData(nSamples = 1000) {
  const X = [];
  const y = [];
  
  for (let i = 0; i < nSamples; i++) {
    const x1 = Math.random() * 10;
    const x2 = Math.random() * 10;
    // Target function: y = 2*x1 + 3*x2 + 1 + noise
    const target = 2 * x1 + 3 * x2 + 1 + (Math.random() - 0.5) * 2;
    
    X.push([x1, x2]);
    y.push([target]);
  }
  
  return { X, y };
}

// Demonstration of detailed backpropagation
function demonstrateBackpropagation() {
  console.log("Detailed Backpropagation Implementation");
  console.log("===================================");

  // Regression Problem
  console.log("\n1. Regression Problem:");
  console.log("--------------------");
  
  // Generate regression data
  const { X: regX, y: regY } = generateRegressionData(1000);
  
  // Split data
  const splitIndex = Math.floor(regX.length * 0.8);
  const XTrain = regX.slice(0, splitIndex);
  const yTrain = regY.slice(0, splitIndex);
  const XTest = regX.slice(splitIndex);
  const yTest = regY.slice(splitIndex);
  
  console.log(`Training set size: ${XTrain.length}`);
  console.log(`Test set size: ${XTest.length}`);

  // Create and train neural network
  // Architecture: 2 input -> 5 hidden -> 1 output
  console.log("\nTraining neural network...");
  const nn = new DetailedNeuralNetwork([2, 5, 1], 0.01, 'sigmoid');
  
  // Show initial parameters
  console.log("\nInitial network parameters:");
  const initialParams = nn.getParameters();
  console.log(`  Weight matrix shapes: [${initialParams.weights.map(w => `[${w.length}x${w[0].length}]`)}]`);
  console.log(`  Bias vector shapes: [${initialParams.biases.map(b => `[${b.length}]`)}]`);
  
  // Train network
  const losses = nn.train(XTrain, yTrain, 1000, false);
  
  // Show final parameters
  console.log("\nFinal network parameters:");
  const finalParams = nn.getParameters();
  console.log(`  Weight matrix shapes: [${finalParams.weights.map(w => `[${w.length}x${w[0].length}]`)}]`);
  console.log(`  Bias vector shapes: [${finalParams.biases.map(b => `[${b.length}]`)}]`);
  
  // Evaluate model
  const trainPredictions = nn.predict(XTrain);
  const testPredictions = nn.predict(XTest);
  
  // Calculate MSE
  let trainMSE = 0;
  for (let i = 0; i < trainPredictions.length; i++) {
    trainMSE += Math.pow(trainPredictions[i][0] - yTrain[i][0], 2);
  }
  trainMSE /= trainPredictions.length;
  
  let testMSE = 0;
  for (let i = 0; i < testPredictions.length; i++) {
    testMSE += Math.pow(testPredictions[i][0] - yTest[i][0], 2);
  }
  testMSE /= testPredictions.length;
  
  console.log(`\nRegression Results:`);
  console.log(`  Final training loss: ${losses[losses.length - 1].toFixed(6)}`);
  console.log(`  Training MSE: ${trainMSE.toFixed(6)}`);
  console.log(`  Test MSE: ${testMSE.toFixed(6)}`);
  
  // Show some predictions
  console.log(`\nSample predictions on test set:`);
  for (let i = 0; i < 5; i++) {
    const input = XTest[i];
    const actual = yTest[i][0];
    const predicted = testPredictions[i][0];
    console.log(`  Input: [${input.join(', ')}] -> Actual: ${actual.toFixed(4)}, Predicted: ${predicted.toFixed(4)}`);
  }

  // Compare different activation functions
  console.log("\n\n2. Comparing Activation Functions:");
  console.log("--------------------------------");
  
  const activations = ['sigmoid', 'relu', 'tanh'];
  const results = [];
  
  for (const activation of activations) {
    console.log(`\nTraining with ${activation} activation...`);
    const nnAct = new DetailedNeuralNetwork([2, 5, 1], 0.01, activation);
    const actLosses = nnAct.train(XTrain.slice(0, 100), yTrain.slice(0, 100), 500, false);
    
    const finalLoss = actLosses[actLosses.length - 1];
    console.log(`  ${activation}: Final loss = ${finalLoss.toFixed(6)}`);
    results.push({ activation, loss: finalLoss });
  }
  
  console.log(`\nActivation Function Comparison:`);
  results.sort((a, b) => a.loss - b.loss);
  for (const result of results) {
    console.log(`  ${result.activation}: ${result.loss.toFixed(6)}`);
  }
}

// Run demonstrations if this file is executed directly
if (typeof require !== 'undefined' && require.main === module) {
  demonstrateBackpropagation();
}

// Export for use in other modules
if (typeof module !== 'undefined' && module.exports) {
  module.exports = { DetailedNeuralNetwork, generateRegressionData };
}