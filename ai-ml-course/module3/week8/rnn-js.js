// Recurrent Neural Network (RNN) Implementation from Scratch
// Week 8: Advanced Neural Architectures

class RNN {
  constructor(inputSize, hiddenSize, outputSize) {
    this.inputSize = inputSize;
    this.hiddenSize = hiddenSize;
    this.outputSize = outputSize;
    
    // Initialize weights with Xavier initialization
    // Weight matrices: W_xh (input to hidden), W_hh (hidden to hidden), W_hy (hidden to output)
    this.W_xh = this.initializeMatrix(hiddenSize, inputSize);
    this.W_hh = this.initializeMatrix(hiddenSize, hiddenSize);
    this.W_hy = this.initializeMatrix(outputSize, hiddenSize);
    
    // Initialize biases
    this.b_h = new Array(hiddenSize).fill(0);
    this.b_y = new Array(outputSize).fill(0);
    
    // Hidden state
    this.h = new Array(hiddenSize).fill(0);
  }

  // Initialize matrix with Xavier initialization
  initializeMatrix(rows, cols) {
    const matrix = [];
    for (let i = 0; i < rows; i++) {
      const row = [];
      for (let j = 0; j < cols; j++) {
        const weight = (Math.random() - 0.5) * 2 * Math.sqrt(1 / cols);
        row.push(weight);
      }
      matrix.push(row);
    }
    return matrix;
  }

  // Sigmoid activation function
  static sigmoid(x) {
    const clippedX = Math.max(Math.min(x, 30), -30);
    return 1 / (1 + Math.exp(-clippedX));
  }

  // Tanh activation function
  static tanh(x) {
    return Math.tanh(x);
  }

  // Softmax function
  static softmax(x) {
    const maxVal = Math.max(...x);
    const exps = x.map(val => Math.exp(val - maxVal));
    const sumExps = exps.reduce((sum, val) => sum + val, 0);
    return exps.map(val => val / sumExps);
  }

  // Matrix-vector multiplication
  static matVecMul(matrix, vector) {
    const result = [];
    for (let i = 0; i < matrix.length; i++) {
      let sum = 0;
      for (let j = 0; j < matrix[i].length; j++) {
        sum += matrix[i][j] * vector[j];
      }
      result.push(sum);
    }
    return result;
  }

  // Vector addition
  static vecAdd(a, b) {
    return a.map((val, i) => val + b[i]);
  }

  // Element-wise tanh
  static vecTanh(vector) {
    return vector.map(val => RNN.tanh(val));
  }

  // Forward pass for one time step
  forwardStep(x) {
    // h_t = tanh(W_xh * x_t + W_hh * h_{t-1} + b_h)
    const inputContribution = RNN.matVecMul(this.W_xh, x);
    const hiddenContribution = RNN.matVecMul(this.W_hh, this.h);
    const preActivation = RNN.vecAdd(RNN.vecAdd(inputContribution, hiddenContribution), this.b_h);
    this.h = RNN.vecTanh(preActivation);
    
    // y_t = W_hy * h_t + b_y
    const output = RNN.vecAdd(RNN.matVecMul(this.W_hy, this.h), this.b_y);
    
    return output;
  }

  // Forward pass for sequence
  forwardSequence(sequence) {
    const outputs = [];
    this.h = new Array(this.hiddenSize).fill(0); // Reset hidden state
    
    for (const x of sequence) {
      const output = this.forwardStep(x);
      outputs.push(output);
    }
    
    return outputs;
  }

  // Predict class for sequence (for classification tasks)
  predict(sequence) {
    const outputs = this.forwardSequence(sequence);
    const finalOutput = outputs[outputs.length - 1];
    const probabilities = RNN.softmax(finalOutput);
    const predictedClass = probabilities.indexOf(Math.max(...probabilities));
    return { class: predictedClass, probabilities: probabilities };
  }
}

class LSTM {
  constructor(inputSize, hiddenSize) {
    this.inputSize = inputSize;
    this.hiddenSize = hiddenSize;
    
    // Initialize weights for LSTM gates
    this.W_f = this.initializeMatrix(hiddenSize, inputSize + hiddenSize); // Forget gate
    this.W_i = this.initializeMatrix(hiddenSize, inputSize + hiddenSize); // Input gate
    this.W_o = this.initializeMatrix(hiddenSize, inputSize + hiddenSize); // Output gate
    this.W_c = this.initializeMatrix(hiddenSize, inputSize + hiddenSize); // Candidate values
    
    // Initialize biases
    this.b_f = new Array(hiddenSize).fill(0);
    this.b_i = new Array(hiddenSize).fill(0);
    this.b_o = new Array(hiddenSize).fill(0);
    this.b_c = new Array(hiddenSize).fill(0);
    
    // Hidden state and cell state
    this.h = new Array(hiddenSize).fill(0);
    this.c = new Array(hiddenSize).fill(0);
  }

  // Initialize matrix with Xavier initialization
  initializeMatrix(rows, cols) {
    const matrix = [];
    for (let i = 0; i < rows; i++) {
      const row = [];
      for (let j = 0; j < cols; j++) {
        const weight = (Math.random() - 0.5) * 2 * Math.sqrt(1 / cols);
        row.push(weight);
      }
      matrix.push(row);
    }
    return matrix;
  }

  // Sigmoid activation function
  static sigmoid(x) {
    const clippedX = Math.max(Math.min(x, 30), -30);
    return 1 / (1 + Math.exp(-clippedX));
  }

  // Tanh activation function
  static tanh(x) {
    return Math.tanh(x);
  }

  // Element-wise operations
  static elementWiseMul(a, b) {
    return a.map((val, i) => val * b[i]);
  }

  static elementWiseAdd(a, b) {
    return a.map((val, i) => val + b[i]);
  }

  static elementWiseTanh(vector) {
    return vector.map(val => LSTM.tanh(val));
  }

  static elementWiseSigmoid(vector) {
    return vector.map(val => LSTM.sigmoid(val));
  }

  // Concatenate two vectors
  static concatenate(a, b) {
    return [...a, ...b];
  }

  // Matrix-vector multiplication
  static matVecMul(matrix, vector) {
    const result = [];
    for (let i = 0; i < matrix.length; i++) {
      let sum = 0;
      for (let j = 0; j < matrix[i].length; j++) {
        sum += matrix[i][j] * vector[j];
      }
      result.push(sum);
    }
    return result;
  }

  // Forward pass for one time step
  forwardStep(x) {
    // Concatenate input and previous hidden state
    const concat = LSTM.concatenate(x, this.h);
    
    // Forget gate
    const f_t = LSTM.elementWiseSigmoid(
      LSTM.elementWiseAdd(LSTM.matVecMul(this.W_f, concat), this.b_f)
    );
    
    // Input gate
    const i_t = LSTM.elementWiseSigmoid(
      LSTM.elementWiseAdd(LSTM.matVecMul(this.W_i, concat), this.b_i)
    );
    
    // Candidate values
    const c_tilde = LSTM.elementWiseTanh(
      LSTM.elementWiseAdd(LSTM.matVecMul(this.W_c, concat), this.b_c)
    );
    
    // Cell state
    this.c = LSTM.elementWiseAdd(
      LSTM.elementWiseMul(f_t, this.c),
      LSTM.elementWiseMul(i_t, c_tilde)
    );
    
    // Output gate
    const o_t = LSTM.elementWiseSigmoid(
      LSTM.elementWiseAdd(LSTM.matVecMul(this.W_o, concat), this.b_o)
    );
    
    // Hidden state
    this.h = LSTM.elementWiseMul(o_t, LSTM.elementWiseTanh(this.c));
    
    return this.h;
  }

  // Forward pass for sequence
  forwardSequence(sequence) {
    const outputs = [];
    this.h = new Array(this.hiddenSize).fill(0); // Reset hidden state
    this.c = new Array(this.hiddenSize).fill(0); // Reset cell state
    
    for (const x of sequence) {
      const output = this.forwardStep(x);
      outputs.push([...output]); // Copy the output
    }
    
    return outputs;
  }
}

// Generate sample sequence data for time series prediction
function generateTimeSeriesData(nSamples = 1000, sequenceLength = 10) {
  const X = [];
  const y = [];
  
  for (let i = 0; i < nSamples; i++) {
    const sequence = [];
    // Generate a sine wave with some noise
    const phase = Math.random() * 2 * Math.PI;
    const frequency = 0.1 + Math.random() * 0.2;
    
    for (let j = 0; j < sequenceLength; j++) {
      const value = Math.sin(phase + j * frequency) + (Math.random() - 0.5) * 0.1;
      sequence.push([value]); // Each time step has 1 feature
    }
    
    X.push(sequence);
    
    // Target is the next value in the sequence
    const nextValue = Math.sin(phase + sequenceLength * frequency) + (Math.random() - 0.5) * 0.1;
    y.push([nextValue]);
  }
  
  return { X, y };
}

// Generate sample sequence data for classification
function generateSequenceClassificationData(nSamples = 1000, sequenceLength = 20, nClasses = 3) {
  const X = [];
  const y = [];
  
  for (let i = 0; i < nSamples; i++) {
    const classLabel = i % nClasses;
    const sequence = [];
    
    // Generate different patterns for each class
    for (let j = 0; j < sequenceLength; j++) {
      let value;
      switch (classLabel) {
        case 0: // Increasing pattern
          value = j / sequenceLength + (Math.random() - 0.5) * 0.1;
          break;
        case 1: // Decreasing pattern
          value = 1 - j / sequenceLength + (Math.random() - 0.5) * 0.1;
          break;
        case 2: // Sine wave pattern
          value = Math.sin(j * 0.5) + (Math.random() - 0.5) * 0.1;
          break;
        default:
          value = Math.random();
      }
      sequence.push([value]);
    }
    
    X.push(sequence);
    y.push(classLabel);
  }
  
  return { X, y };
}

// Demonstration of RNN
function demonstrateRNN() {
  console.log("Recurrent Neural Network (RNN) Implementation from Scratch");
  console.log("====================================================");

  // Time Series Prediction
  console.log("\n1. Time Series Prediction:");
  console.log("-------------------------");
  
  // Generate time series data
  console.log("Generating time series data...");
  const { X: tsX, y: tsY } = generateTimeSeriesData(1000, 10);
  console.log(`Generated ${tsX.length} sequences of length ${tsX[0].length}`);
  console.log(`Input features per time step: ${tsX[0][0].length}`);
  
  // Show sample sequence
  console.log("\nSample sequence (first 5 time steps):");
  for (let i = 0; i < 5; i++) {
    console.log(`  Time step ${i}: [${tsX[0][i][0].toFixed(4)}]`);
  }
  console.log(`Target: [${tsY[0][0].toFixed(4)}]`);
  
  // Create RNN model
  console.log("\nCreating RNN model...");
  const rnn = new RNN(1, 16, 1); // 1 input, 16 hidden, 1 output
  console.log("RNN architecture: 1 input -> 16 hidden -> 1 output");
  
  // Test forward pass
  console.log("\nTesting forward pass...");
  const sampleOutputs = rnn.forwardSequence(tsX[0]);
  console.log(`Sequence length: ${tsX[0].length}`);
  console.log(`Output length: ${sampleOutputs.length}`);
  console.log(`Last output: [${sampleOutputs[sampleOutputs.length - 1][0].toFixed(4)}]`);
  console.log(`Target: [${tsY[0][0].toFixed(4)}]`);
  
  // Sequence Classification
  console.log("\n\n2. Sequence Classification:");
  console.log("--------------------------");
  
  // Generate classification data
  console.log("Generating sequence classification data...");
  const { X: clsX, y: clsY } = generateSequenceClassificationData(1000, 20, 3);
  console.log(`Generated ${clsX.length} sequences of length ${clsX[0].length}`);
  console.log(`Number of classes: ${new Set(clsY).size}`);
  
  // Create RNN classifier
  console.log("\nCreating RNN classifier...");
  const rnnClassifier = new RNN(1, 32, 3); // 1 input, 32 hidden, 3 output (classes)
  console.log("RNN classifier architecture: 1 input -> 32 hidden -> 3 output");
  
  // Test prediction
  console.log("\nTesting prediction...");
  const prediction = rnnClassifier.predict(clsX[0]);
  console.log(`Actual class: ${clsY[0]}`);
  console.log(`Predicted class: ${prediction.class}`);
  console.log(`Probabilities: [${prediction.probabilities.map(p => p.toFixed(4)).join(', ')}]`);
  
  // Show sample predictions
  console.log("\nSample predictions:");
  for (let i = 0; i < 5; i++) {
    const pred = rnnClassifier.predict(clsX[i]);
    console.log(`  Sample ${i+1}: Actual=${clsY[i]}, Predicted=${pred.class}, Confidence=${Math.max(...pred.probabilities).toFixed(4)}`);
  }
  
  // LSTM Example
  console.log("\n\n3. LSTM Example:");
  console.log("---------------");
  
  // Create LSTM model
  console.log("Creating LSTM model...");
  const lstm = new LSTM(1, 16); // 1 input, 16 hidden
  console.log("LSTM architecture: 1 input -> 16 hidden");
  
  // Test LSTM forward pass
  console.log("\nTesting LSTM forward pass...");
  const lstmOutputs = lstm.forwardSequence(clsX[0]);
  console.log(`Sequence length: ${clsX[0].length}`);
  console.log(`Output length: ${lstmOutputs.length}`);
  console.log(`Hidden state size: ${lstmOutputs[0].length}`);
  console.log(`Last hidden state (first 5 values): [${lstmOutputs[lstmOutputs.length - 1].slice(0, 5).map(v => v.toFixed(4)).join(', ')}]`);
}

// Run demonstrations if this file is executed directly
if (typeof require !== 'undefined' && require.main === module) {
  demonstrateRNN();
}

// Export for use in other modules
if (typeof module !== 'undefined' && module.exports) {
  module.exports = { RNN, LSTM, generateTimeSeriesData, generateSequenceClassificationData };
}