// Convolutional Neural Network (CNN) Implementation from Scratch
// Week 8: Advanced Neural Architectures

class Conv2D {
  constructor(inputChannels, outputChannels, kernelSize, stride = 1, padding = 0) {
    this.inputChannels = inputChannels;
    this.outputChannels = outputChannels;
    this.kernelSize = kernelSize;
    this.stride = stride;
    this.padding = padding;
    
    // Initialize filters (kernels) with Xavier initialization
    this.filters = [];
    for (let i = 0; i < outputChannels; i++) {
      const filter = [];
      for (let j = 0; j < inputChannels; j++) {
        const channel = [];
        for (let k = 0; k < kernelSize; k++) {
          const row = [];
          for (let l = 0; l < kernelSize; l++) {
            // Xavier initialization
            const weight = (Math.random() - 0.5) * 2 * Math.sqrt(1 / (kernelSize * kernelSize));
            row.push(weight);
          }
          channel.push(row);
        }
        filter.push(channel);
      }
      this.filters.push(filter);
    }
    
    // Initialize biases
    this.biases = new Array(outputChannels).fill(0);
  }

  // Add padding to input
  addPadding(input) {
    if (this.padding === 0) return input;
    
    const [channels, height, width] = input.shape || [input.length, input[0].length, input[0][0].length];
    const paddedHeight = height + 2 * this.padding;
    const paddedWidth = width + 2 * this.padding;
    
    const padded = [];
    for (let c = 0; c < channels; c++) {
      const channel = [];
      for (let h = 0; h < paddedHeight; h++) {
        const row = [];
        for (let w = 0; w < paddedWidth; w++) {
          if (h < this.padding || h >= height + this.padding || 
              w < this.padding || w >= width + this.padding) {
            row.push(0);
          } else {
            row.push(input[c][h - this.padding][w - this.padding]);
          }
        }
        channel.push(row);
      }
      padded.push(channel);
    }
    
    return padded;
  }

  // Convolution operation
  convolve(input) {
    const paddedInput = this.addPadding(input);
    const [channels, height, width] = paddedInput.shape || 
                                    [paddedInput.length, paddedInput[0].length, paddedInput[0][0].length];
    
    // Calculate output dimensions
    const outHeight = Math.floor((height - this.kernelSize) / this.stride) + 1;
    const outWidth = Math.floor((width - this.kernelSize) / this.stride) + 1;
    
    // Initialize output
    const output = [];
    for (let i = 0; i < this.outputChannels; i++) {
      const channel = [];
      for (let j = 0; j < outHeight; j++) {
        const row = [];
        for (let k = 0; k < outWidth; k++) {
          row.push(0);
        }
        channel.push(row);
      }
      output.push(channel);
    }
    
    // Perform convolution
    for (let outC = 0; outC < this.outputChannels; outC++) {
      for (let outH = 0; outH < outHeight; outH++) {
        for (let outW = 0; outW < outWidth; outW++) {
          let sum = this.biases[outC];
          
          // Apply filter
          for (let inC = 0; inC < this.inputChannels; inC++) {
            for (let fH = 0; fH < this.kernelSize; fH++) {
              for (let fW = 0; fW < this.kernelSize; fW++) {
                const inH = outH * this.stride + fH;
                const inW = outW * this.stride + fW;
                sum += paddedInput[inC][inH][inW] * this.filters[outC][inC][fH][fW];
              }
            }
          }
          
          output[outC][outH][outW] = sum;
        }
      }
    }
    
    return output;
  }

  // ReLU activation
  static relu(input) {
    return input.map(channel => 
      channel.map(row => 
        row.map(value => Math.max(0, value))
      )
    );
  }

  // Forward pass
  forward(input) {
    const convOutput = this.convolve(input);
    const activatedOutput = Conv2D.relu(convOutput);
    return activatedOutput;
  }
}

class MaxPooling2D {
  constructor(poolSize = 2, stride = 2) {
    this.poolSize = poolSize;
    this.stride = stride;
  }

  // Max pooling operation
  pool(input) {
    const [channels, height, width] = input.shape || [input.length, input[0].length, input[0][0].length];
    
    // Calculate output dimensions
    const outHeight = Math.floor((height - this.poolSize) / this.stride) + 1;
    const outWidth = Math.floor((width - this.poolSize) / this.stride) + 1;
    
    // Initialize output
    const output = [];
    for (let c = 0; c < channels; c++) {
      const channel = [];
      for (let h = 0; h < outHeight; h++) {
        const row = [];
        for (let w = 0; w < outWidth; w++) {
          row.push(0);
        }
        channel.push(row);
      }
      output.push(channel);
    }
    
    // Perform max pooling
    for (let c = 0; c < channels; c++) {
      for (let outH = 0; outH < outHeight; outH++) {
        for (let outW = 0; outW < outWidth; outW++) {
          let maxVal = -Infinity;
          
          for (let pH = 0; pH < this.poolSize; pH++) {
            for (let pW = 0; pW < this.poolSize; pW++) {
              const inH = outH * this.stride + pH;
              const inW = outW * this.stride + pW;
              if (inH < height && inW < width) {
                maxVal = Math.max(maxVal, input[c][inH][inW]);
              }
            }
          }
          
          output[c][outH][outW] = maxVal;
        }
      }
    }
    
    return output;
  }

  // Forward pass
  forward(input) {
    return this.pool(input);
  }
}

class Flatten {
  // Flatten 3D tensor to 1D vector
  static forward(input) {
    const flattened = [];
    for (const channel of input) {
      for (const row of channel) {
        for (const value of row) {
          flattened.push(value);
        }
      }
    }
    return flattened;
  }

  // Reshape 1D vector back to 3D tensor (for backpropagation)
  static backward(input, shape) {
    const [channels, height, width] = shape;
    const reshaped = [];
    let index = 0;
    
    for (let c = 0; c < channels; c++) {
      const channel = [];
      for (let h = 0; h < height; h++) {
        const row = [];
        for (let w = 0; w < width; w++) {
          row.push(input[index++]);
        }
        channel.push(row);
      }
      reshaped.push(channel);
    }
    
    return reshaped;
  }
}

class Dense {
  constructor(inputSize, outputSize) {
    this.inputSize = inputSize;
    this.outputSize = outputSize;
    
    // Initialize weights with Xavier initialization
    this.weights = [];
    for (let i = 0; i < outputSize; i++) {
      const row = [];
      for (let j = 0; j < inputSize; j++) {
        const weight = (Math.random() - 0.5) * 2 * Math.sqrt(1 / inputSize);
        row.push(weight);
      }
      this.weights.push(row);
    }
    
    // Initialize biases
    this.biases = new Array(outputSize).fill(0);
  }

  // Forward pass
  forward(input) {
    const output = [];
    for (let i = 0; i < this.outputSize; i++) {
      let sum = this.biases[i];
      for (let j = 0; j < this.inputSize; j++) {
        sum += this.weights[i][j] * input[j];
      }
      // Apply ReLU activation
      output.push(Math.max(0, sum));
    }
    return output;
  }
}

class SimpleCNN {
  constructor() {
    // Define layers
    this.conv1 = new Conv2D(1, 8, 3, 1, 1);  // 1 input channel, 8 output channels, 3x3 kernel
    this.pool1 = new MaxPooling2D(2, 2);     // 2x2 pooling
    this.conv2 = new Conv2D(8, 16, 3, 1, 1); // 8 input channels, 16 output channels, 3x3 kernel
    this.pool2 = new MaxPooling2D(2, 2);     // 2x2 pooling
    this.flatten = Flatten;
    this.dense1 = new Dense(16 * 7 * 7, 32); // Adjust size based on input dimensions
    this.dense2 = new Dense(32, 10);         // 10 classes for MNIST-like data
  }

  // Forward pass through the entire network
  forward(input) {
    let x = this.conv1.forward(input);
    x = this.pool1.forward(x);
    x = this.conv2.forward(x);
    x = this.pool2.forward(x);
    x = this.flatten.forward(x);
    x = this.dense1.forward(x);
    x = this.dense2.forward(x);
    return x;
  }
}

// Generate sample image data (grayscale images)
function generateImageData(nSamples = 100, height = 28, width = 28) {
  const X = [];
  const y = [];
  
  for (let i = 0; i < nSamples; i++) {
    // Create a simple pattern based on class
    const classLabel = i % 10;
    const image = [];
    
    // Single channel (grayscale)
    const channel = [];
    for (let h = 0; h < height; h++) {
      const row = [];
      for (let w = 0; w < width; w++) {
        // Create a simple pattern: a square in a specific position based on class
        const centerX = (classLabel % 4) * 7 + 3;
        const centerY = Math.floor(classLabel / 4) * 7 + 3;
        const distance = Math.sqrt(Math.pow(h - centerY, 2) + Math.pow(w - centerX, 2));
        const value = distance < 3 ? 1 : 0;
        row.push(value);
      }
      channel.push(row);
    }
    image.push(channel);
    
    X.push(image);
    y.push(classLabel);
  }
  
  return { X, y };
}

// Demonstration of CNN
function demonstrateCNN() {
  console.log("Convolutional Neural Network (CNN) Implementation from Scratch");
  console.log("========================================================");

  // Generate sample data
  console.log("\n1. Generating sample image data...");
  const { X, y } = generateImageData(100, 28, 28);
  console.log(`Generated ${X.length} samples of 28x28 grayscale images`);
  console.log(`Number of classes: ${new Set(y).size}`);
  
  // Show sample image
  console.log("\n2. Sample image data (first channel):");
  const sampleImage = X[0][0]; // First sample, first channel
  console.log("Class:", y[0]);
  for (let i = 0; i < Math.min(5, sampleImage.length); i++) {
    let row = "";
    for (let j = 0; j < Math.min(10, sampleImage[i].length); j++) {
      row += sampleImage[i][j] > 0 ? "██" : "░░";
    }
    console.log(row);
  }
  
  // Create CNN model
  console.log("\n3. Creating CNN model...");
  const cnn = new SimpleCNN();
  console.log("CNN architecture:");
  console.log("  Conv1: 1 -> 8 channels, 3x3 kernel");
  console.log("  Pool1: 2x2 max pooling");
  console.log("  Conv2: 8 -> 16 channels, 3x3 kernel");
  console.log("  Pool2: 2x2 max pooling");
  console.log("  Dense1: 784 -> 32 neurons");
  console.log("  Dense2: 32 -> 10 neurons (classes)");
  
  // Test forward pass
  console.log("\n4. Testing forward pass...");
  const sampleOutput = cnn.forward(X[0]);
  console.log(`Input shape: [1, 28, 28]`);
  console.log(`Output shape: [${sampleOutput.length}]`);
  console.log(`Sample output values: [${sampleOutput.slice(0, 5).map(v => v.toFixed(4)).join(', ')}]`);
  
  // Test with multiple samples
  console.log("\n5. Testing with multiple samples...");
  const predictions = [];
  for (let i = 0; i < Math.min(5, X.length); i++) {
    const output = cnn.forward(X[i]);
    const predictedClass = output.indexOf(Math.max(...output));
    predictions.push({ actual: y[i], predicted: predictedClass, confidence: Math.max(...output) });
  }
  
  console.log("Sample predictions:");
  predictions.forEach((pred, i) => {
    console.log(`  Sample ${i+1}: Actual=${pred.actual}, Predicted=${pred.predicted}, Confidence=${pred.confidence.toFixed(4)}`);
  });
  
  // Show layer output shapes
  console.log("\n6. Layer output shapes:");
  const conv1Out = cnn.conv1.forward(X[0]);
  console.log(`  Conv1 output: [${conv1Out.length}, ${conv1Out[0].length}, ${conv1Out[0][0].length}]`);
  
  const pool1Out = cnn.pool1.forward(conv1Out);
  console.log(`  Pool1 output: [${pool1Out.length}, ${pool1Out[0].length}, ${pool1Out[0][0].length}]`);
  
  const conv2Out = cnn.conv2.forward(pool1Out);
  console.log(`  Conv2 output: [${conv2Out.length}, ${conv2Out[0].length}, ${conv2Out[0][0].length}]`);
  
  const pool2Out = cnn.pool2.forward(conv2Out);
  console.log(`  Pool2 output: [${pool2Out.length}, ${pool2Out[0].length}, ${pool2Out[0][0].length}]`);
  
  const flattened = cnn.flatten.forward(pool2Out);
  console.log(`  Flattened: [${flattened.length}]`);
}

// Run demonstrations if this file is executed directly
if (typeof require !== 'undefined' && require.main === module) {
  demonstrateCNN();
}

// Export for use in other modules
if (typeof module !== 'undefined' && module.exports) {
  module.exports = { Conv2D, MaxPooling2D, Flatten, Dense, SimpleCNN, generateImageData };
}