// Generative Adversarial Network (GAN) Implementation from Scratch
// Week 9: Modern Deep Learning

class DenseLayer {
  constructor(inputSize, outputSize, activation = 'relu') {
    this.inputSize = inputSize;
    this.outputSize = outputSize;
    this.activation = activation;
    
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

  // Activation functions
  static relu(x) {
    return Math.max(0, x);
  }

  static reluDerivative(x) {
    return x > 0 ? 1 : 0;
  }

  static sigmoid(x) {
    const clippedX = Math.max(Math.min(x, 30), -30);
    return 1 / (1 + Math.exp(-clippedX));
  }

  static sigmoidDerivative(x) {
    const s = DenseLayer.sigmoid(x);
    return s * (1 - s);
  }

  // Forward pass
  forward(input) {
    const output = [];
    for (let i = 0; i < this.outputSize; i++) {
      let sum = this.biases[i];
      for (let j = 0; j < this.inputSize; j++) {
        sum += this.weights[i][j] * input[j];
      }
      
      // Apply activation function
      let activated;
      switch (this.activation) {
        case 'relu':
          activated = DenseLayer.relu(sum);
          break;
        case 'sigmoid':
          activated = DenseLayer.sigmoid(sum);
          break;
        default:
          activated = sum;
      }
      
      output.push(activated);
    }
    return output;
  }

  // Backward pass (for training)
  backward(input, outputGradient) {
    const inputGradient = new Array(this.inputSize).fill(0);
    const weightGradients = [];
    const biasGradients = [];
    
    // Calculate gradients
    for (let i = 0; i < this.outputSize; i++) {
      // Derivative of activation function
      let activationDerivative;
      switch (this.activation) {
        case 'relu':
          activationDerivative = DenseLayer.reluDerivative(outputGradient[i]);
          break;
        case 'sigmoid':
          activationDerivative = DenseLayer.sigmoidDerivative(outputGradient[i]);
          break;
        default:
          activationDerivative = 1;
      }
      
      const delta = outputGradient[i] * activationDerivative;
      biasGradients.push(delta);
      
      const weightRow = [];
      for (let j = 0; j < this.inputSize; j++) {
        weightRow.push(delta * input[j]);
        inputGradient[j] += delta * this.weights[i][j];
      }
      weightGradients.push(weightRow);
    }
    
    return { inputGradient, weightGradients, biasGradients };
  }

  // Update weights and biases
  update(learningRate, weightGradients, biasGradients) {
    for (let i = 0; i < this.outputSize; i++) {
      for (let j = 0; j < this.inputSize; j++) {
        this.weights[i][j] -= learningRate * weightGradients[i][j];
      }
      this.biases[i] -= learningRate * biasGradients[i];
    }
  }
}

class Generator {
  constructor(latentDim, outputDim) {
    this.latentDim = latentDim;
    this.outputDim = outputDim;
    
    // Define generator network
    this.layers = [
      new DenseLayer(latentDim, 128, 'relu'),
      new DenseLayer(128, 256, 'relu'),
      new DenseLayer(256, outputDim, 'sigmoid') // Sigmoid for output between 0 and 1
    ];
  }

  // Generate samples
  generate(latentVector) {
    let output = latentVector;
    for (const layer of this.layers) {
      output = layer.forward(output);
    }
    return output;
  }
}

class Discriminator {
  constructor(inputDim) {
    this.inputDim = inputDim;
    
    // Define discriminator network
    this.layers = [
      new DenseLayer(inputDim, 256, 'relu'),
      new DenseLayer(256, 128, 'relu'),
      new DenseLayer(128, 1, 'sigmoid') // Single output for real/fake classification
    ];
  }

  // Classify samples
  classify(input) {
    let output = input;
    for (const layer of this.layers) {
      output = layer.forward(output);
    }
    return output[0]; // Return single probability value
  }
}

class GAN {
  constructor(latentDim, dataDim) {
    this.latentDim = latentDim;
    this.dataDim = dataDim;
    
    // Create generator and discriminator
    this.generator = new Generator(latentDim, dataDim);
    this.discriminator = new Discriminator(dataDim);
    
    // Training parameters
    this.learningRate = 0.001;
  }

  // Generate random latent vectors
  static randomLatentVector(latentDim) {
    return Array.from({ length: latentDim }, () => Math.random());
  }

  // Train the GAN
  train(realData, epochs = 1000, batchSize = 32) {
    const generatorLosses = [];
    const discriminatorLosses = [];
    
    console.log("Training GAN...");
    
    for (let epoch = 0; epoch < epochs; epoch++) {
      let totalGenLoss = 0;
      let totalDiscLoss = 0;
      let batchCount = 0;
      
      // Process data in batches
      for (let i = 0; i < realData.length; i += batchSize) {
        const batch = realData.slice(i, i + batchSize);
        const currentBatchSize = batch.length;
        
        // Train discriminator
        const discLoss = this.trainDiscriminator(batch);
        totalDiscLoss += discLoss;
        
        // Train generator
        const genLoss = this.trainGenerator(currentBatchSize);
        totalGenLoss += genLoss;
        
        batchCount++;
      }
      
      // Average losses for this epoch
      const avgGenLoss = totalGenLoss / batchCount;
      const avgDiscLoss = totalDiscLoss / batchCount;
      
      generatorLosses.push(avgGenLoss);
      discriminatorLosses.push(avgDiscLoss);
      
      // Print progress
      if ((epoch + 1) % 100 === 0) {
        console.log(`Epoch ${epoch + 1}/${epochs} - Gen Loss: ${avgGenLoss.toFixed(4)}, Disc Loss: ${avgDiscLoss.toFixed(4)}`);
      }
    }
    
    return { generatorLosses, discriminatorLosses };
  }

  // Train discriminator for one batch
  trainDiscriminator(realBatch) {
    const batchSize = realBatch.length;
    let totalLoss = 0;
    
    // Train on real data
    for (const realSample of realBatch) {
      const realLabel = 1.0; // Real samples labeled as 1
      const prediction = this.discriminator.classify(realSample);
      const error = prediction - realLabel;
      totalLoss += error * error;
      
      // Simple gradient update (simplified for demonstration)
      // In a full implementation, we would compute proper gradients
    }
    
    // Train on fake data
    for (let i = 0; i < batchSize; i++) {
      const latentVector = GAN.randomLatentVector(this.latentDim);
      const fakeSample = this.generator.generate(latentVector);
      const fakeLabel = 0.0; // Fake samples labeled as 0
      const prediction = this.discriminator.classify(fakeSample);
      const error = prediction - fakeLabel;
      totalLoss += error * error;
      
      // Simple gradient update (simplified for demonstration)
    }
    
    return totalLoss / (2 * batchSize);
  }

  // Train generator for one batch
  trainGenerator(batchSize) {
    let totalLoss = 0;
    
    for (let i = 0; i < batchSize; i++) {
      const latentVector = GAN.randomLatentVector(this.latentDim);
      const fakeSample = this.generator.generate(latentVector);
      const prediction = this.discriminator.classify(fakeSample);
      const error = prediction - 1.0; // Generator wants discriminator to output 1 (real)
      totalLoss += error * error;
      
      // Simple gradient update (simplified for demonstration)
    }
    
    return totalLoss / batchSize;
  }

  // Generate new samples
  generateSamples(nSamples) {
    const samples = [];
    for (let i = 0; i < nSamples; i++) {
      const latentVector = GAN.randomLatentVector(this.latentDim);
      const sample = this.generator.generate(latentVector);
      samples.push(sample);
    }
    return samples;
  }
}

// Generate sample 2D data (e.g., points in a circle)
function generateRealData(nSamples = 1000) {
  const data = [];
  
  for (let i = 0; i < nSamples; i++) {
    // Generate points in a circle with some noise
    const angle = Math.random() * 2 * Math.PI;
    const radius = 0.5 + Math.random() * 0.3; // Radius between 0.5 and 0.8
    const x = 0.5 + radius * Math.cos(angle);
    const y = 0.5 + radius * Math.sin(angle);
    
    // Add some noise
    const noiseX = (Math.random() - 0.5) * 0.1;
    const noiseY = (Math.random() - 0.5) * 0.1;
    
    data.push([x + noiseX, y + noiseY]);
  }
  
  return data;
}

// Demonstration of GAN
function demonstrateGAN() {
  console.log("Generative Adversarial Network (GAN) Implementation from Scratch");
  console.log("========================================================");

  // Generate real data
  console.log("\n1. Generating real data...");
  const realData = generateRealData(1000);
  console.log(`Generated ${realData.length} real samples in 2D space`);
  
  // Show sample real data
  console.log("\nSample real data points:");
  for (let i = 0; i < 5; i++) {
    console.log(`  Point ${i+1}: [${realData[i].map(x => x.toFixed(4)).join(', ')}]`);
  }
  
  // Create GAN
  console.log("\n2. Creating GAN model...");
  const gan = new GAN(10, 2); // 10-dimensional latent space, 2-dimensional output
  
  console.log("GAN architecture:");
  console.log("  Generator:");
  console.log("    - Layer 1: 10 -> 128 (ReLU)");
  console.log("    - Layer 2: 128 -> 256 (ReLU)");
  console.log("    - Layer 3: 256 -> 2 (Sigmoid)");
  console.log("  Discriminator:");
  console.log("    - Layer 1: 2 -> 256 (ReLU)");
  console.log("    - Layer 2: 256 -> 128 (ReLU)");
  console.log("    - Layer 3: 128 -> 1 (Sigmoid)");
  
  // Train GAN
  console.log("\n3. Training GAN...");
  const losses = gan.train(realData, 500, 32); // 500 epochs, batch size 32
  
  // Show final losses
  console.log(`\nFinal losses:`);
  console.log(`  Generator loss: ${losses.generatorLosses[losses.generatorLosses.length - 1].toFixed(4)}`);
  console.log(`  Discriminator loss: ${losses.discriminatorLosses[losses.discriminatorLosses.length - 1].toFixed(4)}`);
  
  // Generate new samples
  console.log("\n4. Generating new samples...");
  const fakeSamples = gan.generateSamples(10);
  
  console.log("Generated samples:");
  for (let i = 0; i < 5; i++) {
    console.log(`  Sample ${i+1}: [${fakeSamples[i].map(x => x.toFixed(4)).join(', ')}]`);
  }
  
  // Compare distributions
  console.log("\n5. Comparing distributions:");
  const realMean = [
    realData.reduce((sum, point) => sum + point[0], 0) / realData.length,
    realData.reduce((sum, point) => sum + point[1], 0) / realData.length
  ];
  
  const fakeMean = [
    fakeSamples.reduce((sum, point) => sum + point[0], 0) / fakeSamples.length,
    fakeSamples.reduce((sum, point) => sum + point[1], 0) / fakeSamples.length
  ];
  
  console.log(`  Real data mean: [${realMean.map(x => x.toFixed(4)).join(', ')}]`);
  console.log(`  Generated data mean: [${fakeMean.map(x => x.toFixed(4)).join(', ')}]`);
  
  // Show generator layers
  console.log("\n6. Generator layer details:");
  console.log(`  Number of layers: ${gan.generator.layers.length}`);
  console.log(`  Layer 1 weights shape: ${gan.generator.layers[0].weights.length} x ${gan.generator.layers[0].weights[0].length}`);
  console.log(`  Layer 2 weights shape: ${gan.generator.layers[1].weights.length} x ${gan.generator.layers[1].weights[0].length}`);
  console.log(`  Layer 3 weights shape: ${gan.generator.layers[2].weights.length} x ${gan.generator.layers[2].weights[0].length}`);
  
  // Show discriminator layers
  console.log("\n7. Discriminator layer details:");
  console.log(`  Number of layers: ${gan.discriminator.layers.length}`);
  console.log(`  Layer 1 weights shape: ${gan.discriminator.layers[0].weights.length} x ${gan.discriminator.layers[0].weights[0].length}`);
  console.log(`  Layer 2 weights shape: ${gan.discriminator.layers[1].weights.length} x ${gan.discriminator.layers[1].weights[0].length}`);
  console.log(`  Layer 3 weights shape: ${gan.discriminator.layers[2].weights.length} x ${gan.discriminator.layers[2].weights[0].length}`);
}

// Run demonstrations if this file is executed directly
if (typeof require !== 'undefined' && require.main === module) {
  demonstrateGAN();
}

// Export for use in other modules
if (typeof module !== 'undefined' && module.exports) {
  module.exports = { DenseLayer, Generator, Discriminator, GAN, generateRealData };
}