// Transformer Implementation from Scratch
// Week 9: Modern Deep Learning

class Transformer {
  constructor(vocabSize, embeddingDim, numHeads, numLayers, maxLength = 512) {
    this.vocabSize = vocabSize;
    this.embeddingDim = embeddingDim;
    this.numHeads = numHeads;
    this.numLayers = numLayers;
    this.maxLength = maxLength;
    
    // Embedding layers
    this.tokenEmbedding = this.initializeMatrix(embeddingDim, vocabSize);
    this.positionEmbedding = this.initializeMatrix(embeddingDim, maxLength);
    
    // Transformer layers
    this.layers = [];
    for (let i = 0; i < numLayers; i++) {
      this.layers.push(new TransformerLayer(embeddingDim, numHeads));
    }
    
    // Output layer
    this.outputLayer = this.initializeMatrix(vocabSize, embeddingDim);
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

  // Softmax function
  static softmax(x) {
    const maxVal = Math.max(...x);
    const exps = x.map(val => Math.exp(val - maxVal));
    const sumExps = exps.reduce((sum, val) => sum + val, 0);
    return exps.map(val => val / sumExps);
  }

  // Create one-hot encoding for a token
  static oneHot(token, vocabSize) {
    const vector = new Array(vocabSize).fill(0);
    vector[token] = 1;
    return vector;
  }

  // Embed tokens with positional encoding
  embed(tokens) {
    const embeddings = [];
    
    for (let i = 0; i < tokens.length; i++) {
      const token = tokens[i];
      const position = i;
      
      // Token embedding
      const tokenVec = Transformer.oneHot(token, this.vocabSize);
      const tokenEmbed = Transformer.matVecMul(this.tokenEmbedding, tokenVec);
      
      // Position embedding
      const posEmbed = this.positionEmbedding.map(row => row[position]);
      
      // Combine embeddings
      const embed = Transformer.vecAdd(tokenEmbed, posEmbed);
      embeddings.push(embed);
    }
    
    return embeddings;
  }

  // Forward pass through the transformer
  forward(tokens) {
    // Embed tokens
    let x = this.embed(tokens);
    
    // Pass through transformer layers
    for (const layer of this.layers) {
      x = layer.forward(x);
    }
    
    // Output projection
    const logits = x.map(embed => Transformer.matVecMul(this.outputLayer, embed));
    
    // Apply softmax to get probabilities
    const probabilities = logits.map(logit => Transformer.softmax(logit));
    
    return probabilities;
  }

  // Generate text
  generate(startTokens, maxLength = 50, temperature = 1.0) {
    let tokens = [...startTokens];
    
    for (let i = 0; i < maxLength; i++) {
      // Get probabilities for next token
      const probs = this.forward(tokens);
      const nextTokenProbs = probs[probs.length - 1]; // Last token's probabilities
      
      // Apply temperature
      const temperedProbs = nextTokenProbs.map(p => Math.log(p) / temperature);
      const normalizedProbs = Transformer.softmax(temperedProbs);
      
      // Sample next token
      const nextToken = this.sampleFromDistribution(normalizedProbs);
      tokens.push(nextToken);
      
      // Stop if we generate an end token (assuming 0 is end token)
      if (nextToken === 0) break;
    }
    
    return tokens;
  }

  // Sample from probability distribution
  sampleFromDistribution(probs) {
    const rand = Math.random();
    let cumulative = 0;
    
    for (let i = 0; i < probs.length; i++) {
      cumulative += probs[i];
      if (rand < cumulative) {
        return i;
      }
    }
    
    return probs.length - 1; // Fallback
  }
}

class TransformerLayer {
  constructor(embeddingDim, numHeads) {
    this.embeddingDim = embeddingDim;
    this.numHeads = numHeads;
    this.headDim = Math.floor(embeddingDim / numHeads);
    
    // Multi-head attention
    this.attention = new MultiHeadAttention(embeddingDim, numHeads);
    
    // Feed-forward network
    this.feedForward = new FeedForward(embeddingDim);
    
    // Layer normalization
    this.norm1 = new LayerNorm(embeddingDim);
    this.norm2 = new LayerNorm(embeddingDim);
  }

  forward(x) {
    // Multi-head attention with residual connection
    let attnOut = this.attention.forward(x);
    let residual1 = x.map((xi, i) => Transformer.vecAdd(xi, attnOut[i]));
    let norm1Out = this.norm1.forward(residual1);
    
    // Feed-forward with residual connection
    let ffOut = this.feedForward.forward(norm1Out);
    let residual2 = norm1Out.map((xi, i) => Transformer.vecAdd(xi, ffOut[i]));
    let norm2Out = this.norm2.forward(residual2);
    
    return norm2Out;
  }
}

class MultiHeadAttention {
  constructor(embeddingDim, numHeads) {
    this.embeddingDim = embeddingDim;
    this.numHeads = numHeads;
    this.headDim = Math.floor(embeddingDim / numHeads);
    
    // Initialize projection matrices for Q, K, V
    this.Wq = this.initializeMatrix(embeddingDim, embeddingDim);
    this.Wk = this.initializeMatrix(embeddingDim, embeddingDim);
    this.Wv = this.initializeMatrix(embeddingDim, embeddingDim);
    this.Wo = this.initializeMatrix(embeddingDim, embeddingDim);
  }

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

  forward(x) {
    const seqLength = x.length;
    
    // Project to Q, K, V
    const Q = x.map(xi => Transformer.matVecMul(this.Wq, xi));
    const K = x.map(xi => Transformer.matVecMul(this.Wk, xi));
    const V = x.map(xi => Transformer.matVecMul(this.Wv, xi));
    
    // Split into heads and compute attention
    const headOutputs = [];
    for (let h = 0; h < this.numHeads; h++) {
      const start = h * this.headDim;
      const end = start + this.headDim;
      
      // Split Q, K, V for this head
      const Qh = Q.map(qi => qi.slice(start, end));
      const Kh = K.map(ki => ki.slice(start, end));
      const Vh = V.map(vi => vi.slice(start, end));
      
      // Compute attention scores
      const scores = [];
      for (let i = 0; i < seqLength; i++) {
        const scoreRow = [];
        for (let j = 0; j < seqLength; j++) {
          // Dot product of Q[i] and K[j]
          let score = 0;
          for (let k = 0; k < this.headDim; k++) {
            score += Qh[i][k] * Kh[j][k];
          }
          // Scale by square root of head dimension
          score /= Math.sqrt(this.headDim);
          scoreRow.push(score);
        }
        scores.push(scoreRow);
      }
      
      // Apply softmax to get attention weights
      const attnWeights = scores.map(row => Transformer.softmax(row));
      
      // Apply attention weights to V
      const headOutput = [];
      for (let i = 0; i < seqLength; i++) {
        const output = new Array(this.headDim).fill(0);
        for (let j = 0; j < seqLength; j++) {
          for (let k = 0; k < this.headDim; k++) {
            output[k] += attnWeights[i][j] * Vh[j][k];
          }
        }
        headOutput.push(output);
      }
      
      headOutputs.push(headOutput);
    }
    
    // Concatenate head outputs
    const concatenated = [];
    for (let i = 0; i < seqLength; i++) {
      const concat = [];
      for (let h = 0; h < this.numHeads; h++) {
        concat.push(...headOutputs[h][i]);
      }
      concatenated.push(concat);
    }
    
    // Final linear projection
    const output = concatenated.map(xi => Transformer.matVecMul(this.Wo, xi));
    
    return output;
  }
}

class FeedForward {
  constructor(embeddingDim, hiddenDim = null) {
    this.embeddingDim = embeddingDim;
    this.hiddenDim = hiddenDim || embeddingDim * 4; // Default to 4x embedding dim
    
    // Initialize weights
    this.W1 = this.initializeMatrix(this.hiddenDim, this.embeddingDim);
    this.W2 = this.initializeMatrix(this.embeddingDim, this.hiddenDim);
  }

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

  // ReLU activation
  static relu(x) {
    return x.map(val => Math.max(0, val));
  }

  forward(x) {
    return x.map(xi => {
      // First linear transformation
      let hidden = Transformer.matVecMul(this.W1, xi);
      // ReLU activation
      hidden = FeedForward.relu(hidden);
      // Second linear transformation
      const output = Transformer.matVecMul(this.W2, hidden);
      return output;
    });
  }
}

class LayerNorm {
  constructor(embeddingDim, eps = 1e-5) {
    this.embeddingDim = embeddingDim;
    this.eps = eps;
    
    // Learnable parameters
    this.gamma = new Array(embeddingDim).fill(1);
    this.beta = new Array(embeddingDim).fill(0);
  }

  forward(x) {
    return x.map(xi => {
      // Calculate mean and variance
      const mean = xi.reduce((sum, val) => sum + val, 0) / xi.length;
      const variance = xi.reduce((sum, val) => sum + Math.pow(val - mean, 2), 0) / xi.length;
      
      // Normalize
      const normalized = xi.map(val => (val - mean) / Math.sqrt(variance + this.eps));
      
      // Scale and shift
      const output = normalized.map((val, i) => this.gamma[i] * val + this.beta[i]);
      
      return output;
    });
  }
}

// Generate sample text data
function generateTextData(nSamples = 100, maxLength = 20, vocabSize = 100) {
  const X = [];
  const y = [];
  
  for (let i = 0; i < nSamples; i++) {
    // Generate a simple sequence pattern
    const sequence = [];
    const startToken = Math.floor(Math.random() * (vocabSize - 10)) + 1; // Avoid 0 (end token)
    
    for (let j = 0; j < maxLength - 1; j++) {
      // Simple pattern: increment by 1, wrapping around
      const token = (startToken + j) % vocabSize;
      sequence.push(token);
    }
    
    // Add end token
    sequence.push(0);
    
    X.push(sequence.slice(0, -1)); // Input (without last token)
    y.push(sequence.slice(1));     // Target (shifted by one)
  }
  
  return { X, y };
}

// Demonstration of Transformer
function demonstrateTransformer() {
  console.log("Transformer Implementation from Scratch");
  console.log("================================");

  // Generate sample data
  console.log("\n1. Generating sample text data...");
  const { X, y } = generateTextData(100, 10, 50);
  console.log(`Generated ${X.length} sequences of length ${X[0].length}`);
  console.log(`Vocabulary size: 50`);
  
  // Show sample sequence
  console.log("\nSample sequence:");
  console.log(`Input:  [${X[0].join(', ')}]`);
  console.log(`Target: [${y[0].join(', ')}]`);
  
  // Create Transformer model
  console.log("\n2. Creating Transformer model...");
  const transformer = new Transformer(
    50,   // vocabSize
    32,   // embeddingDim
    4,    // numHeads
    2,    // numLayers
    10    // maxLength
  );
  
  console.log("Transformer architecture:");
  console.log(`  Vocabulary size: 50`);
  console.log(`  Embedding dimension: 32`);
  console.log(`  Number of heads: 4`);
  console.log(`  Number of layers: 2`);
  console.log(`  Maximum sequence length: 10`);
  
  // Test forward pass
  console.log("\n3. Testing forward pass...");
  const sampleProbs = transformer.forward(X[0]);
  console.log(`Input sequence length: ${X[0].length}`);
  console.log(`Output probabilities length: ${sampleProbs.length}`);
  console.log(`Probability vector size: ${sampleProbs[0].length}`);
  console.log(`Sample probabilities (first 5 values): [${sampleProbs[0].slice(0, 5).map(p => p.toFixed(4)).join(', ')}]`);
  
  // Test text generation
  console.log("\n4. Testing text generation...");
  const startTokens = [1, 2, 3]; // Start with a simple sequence
  const generated = transformer.generate(startTokens, 10, 0.8);
  console.log(`Start tokens: [${startTokens.join(', ')}]`);
  console.log(`Generated tokens: [${generated.join(', ')}]`);
  
  // Show layer components
  console.log("\n5. Transformer layer components:");
  console.log(`  Number of layers: ${transformer.layers.length}`);
  console.log(`  Attention heads per layer: ${transformer.layers[0].attention.numHeads}`);
  console.log(`  Feed-forward hidden dimension: ${transformer.layers[0].feedForward.hiddenDim}`);
  
  // Show embedding dimensions
  console.log("\n6. Embedding dimensions:");
  console.log(`  Token embedding matrix: ${transformer.tokenEmbedding.length} x ${transformer.tokenEmbedding[0].length}`);
  console.log(`  Position embedding matrix: ${transformer.positionEmbedding.length} x ${transformer.positionEmbedding[0].length}`);
  console.log(`  Output layer matrix: ${transformer.outputLayer.length} x ${transformer.outputLayer[0].length}`);
}

// Run demonstrations if this file is executed directly
if (typeof require !== 'undefined' && require.main === module) {
  demonstrateTransformer();
}

// Export for use in other modules
if (typeof module !== 'undefined' && module.exports) {
  module.exports = { Transformer, TransformerLayer, MultiHeadAttention, FeedForward, LayerNorm, generateTextData };
}