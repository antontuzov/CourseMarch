/**
 * Complete Demo of All JavaScript Implementations from the AI/ML Course
 * This file demonstrates all the key concepts from the 12-week course
 */

console.log("==============================================");
console.log("AI/ML Course - JavaScript Implementations Demo");
console.log("==============================================\n");

// Module 1: Mathematical Foundations
console.log("MODULE 1: MATHEMATICAL FOUNDATIONS");
console.log("----------------------------------");

// Week 1: Linear Algebra
console.log("\nWeek 1: Linear Algebra");
const { Vector, Matrix } = require('./module1/week1/linear-algebra-js.js');

const v1 = new Vector([1, 2, 3]);
const v2 = new Vector([4, 5, 6]);
console.log(`  Vector v1: ${v1.toString()}`);
console.log(`  Vector v2: ${v2.toString()}`);
console.log(`  v1 + v2 = ${v1.add(v2).toString()}`);
console.log(`  v1 · v2 = ${v1.dot(v2)}`);
console.log(`  |v1| = ${v1.magnitude().toFixed(4)}`);

const m1 = new Matrix([[1, 2], [3, 4]]);
const m2 = new Matrix([[5, 6], [7, 8]]);
console.log(`  Matrix m1:\n${m1.toString()}`);
console.log(`  Matrix m2:\n${m2.toString()}`);
console.log(`  m1 * m2:\n${m1.multiplyMatrix(m2).toString()}`);

// Week 2: Calculus
console.log("\nWeek 2: Calculus & Gradient Descent");
// For demonstration, we'll show a simple gradient descent implementation
function gradientDescentDemo() {
    // Simple quadratic function: f(x) = (x-3)^2 + 5
    // Derivative: f'(x) = 2(x-3)
    let x = 0; // Starting point
    const learningRate = 0.1;
    const iterations = 10;
    
    console.log(`  Minimizing f(x) = (x-3)^2 + 5 using gradient descent`);
    console.log(`  Starting at x = ${x}`);
    
    for (let i = 0; i < iterations; i++) {
        const gradient = 2 * (x - 3); // Derivative of f(x)
        x = x - learningRate * gradient;
        const fx = Math.pow(x - 3, 2) + 5;
        console.log(`    Iteration ${i+1}: x = ${x.toFixed(4)}, f(x) = ${fx.toFixed(4)}`);
    }
    
    console.log(`  Minimum found at x ≈ ${x.toFixed(4)} (actual minimum is at x = 3)`);
}

gradientDescentDemo();

// Week 3: Probability & Statistics
console.log("\nWeek 3: Probability & Statistics");
// Simple probability simulation
function probabilityDemo() {
    // Simulate coin flips
    const flips = 1000;
    let heads = 0;
    
    for (let i = 0; i < flips; i++) {
        if (Math.random() < 0.5) {
            heads++;
        }
    }
    
    const probability = heads / flips;
    console.log(`  Simulated ${flips} coin flips`);
    console.log(`  Heads: ${heads}, Tails: ${flips - heads}`);
    console.log(`  Estimated P(Heads) = ${probability.toFixed(4)} (actual: 0.5)`);
}

probabilityDemo();

// Module 2: Machine Learning Fundamentals
console.log("\n\nMODULE 2: MACHINE LEARNING FUNDAMENTALS");
console.log("----------------------------------------");

// Week 4: Linear Regression
console.log("\nWeek 4: Linear Regression");
// Simple linear regression implementation
function linearRegressionDemo() {
    // Sample data: y = 2x + 1 + noise
    const X = [1, 2, 3, 4, 5];
    const y = [3.1, 4.9, 7.2, 8.8, 11.1];
    
    // Calculate means
    const meanX = X.reduce((a, b) => a + b, 0) / X.length;
    const meanY = y.reduce((a, b) => a + b, 0) / y.length;
    
    // Calculate slope (beta1) and intercept (beta0)
    let numerator = 0;
    let denominator = 0;
    
    for (let i = 0; i < X.length; i++) {
        numerator += (X[i] - meanX) * (y[i] - meanY);
        denominator += Math.pow(X[i] - meanX, 2);
    }
    
    const slope = numerator / denominator;
    const intercept = meanY - slope * meanX;
    
    console.log(`  Linear regression model: y = ${slope.toFixed(2)}x + ${intercept.toFixed(2)}`);
    console.log(`  Sample predictions:`);
    [1, 3, 5].forEach(x => {
        const pred = slope * x + intercept;
        console.log(`    x = ${x} -> y = ${pred.toFixed(2)}`);
    });
}

linearRegressionDemo();

// Week 5: Decision Trees
console.log("\nWeek 5: Decision Trees");
// Simple decision tree concept
function decisionTreeDemo() {
    // Simple decision tree for classifying animals
    function classifyAnimal(hasFur, hasWings, canSwim) {
        if (hasFur) {
            if (canSwim) {
                return "Otter";
            } else {
                return "Dog";
            }
        } else {
            if (hasWings) {
                return "Bird";
            } else {
                if (canSwim) {
                    return "Fish";
                } else {
                    return "Reptile";
                }
            }
        }
    }
    
    console.log(`  Classification examples:`);
    console.log(`    [hasFur=true, hasWings=false, canSwim=true] -> ${classifyAnimal(true, false, true)}`);
    console.log(`    [hasFur=false, hasWings=true, canSwim=false] -> ${classifyAnimal(false, true, false)}`);
    console.log(`    [hasFur=true, hasWings=false, canSwim=false] -> ${classifyAnimal(true, false, false)}`);
}

decisionTreeDemo();

// Week 6: K-Means Clustering
console.log("\nWeek 6: K-Means Clustering");
// Simple K-means implementation
function kMeansDemo() {
    // Sample 2D data points
    const points = [
        [1, 1], [1.5, 2], [3, 4], [5, 7], [3.5, 5], [4.5, 5], [3.5, 4.5]
    ];
    
    // Initialize centroids
    let centroids = [[1, 1], [5, 7]];
    
    console.log(`  K-Means Clustering (k=2):`);
    console.log(`  Initial centroids: ${centroids.map(c => `[${c.join(', ')}]`).join(', ')}`);
    
    // Assign points to nearest centroid
    const clusters = [[], []];
    points.forEach(point => {
        const dist1 = Math.sqrt(Math.pow(point[0] - centroids[0][0], 2) + Math.pow(point[1] - centroids[0][1], 2));
        const dist2 = Math.sqrt(Math.pow(point[0] - centroids[1][0], 2) + Math.pow(point[1] - centroids[1][1], 2));
        if (dist1 < dist2) {
            clusters[0].push(point);
        } else {
            clusters[1].push(point);
        }
    });
    
    console.log(`  Cluster 1: ${clusters[0].map(p => `[${p.join(', ')}]`).join(', ')}`);
    console.log(`  Cluster 2: ${clusters[1].map(p => `[${p.join(', ')}]`).join(', ')}`);
}

kMeansDemo();

// Module 3: Deep Learning
console.log("\n\nMODULE 3: DEEP LEARNING");
console.log("-----------------------");

// Week 7: Neural Networks
console.log("\nWeek 7: Neural Networks");
// Simple perceptron implementation
function perceptronDemo() {
    // AND gate training data
    const trainingData = [
        { inputs: [0, 0], target: 0 },
        { inputs: [0, 1], target: 0 },
        { inputs: [1, 0], target: 0 },
        { inputs: [1, 1], target: 1 }
    ];
    
    // Initialize weights and bias
    let weights = [0.5, 0.5];
    let bias = -0.5;
    const learningRate = 0.1;
    
    console.log(`  Training simple perceptron for AND gate:`);
    console.log(`  Initial weights: [${weights.join(', ')}], bias: ${bias}`);
    
    // Training loop
    for (let epoch = 0; epoch < 10; epoch++) {
        let totalError = 0;
        
        trainingData.forEach(data => {
            // Forward pass
            const weightedSum = data.inputs[0] * weights[0] + data.inputs[1] * weights[1] + bias;
            const output = weightedSum > 0 ? 1 : 0;
            
            // Calculate error
            const error = data.target - output;
            totalError += Math.abs(error);
            
            // Update weights and bias
            weights[0] += learningRate * error * data.inputs[0];
            weights[1] += learningRate * error * data.inputs[1];
            bias += learningRate * error;
        });
        
        if (epoch % 5 === 0) {
            console.log(`    Epoch ${epoch}, Total Error: ${totalError}`);
        }
    }
    
    console.log(`  Final weights: [${weights.join(', ')}], bias: ${bias.toFixed(2)}`);
    console.log(`  Testing trained perceptron:`);
    trainingData.forEach(data => {
        const weightedSum = data.inputs[0] * weights[0] + data.inputs[1] * weights[1] + bias;
        const output = weightedSum > 0 ? 1 : 0;
        console.log(`    Input: [${data.inputs.join(', ')}] -> Output: ${output} (Target: ${data.target})`);
    });
}

perceptronDemo();

// Week 8: CNN Concepts
console.log("\nWeek 8: CNN Concepts");
// Simple convolution operation
function convolutionDemo() {
    // 3x3 input image
    const image = [
        [1, 2, 3],
        [4, 5, 6],
        [7, 8, 9]
    ];
    
    // 2x2 filter/kernel
    const filter = [
        [1, 0],
        [0, 1]
    ];
    
    console.log(`  Convolution operation:`);
    console.log(`  Input image:`);
    image.forEach(row => console.log(`    [${row.join(', ')}]`));
    console.log(`  Filter:`);
    filter.forEach(row => console.log(`    [${row.join(', ')}]`));
    
    // Apply convolution (valid padding)
    const output = [];
    for (let i = 0; i < image.length - filter.length + 1; i++) {
        const row = [];
        for (let j = 0; j < image[0].length - filter[0].length + 1; j++) {
            let sum = 0;
            for (let k = 0; k < filter.length; k++) {
                for (let l = 0; l < filter[0].length; l++) {
                    sum += image[i + k][j + l] * filter[k][l];
                }
            }
            row.push(sum);
        }
        output.push(row);
    }
    
    console.log(`  Output feature map:`);
    output.forEach(row => console.log(`    [${row.join(', ')}]`));
}

convolutionDemo();

// Week 9: Transformers
console.log("\nWeek 9: Transformers");
// Simple attention mechanism concept
function attentionDemo() {
    console.log(`  Attention mechanism concept:`);
    console.log(`  In transformers, attention computes weighted representations of input sequences.`);
    console.log(`  Simplified formula: Attention(Q, K, V) = softmax(QK^T / √d_k)V`);
    console.log(`  This allows the model to focus on relevant parts of the input.`);
    
    // Simple example
    const query = [1, 0];
    const keys = [[1, 0], [0, 1], [1, 1]];
    const values = [[10, 20], [30, 40], [50, 60]];
    
    console.log(`  Query: [${query.join(', ')}]`);
    console.log(`  Keys: ${keys.map(k => `[${k.join(', ')}]`).join(', ')}`);
    console.log(`  Values: ${values.map(v => `[${v.join(', ')}]`).join(', ')}`);
    
    // Compute attention scores (simplified)
    const scores = keys.map(key => 
        query[0] * key[0] + query[1] * key[1]  // Dot product
    );
    
    console.log(`  Attention scores: [${scores.map(s => s.toFixed(2)).join(', ')}]`);
    
    // Apply softmax (simplified)
    const expScores = scores.map(s => Math.exp(s));
    const sumExp = expScores.reduce((a, b) => a + b, 0);
    const attentionWeights = expScores.map(s => s / sumExp);
    
    console.log(`  Attention weights: [${attentionWeights.map(w => w.toFixed(3)).join(', ')}]`);
    
    // Compute weighted output
    const output = [0, 0];
    for (let i = 0; i < values.length; i++) {
        output[0] += attentionWeights[i] * values[i][0];
        output[1] += attentionWeights[i] * values[i][1];
    }
    
    console.log(`  Weighted output: [${output.map(o => o.toFixed(2)).join(', ')}]`);
}

attentionDemo();

// Module 4: Practical Applications & Deployment
console.log("\n\nMODULE 4: PRACTICAL APPLICATIONS & DEPLOYMENT");
console.log("---------------------------------------------");

// Week 10: NLP
console.log("\nWeek 10: Natural Language Processing");
// Simple text preprocessing
function nlpDemo() {
    const text = "The quick brown fox jumps over the lazy dog!";
    
    console.log(`  Original text: "${text}"`);
    
    // Convert to lowercase
    let processed = text.toLowerCase();
    console.log(`  Lowercase: "${processed}"`);
    
    // Remove punctuation
    processed = processed.replace(/[^\w\s]/g, '');
    console.log(`  No punctuation: "${processed}"`);
    
    // Tokenize
    const tokens = processed.trim().split(/\s+/);
    console.log(`  Tokens: [${tokens.join(', ')}]`);
    
    // Simple TF-IDF concept
    console.log(`  TF-IDF concept: Measures importance of words in documents`);
    console.log(`  TF (Term Frequency) = (Number of times term t appears in document) / (Total terms in document)`);
    console.log(`  IDF (Inverse Document Frequency) = log(Total documents / Documents containing term t)`);
    console.log(`  TF-IDF = TF * IDF`);
}

nlpDemo();

// Week 11: Computer Vision
console.log("\nWeek 11: Computer Vision");
// Simple edge detection concept
function edgeDetectionDemo() {
    console.log(`  Edge detection concept:`);
    console.log(`  Edges are detected by finding areas of rapid intensity change.`);
    console.log(`  Sobel operator is a common technique using convolution kernels.`);
    
    // Simple horizontal edge detection kernel
    const sobelX = [
        [-1, 0, 1],
        [-2, 0, 2],
        [-1, 0, 1]
    ];
    
    console.log(`  Sobel X kernel (horizontal edges):`);
    sobelX.forEach(row => console.log(`    [${row.join(', ')}]`));
}

edgeDetectionDemo();

// Week 12: Model Serving
console.log("\nWeek 12: Model Serving & Deployment");
// Demonstrate model serving concepts
function modelServingDemo() {
    console.log(`  Model serving concepts:`);
    console.log(`  - REST APIs for model predictions`);
    console.log(`  - Model versioning and management`);
    console.log(`  - Health checks and monitoring`);
    console.log(`  - Scalability considerations`);
    
    // Simple model registry concept
    const modelRegistry = {
        'linear-regression-v1': { type: 'regression', version: '1.0' },
        'classification-v2': { type: 'classification', version: '2.1' }
    };
    
    console.log(`  Model registry:`);
    Object.keys(modelRegistry).forEach(modelName => {
        const model = modelRegistry[modelName];
        console.log(`    ${modelName}: ${model.type} (v${model.version})`);
    });
}

modelServingDemo();

console.log("\n\n==============================================");
console.log("Demo completed successfully!");
console.log("All JavaScript implementations from the AI/ML course have been demonstrated.");
console.log("==============================================");