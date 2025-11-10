// K-Nearest Neighbors (KNN) Implementation from Scratch
// Week 5: Supervised Learning II

class KNN {
  constructor(k = 5, distanceMetric = 'euclidean') {
    this.k = k;
    this.distanceMetric = distanceMetric;
    this.XTrain = null;
    this.yTrain = null;
  }

  // Calculate Euclidean distance between two points
  static euclideanDistance(point1, point2) {
    let sum = 0;
    for (let i = 0; i < point1.length; i++) {
      sum += Math.pow(point1[i] - point2[i], 2);
    }
    return Math.sqrt(sum);
  }

  // Calculate Manhattan distance between two points
  static manhattanDistance(point1, point2) {
    let sum = 0;
    for (let i = 0; i < point1.length; i++) {
      sum += Math.abs(point1[i] - point2[i]);
    }
    return sum;
  }

  // Calculate cosine distance between two points
  static cosineDistance(point1, point2) {
    let dotProduct = 0;
    let norm1 = 0;
    let norm2 = 0;
    
    for (let i = 0; i < point1.length; i++) {
      dotProduct += point1[i] * point2[i];
      norm1 += Math.pow(point1[i], 2);
      norm2 += Math.pow(point2[i], 2);
    }
    
    norm1 = Math.sqrt(norm1);
    norm2 = Math.sqrt(norm2);
    
    if (norm1 === 0 || norm2 === 0) return 1;
    
    const cosineSimilarity = dotProduct / (norm1 * norm2);
    return 1 - cosineSimilarity;
  }

  // Calculate distance based on selected metric
  calculateDistance(point1, point2) {
    switch (this.distanceMetric) {
      case 'euclidean':
        return KNN.euclideanDistance(point1, point2);
      case 'manhattan':
        return KNN.manhattanDistance(point1, point2);
      case 'cosine':
        return KNN.cosineDistance(point1, point2);
      default:
        return KNN.euclideanDistance(point1, point2);
    }
  }

  // Fit the model (store training data)
  fit(X, y) {
    this.XTrain = X;
    this.yTrain = y;
    return this;
  }

  // Predict class for a single sample
  predictSingle(sample) {
    if (!this.XTrain || !this.yTrain) {
      throw new Error("Model not trained yet. Call fit() first.");
    }
    
    // Calculate distances to all training samples
    const distances = [];
    for (let i = 0; i < this.XTrain.length; i++) {
      const distance = this.calculateDistance(sample, this.XTrain[i]);
      distances.push({ index: i, distance: distance, label: this.yTrain[i] });
    }
    
    // Sort by distance and take k nearest neighbors
    distances.sort((a, b) => a.distance - b.distance);
    const kNearest = distances.slice(0, this.k);
    
    // Count class frequencies
    const classCounts = {};
    for (const neighbor of kNearest) {
      classCounts[neighbor.label] = (classCounts[neighbor.label] || 0) + 1;
    }
    
    // Return class with highest frequency
    let maxCount = 0;
    let predictedClass = null;
    for (const cls in classCounts) {
      if (classCounts[cls] > maxCount) {
        maxCount = classCounts[cls];
        predictedClass = cls;
      }
    }
    
    return predictedClass;
  }

  // Predict classes for multiple samples
  predict(X) {
    return X.map(sample => this.predictSingle(sample));
  }

  // Predict probabilities for each class
  predict_proba(X) {
    return X.map(sample => this.predictProbabilities(sample));
  }

  // Predict probabilities for a single sample
  predictProbabilities(sample) {
    if (!this.XTrain || !this.yTrain) {
      throw new Error("Model not trained yet. Call fit() first.");
    }
    
    // Calculate distances to all training samples
    const distances = [];
    for (let i = 0; i < this.XTrain.length; i++) {
      const distance = this.calculateDistance(sample, this.XTrain[i]);
      distances.push({ index: i, distance: distance, label: this.yTrain[i] });
    }
    
    // Sort by distance and take k nearest neighbors
    distances.sort((a, b) => a.distance - b.distance);
    const kNearest = distances.slice(0, this.k);
    
    // Count class frequencies
    const classCounts = {};
    for (const neighbor of kNearest) {
      classCounts[neighbor.label] = (classCounts[neighbor.label] || 0) + 1;
    }
    
    // Convert to probabilities
    const probabilities = {};
    const total = kNearest.length;
    for (const cls in classCounts) {
      probabilities[cls] = classCounts[cls] / total;
    }
    
    return probabilities;
  }

  // Calculate accuracy
  accuracy(X, y) {
    const predictions = this.predict(X);
    const correct = predictions.filter((pred, i) => pred === y[i]).length;
    return correct / y.length;
  }
}

// Weighted KNN implementation
class WeightedKNN extends KNN {
  constructor(k = 5, distanceMetric = 'euclidean') {
    super(k, distanceMetric);
  }

  // Predict class for a single sample with weighted voting
  predictSingle(sample) {
    if (!this.XTrain || !this.yTrain) {
      throw new Error("Model not trained yet. Call fit() first.");
    }
    
    // Calculate distances to all training samples
    const distances = [];
    for (let i = 0; i < this.XTrain.length; i++) {
      const distance = this.calculateDistance(sample, this.XTrain[i]);
      // Avoid division by zero
      const weight = distance === 0 ? Infinity : 1 / (distance + 1e-10);
      distances.push({ index: i, distance: distance, label: this.yTrain[i], weight: weight });
    }
    
    // Sort by distance and take k nearest neighbors
    distances.sort((a, b) => a.distance - b.distance);
    const kNearest = distances.slice(0, this.k);
    
    // Weighted voting
    const classWeights = {};
    for (const neighbor of kNearest) {
      classWeights[neighbor.label] = (classWeights[neighbor.label] || 0) + neighbor.weight;
    }
    
    // Return class with highest weight
    let maxWeight = 0;
    let predictedClass = null;
    for (const cls in classWeights) {
      if (classWeights[cls] > maxWeight) {
        maxWeight = classWeights[cls];
        predictedClass = cls;
      }
    }
    
    return predictedClass;
  }
}

// Generate sample data for classification
function generateClassificationData(nSamples = 1000) {
  const X = [];
  const y = [];
  
  for (let i = 0; i < nSamples; i++) {
    const x1 = Math.random() * 10;
    const x2 = Math.random() * 10;
    
    // Create decision boundaries
    let classLabel;
    if (Math.pow(x1 - 3, 2) + Math.pow(x2 - 3, 2) < 4) {
      classLabel = 0; // Circle around (3,3)
    } else if (Math.pow(x1 - 7, 2) + Math.pow(x2 - 7, 2) < 4) {
      classLabel = 1; // Circle around (7,7)
    } else {
      classLabel = 2; // Rest
    }
    
    X.push([x1, x2]);
    y.push(classLabel);
  }
  
  return { X, y };
}

// Demonstration of KNN
function demonstrateKNN() {
  console.log("K-Nearest Neighbors (KNN) Implementation from Scratch");
  console.log("================================================");

  // Generate sample data
  console.log("\n1. Generating sample data...");
  const { X, y } = generateClassificationData(1000);
  
  // Split data into train and test sets
  const splitIndex = Math.floor(X.length * 0.8);
  const XTrain = X.slice(0, splitIndex);
  const yTrain = y.slice(0, splitIndex);
  const XTest = X.slice(splitIndex);
  const yTest = y.slice(splitIndex);
  
  console.log(`Training set size: ${XTrain.length}`);
  console.log(`Test set size: ${XTest.length}`);

  // Train KNN model
  console.log("\n2. Training KNN model...");
  const knn = new KNN(5, 'euclidean');
  knn.fit(XTrain, yTrain);
  
  // Make predictions
  console.log("\n3. Making predictions...");
  const yPred = knn.predict(XTest);
  
  // Evaluate model
  console.log("\n4. Evaluating model...");
  const accuracy = knn.accuracy(XTest, yTest);
  console.log(`KNN Accuracy: ${(accuracy * 100).toFixed(2)}%`);
  
  // Try different k values
  console.log("\n5. Testing different k values:");
  const kValues = [1, 3, 5, 7, 9, 11];
  for (const k of kValues) {
    const knnK = new KNN(k, 'euclidean');
    knnK.fit(XTrain, yTrain);
    const accuracyK = knnK.accuracy(XTest, yTest);
    console.log(`  k=${k}: Accuracy = ${(accuracyK * 100).toFixed(2)}%`);
  }
  
  // Try different distance metrics
  console.log("\n6. Testing different distance metrics (k=5):");
  const metrics = ['euclidean', 'manhattan', 'cosine'];
  for (const metric of metrics) {
    const knnMetric = new KNN(5, metric);
    knnMetric.fit(XTrain, yTrain);
    const accuracyMetric = knnMetric.accuracy(XTest, yTest);
    console.log(`  ${metric}: Accuracy = ${(accuracyMetric * 100).toFixed(2)}%`);
  }
  
  // Train weighted KNN model
  console.log("\n7. Training weighted KNN model...");
  const weightedKNN = new WeightedKNN(5, 'euclidean');
  weightedKNN.fit(XTrain, yTrain);
  
  // Evaluate weighted KNN
  const weightedAccuracy = weightedKNN.accuracy(XTest, yTest);
  console.log(`Weighted KNN Accuracy: ${(weightedAccuracy * 100).toFixed(2)}%`);
  
  // Show some predictions with probabilities
  console.log("\n8. Sample predictions with probabilities:");
  const sampleProbs = knn.predict_proba(XTest.slice(0, 5));
  for (let i = 0; i < 5; i++) {
    console.log(`  Sample ${i+1}: Features=[${XTest[i].join(', ')}], Actual=${yTest[i]}, Predicted=${yPred[i]}`);
    console.log(`    Probabilities:`, sampleProbs[i]);
  }
}

// Run demonstrations if this file is executed directly
if (typeof require !== 'undefined' && require.main === module) {
  demonstrateKNN();
}

// Export for use in other modules
if (typeof module !== 'undefined' && module.exports) {
  module.exports = { KNN, WeightedKNN, generateClassificationData };
}