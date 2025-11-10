// Decision Tree Implementation from Scratch
// Week 5: Supervised Learning II

class DecisionTreeNode {
  constructor() {
    this.featureIndex = null;
    this.threshold = null;
    this.left = null;
    this.right = null;
    this.value = null; // For leaf nodes
    this.isLeaf = false;
  }
}

class DecisionTree {
  constructor(maxDepth = null, minSamplesSplit = 2, minSamplesLeaf = 1) {
    this.maxDepth = maxDepth;
    this.minSamplesSplit = minSamplesSplit;
    this.minSamplesLeaf = minSamplesLeaf;
    this.root = null;
  }

  // Calculate Gini impurity
  static giniImpurity(y) {
    if (y.length === 0) return 0;
    
    const counts = {};
    for (const label of y) {
      counts[label] = (counts[label] || 0) + 1;
    }
    
    let gini = 1;
    for (const label in counts) {
      const probability = counts[label] / y.length;
      gini -= probability * probability;
    }
    
    return gini;
  }

  // Calculate information gain
  static informationGain(y, leftY, rightY) {
    const totalLength = y.length;
    const leftLength = leftY.length;
    const rightLength = rightY.length;
    
    if (totalLength === 0 || leftLength === 0 || rightLength === 0) {
      return 0;
    }
    
    const parentGini = DecisionTree.giniImpurity(y);
    const leftGini = DecisionTree.giniImpurity(leftY);
    const rightGini = DecisionTree.giniImpurity(rightY);
    
    const weightedGini = (leftLength / totalLength) * leftGini + (rightLength / totalLength) * rightGini;
    return parentGini - weightedGini;
  }

  // Split data based on feature and threshold
  static splitData(X, y, featureIndex, threshold) {
    const leftX = [];
    const leftY = [];
    const rightX = [];
    const rightY = [];
    
    for (let i = 0; i < X.length; i++) {
      if (X[i][featureIndex] <= threshold) {
        leftX.push(X[i]);
        leftY.push(y[i]);
      } else {
        rightX.push(X[i]);
        rightY.push(y[i]);
      }
    }
    
    return { leftX, leftY, rightX, rightY };
  }

  // Find best split
  static findBestSplit(X, y) {
    if (y.length === 0) return null;
    
    let bestGain = -Infinity;
    let bestFeature = null;
    let bestThreshold = null;
    
    const nFeatures = X[0].length;
    
    // Try all features
    for (let featureIndex = 0; featureIndex < nFeatures; featureIndex++) {
      // Get unique values for this feature
      const values = [...new Set(X.map(row => row[featureIndex]))].sort((a, b) => a - b);
      
      // Try all possible thresholds (midpoints between consecutive values)
      for (let i = 0; i < values.length - 1; i++) {
        const threshold = (values[i] + values[i + 1]) / 2;
        
        const { leftX, leftY, rightX, rightY } = DecisionTree.splitData(X, y, featureIndex, threshold);
        const gain = DecisionTree.informationGain(y, leftY, rightY);
        
        if (gain > bestGain) {
          bestGain = gain;
          bestFeature = featureIndex;
          bestThreshold = threshold;
        }
      }
    }
    
    return { featureIndex: bestFeature, threshold: bestThreshold, gain: bestGain };
  }

  // Build tree recursively
  buildTree(X, y, depth = 0) {
    // Create leaf node if stopping conditions are met
    if (
      y.length < this.minSamplesSplit ||
      (this.maxDepth !== null && depth >= this.maxDepth) ||
      new Set(y).size === 1
    ) {
      const node = new DecisionTreeNode();
      node.isLeaf = true;
      
      // Find most common class
      const counts = {};
      for (const label of y) {
        counts[label] = (counts[label] || 0) + 1;
      }
      
      let maxCount = 0;
      let maxValue = null;
      for (const label in counts) {
        if (counts[label] > maxCount) {
          maxCount = counts[label];
          maxValue = label;
        }
      }
      
      node.value = maxValue;
      return node;
    }
    
    // Find best split
    const bestSplit = DecisionTree.findBestSplit(X, y);
    
    // Create leaf if no good split found
    if (!bestSplit || bestSplit.gain <= 0) {
      const node = new DecisionTreeNode();
      node.isLeaf = true;
      
      // Find most common class
      const counts = {};
      for (const label of y) {
        counts[label] = (counts[label] || 0) + 1;
      }
      
      let maxCount = 0;
      let maxValue = null;
      for (const label in counts) {
        if (counts[label] > maxCount) {
          maxCount = counts[label];
          maxValue = label;
        }
      }
      
      node.value = maxValue;
      return node;
    }
    
    // Create internal node
    const node = new DecisionTreeNode();
    node.featureIndex = bestSplit.featureIndex;
    node.threshold = bestSplit.threshold;
    
    // Split data
    const { leftX, leftY, rightX, rightY } = DecisionTree.splitData(X, y, bestSplit.featureIndex, bestSplit.threshold);
    
    // Check minimum samples leaf condition
    if (leftY.length < this.minSamplesLeaf || rightY.length < this.minSamplesLeaf) {
      node.isLeaf = true;
      
      // Find most common class
      const counts = {};
      for (const label of y) {
        counts[label] = (counts[label] || 0) + 1;
      }
      
      let maxCount = 0;
      let maxValue = null;
      for (const label in counts) {
        if (counts[label] > maxCount) {
          maxCount = counts[label];
          maxValue = label;
        }
      }
      
      node.value = maxValue;
      return node;
    }
    
    // Recursively build left and right subtrees
    node.left = this.buildTree(leftX, leftY, depth + 1);
    node.right = this.buildTree(rightX, rightY, depth + 1);
    
    return node;
  }

  // Fit the model
  fit(X, y) {
    this.root = this.buildTree(X, y);
    return this;
  }

  // Predict single sample
  predictSingle(sample) {
    let node = this.root;
    
    while (!node.isLeaf) {
      if (sample[node.featureIndex] <= node.threshold) {
        node = node.left;
      } else {
        node = node.right;
      }
    }
    
    return node.value;
  }

  // Predict multiple samples
  predict(X) {
    if (!this.root) {
      throw new Error("Model not trained yet. Call fit() first.");
    }
    
    return X.map(sample => this.predictSingle(sample));
  }

  // Calculate accuracy
  accuracy(X, y) {
    const predictions = this.predict(X);
    const correct = predictions.filter((pred, i) => pred === y[i]).length;
    return correct / y.length;
  }
}

// Random Forest implementation
class RandomForest {
  constructor(nTrees = 10, maxDepth = null, minSamplesSplit = 2, minSamplesLeaf = 1) {
    this.nTrees = nTrees;
    this.maxDepth = maxDepth;
    this.minSamplesSplit = minSamplesSplit;
    this.minSamplesLeaf = minSamplesLeaf;
    this.trees = [];
  }

  // Bootstrap sampling
  static bootstrapSample(X, y) {
    const nSamples = X.length;
    const indices = [];
    for (let i = 0; i < nSamples; i++) {
      indices.push(Math.floor(Math.random() * nSamples));
    }
    
    const XSample = indices.map(i => X[i]);
    const ySample = indices.map(i => y[i]);
    
    return { XSample, ySample };
  }

  // Fit the model
  fit(X, y) {
    this.trees = [];
    
    for (let i = 0; i < this.nTrees; i++) {
      // Bootstrap sample
      const { XSample, ySample } = RandomForest.bootstrapSample(X, y);
      
      // Create and train tree
      const tree = new DecisionTree(this.maxDepth, this.minSamplesSplit, this.minSamplesLeaf);
      tree.fit(XSample, ySample);
      this.trees.push(tree);
    }
    
    return this;
  }

  // Predict multiple samples
  predict(X) {
    if (this.trees.length === 0) {
      throw new Error("Model not trained yet. Call fit() first.");
    }
    
    // Get predictions from all trees
    const treePredictions = this.trees.map(tree => tree.predict(X));
    
    // Majority vote for each sample
    const finalPredictions = [];
    for (let i = 0; i < X.length; i++) {
      const votes = {};
      for (let j = 0; j < this.trees.length; j++) {
        const prediction = treePredictions[j][i];
        votes[prediction] = (votes[prediction] || 0) + 1;
      }
      
      // Find class with most votes
      let maxVotes = 0;
      let bestClass = null;
      for (const cls in votes) {
        if (votes[cls] > maxVotes) {
          maxVotes = votes[cls];
          bestClass = cls;
        }
      }
      
      finalPredictions.push(bestClass);
    }
    
    return finalPredictions;
  }

  // Calculate accuracy
  accuracy(X, y) {
    const predictions = this.predict(X);
    const correct = predictions.filter((pred, i) => pred === y[i]).length;
    return correct / y.length;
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
    if (x1 < 3 && x2 < 3) {
      classLabel = 0;
    } else if (x1 > 7 && x2 > 7) {
      classLabel = 1;
    } else if (x1 > 5 && x2 < 5) {
      classLabel = 2;
    } else {
      // Random assignment for overlapping regions
      classLabel = Math.floor(Math.random() * 3);
    }
    
    X.push([x1, x2]);
    y.push(classLabel);
  }
  
  return { X, y };
}

// Demonstration of decision tree
function demonstrateDecisionTree() {
  console.log("Decision Tree Implementation from Scratch");
  console.log("======================================");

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

  // Train decision tree model
  console.log("\n2. Training decision tree model...");
  const tree = new DecisionTree(5, 2, 1);
  tree.fit(XTrain, yTrain);
  
  // Make predictions
  console.log("\n3. Making predictions...");
  const yPred = tree.predict(XTest);
  
  // Evaluate model
  console.log("\n4. Evaluating model...");
  const accuracy = tree.accuracy(XTest, yTest);
  console.log(`Decision Tree Accuracy: ${(accuracy * 100).toFixed(2)}%`);
  
  // Train random forest model
  console.log("\n5. Training random forest model...");
  const forest = new RandomForest(10, 5, 2, 1);
  forest.fit(XTrain, yTrain);
  
  // Evaluate random forest
  const forestAccuracy = forest.accuracy(XTest, yTest);
  console.log(`Random Forest Accuracy: ${(forestAccuracy * 100).toFixed(2)}%`);
  
  // Show some predictions
  console.log("\n6. Sample predictions:");
  for (let i = 0; i < 5; i++) {
    console.log(`  Sample ${i+1}: Features=[${XTest[i].join(', ')}], Actual=${yTest[i]}, Predicted=${yPred[i]}`);
  }
}

// Run demonstrations if this file is executed directly
if (typeof require !== 'undefined' && require.main === module) {
  demonstrateDecisionTree();
}

// Export for use in other modules
if (typeof module !== 'undefined' && module.exports) {
  module.exports = { DecisionTree, RandomForest, generateClassificationData };
}