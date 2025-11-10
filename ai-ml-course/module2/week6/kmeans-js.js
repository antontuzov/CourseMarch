// K-Means Clustering Implementation from Scratch
// Week 6: Unsupervised Learning

class KMeans {
  constructor(k = 3, maxIterations = 100, tolerance = 1e-4) {
    this.k = k;
    this.maxIterations = maxIterations;
    this.tolerance = tolerance;
    this.centroids = null;
    this.labels = null;
    this.inertia = null;
  }

  // Calculate Euclidean distance between two points
  static euclideanDistance(point1, point2) {
    let sum = 0;
    for (let i = 0; i < point1.length; i++) {
      sum += Math.pow(point1[i] - point2[i], 2);
    }
    return Math.sqrt(sum);
  }

  // Initialize centroids randomly
  initializeCentroids(X) {
    const nSamples = X.length;
    const nFeatures = X[0].length;
    const centroids = [];
    
    // Select k random samples as initial centroids
    const indices = [];
    while (indices.length < this.k) {
      const randomIndex = Math.floor(Math.random() * nSamples);
      if (!indices.includes(randomIndex)) {
        indices.push(randomIndex);
      }
    }
    
    for (const index of indices) {
      centroids.push([...X[index]]);
    }
    
    return centroids;
  }

  // Assign samples to closest centroids
  assignClusters(X, centroids) {
    const labels = [];
    
    for (const sample of X) {
      let minDistance = Infinity;
      let closestCentroid = -1;
      
      for (let i = 0; i < centroids.length; i++) {
        const distance = KMeans.euclideanDistance(sample, centroids[i]);
        if (distance < minDistance) {
          minDistance = distance;
          closestCentroid = i;
        }
      }
      
      labels.push(closestCentroid);
    }
    
    return labels;
  }

  // Update centroids based on current assignments
  updateCentroids(X, labels) {
    const nFeatures = X[0].length;
    const newCentroids = [];
    
    for (let i = 0; i < this.k; i++) {
      // Find all samples assigned to centroid i
      const clusterSamples = [];
      for (let j = 0; j < X.length; j++) {
        if (labels[j] === i) {
          clusterSamples.push(X[j]);
        }
      }
      
      // If no samples assigned to this centroid, keep it unchanged
      if (clusterSamples.length === 0) {
        newCentroids.push([...this.centroids[i]]);
        continue;
      }
      
      // Calculate mean of all samples in this cluster
      const newCentroid = new Array(nFeatures).fill(0);
      for (const sample of clusterSamples) {
        for (let j = 0; j < nFeatures; j++) {
          newCentroid[j] += sample[j];
        }
      }
      
      for (let j = 0; j < nFeatures; j++) {
        newCentroid[j] /= clusterSamples.length;
      }
      
      newCentroids.push(newCentroid);
    }
    
    return newCentroids;
  }

  // Calculate inertia (sum of squared distances to centroids)
  calculateInertia(X, labels, centroids) {
    let inertia = 0;
    
    for (let i = 0; i < X.length; i++) {
      const sample = X[i];
      const centroid = centroids[labels[i]];
      const distance = KMeans.euclideanDistance(sample, centroid);
      inertia += distance * distance;
    }
    
    return inertia;
  }

  // Check for convergence
  hasConverged(oldCentroids, newCentroids) {
    for (let i = 0; i < this.k; i++) {
      const distance = KMeans.euclideanDistance(oldCentroids[i], newCentroids[i]);
      if (distance > this.tolerance) {
        return false;
      }
    }
    return true;
  }

  // Fit the model
  fit(X) {
    const nSamples = X.length;
    
    // Initialize centroids
    this.centroids = this.initializeCentroids(X);
    
    // Iteratively update centroids
    for (let iteration = 0; iteration < this.maxIterations; iteration++) {
      // Assign samples to clusters
      this.labels = this.assignClusters(X, this.centroids);
      
      // Update centroids
      const newCentroids = this.updateCentroids(X, this.labels);
      
      // Check for convergence
      if (this.hasConverged(this.centroids, newCentroids)) {
        console.log(`Converged after ${iteration + 1} iterations`);
        break;
      }
      
      this.centroids = newCentroids;
    }
    
    // Calculate final inertia
    this.inertia = this.calculateInertia(X, this.labels, this.centroids);
    
    return this;
  }

  // Predict cluster for new samples
  predict(X) {
    if (!this.centroids) {
      throw new Error("Model not trained yet. Call fit() first.");
    }
    
    return this.assignClusters(X, this.centroids);
  }

  // Get cluster centers
  getCentroids() {
    return this.centroids ? [...this.centroids] : null;
  }

  // Get inertia
  getInertia() {
    return this.inertia;
  }
}

// K-Means++ implementation for better centroid initialization
class KMeansPlusPlus extends KMeans {
  constructor(k = 3, maxIterations = 100, tolerance = 1e-4) {
    super(k, maxIterations, tolerance);
  }

  // Initialize centroids using K-Means++ algorithm
  initializeCentroids(X) {
    const nSamples = X.length;
    const nFeatures = X[0].length;
    const centroids = [];
    
    // Choose first centroid randomly
    const firstIndex = Math.floor(Math.random() * nSamples);
    centroids.push([...X[firstIndex]]);
    
    // Choose remaining centroids
    for (let c = 1; c < this.k; c++) {
      // Calculate squared distances to nearest centroid for each sample
      const distances = [];
      for (const sample of X) {
        let minDistance = Infinity;
        for (const centroid of centroids) {
          const distance = KMeans.euclideanDistance(sample, centroid);
          if (distance < minDistance) {
            minDistance = distance;
          }
        }
        distances.push(minDistance * minDistance); // Squared distance
      }
      
      // Convert distances to probabilities
      const sumDistances = distances.reduce((sum, d) => sum + d, 0);
      const probabilities = distances.map(d => d / sumDistances);
      
      // Choose next centroid based on probabilities
      let cumulativeProbability = 0;
      const randomValue = Math.random();
      let selectedIndex = 0;
      
      for (let i = 0; i < probabilities.length; i++) {
        cumulativeProbability += probabilities[i];
        if (randomValue <= cumulativeProbability) {
          selectedIndex = i;
          break;
        }
      }
      
      centroids.push([...X[selectedIndex]]);
    }
    
    return centroids;
  }
}

// Generate sample data for clustering
function generateClusteringData(nSamples = 300) {
  const X = [];
  
  // Generate 3 clusters
  // Cluster 1: centered at (2, 2)
  for (let i = 0; i < nSamples / 3; i++) {
    const x = 2 + Math.random() * 2 - 1; // 2 ± 1
    const y = 2 + Math.random() * 2 - 1; // 2 ± 1
    X.push([x, y]);
  }
  
  // Cluster 2: centered at (6, 6)
  for (let i = 0; i < nSamples / 3; i++) {
    const x = 6 + Math.random() * 2 - 1; // 6 ± 1
    const y = 6 + Math.random() * 2 - 1; // 6 ± 1
    X.push([x, y]);
  }
  
  // Cluster 3: centered at (2, 6)
  for (let i = 0; i < nSamples / 3; i++) {
    const x = 2 + Math.random() * 2 - 1; // 2 ± 1
    const y = 6 + Math.random() * 2 - 1; // 6 ± 1
    X.push([x, y]);
  }
  
  return X;
}

// Demonstration of K-Means
function demonstrateKMeans() {
  console.log("K-Means Clustering Implementation from Scratch");
  console.log("==========================================");

  // Generate sample data
  console.log("\n1. Generating sample data...");
  const X = generateClusteringData(300);
  console.log(`Generated ${X.length} samples with 2 features each`);
  
  // Train standard K-Means model
  console.log("\n2. Training standard K-Means model...");
  const kmeans = new KMeans(3, 100, 1e-4);
  kmeans.fit(X);
  
  // Show results
  console.log("\n3. K-Means Results:");
  console.log(`Final inertia: ${kmeans.getInertia().toFixed(5)}`);
  console.log("Cluster centroids:");
  const centroids = kmeans.getCentroids();
  for (let i = 0; i < centroids.length; i++) {
    console.log(`  Cluster ${i}: [${centroids[i].map(val => val.toFixed(5)).join(', ')}]`);
  }
  
  // Train K-Means++ model
  console.log("\n4. Training K-Means++ model...");
  const kmeansPlus = new KMeansPlusPlus(3, 100, 1e-4);
  kmeansPlus.fit(X);
  
  // Compare results
  console.log("\n5. K-Means++ Results:");
  console.log(`Final inertia: ${kmeansPlus.getInertia().toFixed(5)}`);
  console.log("Cluster centroids:");
  const centroidsPlus = kmeansPlus.getCentroids();
  for (let i = 0; i < centroidsPlus.length; i++) {
    console.log(`  Cluster ${i}: [${centroidsPlus[i].map(val => val.toFixed(5)).join(', ')}]`);
  }
  
  // Test different k values
  console.log("\n6. Testing different k values:");
  const kValues = [2, 3, 4, 5];
  for (const k of kValues) {
    const kmeansK = new KMeans(k, 100, 1e-4);
    kmeansK.fit(X);
    console.log(`  k=${k}: Inertia = ${kmeansK.getInertia().toFixed(5)}`);
  }
  
  // Show some predictions
  console.log("\n7. Sample predictions:");
  const samplePoints = [[1, 1], [5, 5], [1, 5], [8, 8]];
  const predictions = kmeans.predict(samplePoints);
  for (let i = 0; i < samplePoints.length; i++) {
    console.log(`  Point [${samplePoints[i].join(', ')}] -> Cluster ${predictions[i]}`);
  }
}

// Run demonstrations if this file is executed directly
if (typeof require !== 'undefined' && require.main === module) {
  demonstrateKMeans();
}

// Export for use in other modules
if (typeof module !== 'undefined' && module.exports) {
  module.exports = { KMeans, KMeansPlusPlus, generateClusteringData };
}