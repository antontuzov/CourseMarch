// Principal Component Analysis (PCA) Implementation from Scratch
// Week 6: Unsupervised Learning

class PCA {
  constructor(nComponents = 2) {
    this.nComponents = nComponents;
    this.components = null;
    this.mean = null;
    this.explainedVariance = null;
    this.explainedVarianceRatio = null;
  }

  // Calculate mean of each feature
  calculateMean(X) {
    const nSamples = X.length;
    const nFeatures = X[0].length;
    const mean = new Array(nFeatures).fill(0);
    
    for (const sample of X) {
      for (let i = 0; i < nFeatures; i++) {
        mean[i] += sample[i];
      }
    }
    
    for (let i = 0; i < nFeatures; i++) {
      mean[i] /= nSamples;
    }
    
    return mean;
  }

  // Center the data (subtract mean)
  centerData(X, mean) {
    return X.map(sample => 
      sample.map((value, i) => value - mean[i])
    );
  }

  // Calculate covariance matrix
  calculateCovarianceMatrix(X) {
    const nSamples = X.length;
    const nFeatures = X[0].length;
    
    // Initialize covariance matrix
    const covMatrix = Array(nFeatures).fill().map(() => Array(nFeatures).fill(0));
    
    // Calculate covariance for each pair of features
    for (let i = 0; i < nFeatures; i++) {
      for (let j = 0; j < nFeatures; j++) {
        let covariance = 0;
        for (let k = 0; k < nSamples; k++) {
          covariance += X[k][i] * X[k][j];
        }
        covMatrix[i][j] = covariance / (nSamples - 1);
      }
    }
    
    return covMatrix;
  }

  // Simple power iteration method to find dominant eigenvector
  powerIteration(matrix, iterations = 1000) {
    const n = matrix.length;
    let eigenvector = new Array(n).fill(1);
    
    // Normalize initial vector
    let norm = Math.sqrt(eigenvector.reduce((sum, val) => sum + val * val, 0));
    eigenvector = eigenvector.map(val => val / norm);
    
    // Iteratively multiply by matrix
    for (let iter = 0; iter < iterations; iter++) {
      // Matrix-vector multiplication
      const newVector = new Array(n).fill(0);
      for (let i = 0; i < n; i++) {
        for (let j = 0; j < n; j++) {
          newVector[i] += matrix[i][j] * eigenvector[j];
        }
      }
      
      // Normalize
      norm = Math.sqrt(newVector.reduce((sum, val) => sum + val * val, 0));
      eigenvector = newVector.map(val => val / norm);
    }
    
    // Calculate eigenvalue
    let eigenvalue = 0;
    for (let i = 0; i < n; i++) {
      for (let j = 0; j < n; j++) {
        eigenvalue += eigenvector[i] * matrix[i][j] * eigenvector[j];
      }
    }
    
    return { eigenvalue, eigenvector };
  }

  // Deflate matrix to find next eigenvector
  deflateMatrix(matrix, eigenvalue, eigenvector) {
    const n = matrix.length;
    const deflated = JSON.parse(JSON.stringify(matrix)); // Deep copy
    
    // Subtract outer product from matrix
    for (let i = 0; i < n; i++) {
      for (let j = 0; j < n; j++) {
        deflated[i][j] -= eigenvalue * eigenvector[i] * eigenvector[j];
      }
    }
    
    return deflated;
  }

  // Fit the model
  fit(X) {
    const nSamples = X.length;
    const nFeatures = X[0].length;
    
    // Validate nComponents
    if (this.nComponents > nFeatures) {
      throw new Error(`nComponents (${this.nComponents}) cannot be greater than number of features (${nFeatures})`);
    }
    
    // Calculate mean
    this.mean = this.calculateMean(X);
    
    // Center the data
    const XCentered = this.centerData(X, this.mean);
    
    // Calculate covariance matrix
    const covMatrix = this.calculateCovarianceMatrix(XCentered);
    
    // Find principal components using power iteration
    this.components = [];
    this.explainedVariance = [];
    let currentMatrix = JSON.parse(JSON.stringify(covMatrix)); // Deep copy
    
    for (let i = 0; i < this.nComponents; i++) {
      // Find dominant eigenvector
      const { eigenvalue, eigenvector } = this.powerIteration(currentMatrix);
      
      // Store component
      this.components.push(eigenvector);
      this.explainedVariance.push(eigenvalue);
      
      // Deflate matrix for next iteration
      currentMatrix = this.deflateMatrix(currentMatrix, eigenvalue, eigenvector);
    }
    
    // Calculate explained variance ratio
    const totalVariance = this.explainedVariance.reduce((sum, val) => sum + val, 0);
    this.explainedVarianceRatio = this.explainedVariance.map(val => val / totalVariance);
    
    return this;
  }

  // Transform data to principal component space
  transform(X) {
    if (!this.components) {
      throw new Error("Model not trained yet. Call fit() first.");
    }
    
    // Center the data
    const XCentered = this.centerData(X, this.mean);
    
    // Project data onto principal components
    const transformed = [];
    for (const sample of XCentered) {
      const projected = [];
      for (const component of this.components) {
        // Dot product
        let projection = 0;
        for (let i = 0; i < sample.length; i++) {
          projection += sample[i] * component[i];
        }
        projected.push(projection);
      }
      transformed.push(projected);
    }
    
    return transformed;
  }

  // Fit and transform in one step
  fitTransform(X) {
    return this.fit(X).transform(X);
  }

  // Get principal components
  getComponents() {
    return this.components ? [...this.components] : null;
  }

  // Get explained variance
  getExplainedVariance() {
    return this.explainedVariance ? [...this.explainedVariance] : null;
  }

  // Get explained variance ratio
  getExplainedVarianceRatio() {
    return this.explainedVarianceRatio ? [...this.explainedVarianceRatio] : null;
  }
}

// Generate sample data for PCA
function generatePCData(nSamples = 100) {
  const X = [];
  
  // Generate correlated data
  for (let i = 0; i < nSamples; i++) {
    const x1 = Math.random() * 10;
    // x2 is correlated with x1 plus some noise
    const x2 = 0.8 * x1 + Math.random() * 2;
    // x3 is also correlated with x1 plus some noise
    const x3 = 0.6 * x1 + Math.random() * 3;
    // x4 is independent noise
    const x4 = Math.random() * 5;
    
    X.push([x1, x2, x3, x4]);
  }
  
  return X;
}

// Demonstration of PCA
function demonstratePCA() {
  console.log("Principal Component Analysis (PCA) Implementation from Scratch");
  console.log("========================================================");

  // Generate sample data
  console.log("\n1. Generating sample data...");
  const X = generatePCData(100);
  console.log(`Generated ${X.length} samples with ${X[0].length} features each`);
  
  // Show some original data
  console.log("\n2. Sample original data:");
  for (let i = 0; i < 3; i++) {
    console.log(`  Sample ${i+1}: [${X[i].map(val => val.toFixed(3)).join(', ')}]`);
  }
  
  // Train PCA model
  console.log("\n3. Training PCA model...");
  const pca = new PCA(2);
  const XTransformed = pca.fitTransform(X);
  
  // Show results
  console.log("\n4. PCA Results:");
  console.log(`Reduced from ${X[0].length} to ${pca.nComponents} dimensions`);
  
  console.log("\nPrincipal Components:");
  const components = pca.getComponents();
  for (let i = 0; i < components.length; i++) {
    console.log(`  PC ${i+1}: [${components[i].map(val => val.toFixed(5)).join(', ')}]`);
  }
  
  console.log("\nExplained Variance:");
  const explainedVariance = pca.getExplainedVariance();
  const explainedVarianceRatio = pca.getExplainedVarianceRatio();
  for (let i = 0; i < explainedVariance.length; i++) {
    console.log(`  PC ${i+1}: ${explainedVariance[i].toFixed(5)} (${(explainedVarianceRatio[i] * 100).toFixed(2)}%)`);
  }
  
  console.log(`  Total explained variance: ${(explainedVarianceRatio.reduce((sum, val) => sum + val, 0) * 100).toFixed(2)}%`);
  
  // Show some transformed data
  console.log("\n5. Sample transformed data:");
  for (let i = 0; i < 3; i++) {
    console.log(`  Sample ${i+1}: [${XTransformed[i].map(val => val.toFixed(3)).join(', ')}]`);
  }
  
  // Test different numbers of components
  console.log("\n6. Testing different numbers of components:");
  const nComponentsList = [1, 2, 3, 4];
  for (const n of nComponentsList) {
    const pcaN = new PCA(n);
    pcaN.fit(X);
    const ratio = pcaN.getExplainedVarianceRatio().reduce((sum, val) => sum + val, 0);
    console.log(`  n_components=${n}: Explained variance = ${(ratio * 100).toFixed(2)}%`);
  }
}

// Run demonstrations if this file is executed directly
if (typeof require !== 'undefined' && require.main === module) {
  demonstratePCA();
}

// Export for use in other modules
if (typeof module !== 'undefined' && module.exports) {
  module.exports = { PCA, generatePCData };
}