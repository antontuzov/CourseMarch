// Statistical Analysis for AI/ML - JavaScript Examples
// Week 3: Probability & Statistics

class Statistics {
  // Calculate mean (average)
  static mean(data) {
    if (data.length === 0) return 0;
    return data.reduce((sum, value) => sum + value, 0) / data.length;
  }

  // Calculate median
  static median(data) {
    if (data.length === 0) return 0;
    
    const sorted = [...data].sort((a, b) => a - b);
    const mid = Math.floor(sorted.length / 2);
    
    if (sorted.length % 2 === 0) {
      return (sorted[mid - 1] + sorted[mid]) / 2;
    } else {
      return sorted[mid];
    }
  }

  // Calculate mode
  static mode(data) {
    if (data.length === 0) return null;
    
    const frequency = {};
    let maxFreq = 0;
    let modeValue = null;
    
    for (const value of data) {
      frequency[value] = (frequency[value] || 0) + 1;
      if (frequency[value] > maxFreq) {
        maxFreq = frequency[value];
        modeValue = value;
      }
    }
    
    return modeValue;
  }

  // Calculate variance
  static variance(data) {
    if (data.length <= 1) return 0;
    
    const mean = this.mean(data);
    const squaredDiffs = data.map(value => Math.pow(value - mean, 2));
    return this.mean(squaredDiffs);
  }

  // Calculate standard deviation
  static standardDeviation(data) {
    return Math.sqrt(this.variance(data));
  }

  // Calculate covariance between two datasets
  static covariance(data1, data2) {
    if (data1.length !== data2.length || data1.length === 0) return 0;
    
    const mean1 = this.mean(data1);
    const mean2 = this.mean(data2);
    const products = data1.map((val1, i) => (val1 - mean1) * (data2[i] - mean2));
    
    return this.mean(products);
  }

  // Calculate correlation coefficient
  static correlation(data1, data2) {
    if (data1.length !== data2.length || data1.length === 0) return 0;
    
    const cov = this.covariance(data1, data2);
    const stdDev1 = this.standardDeviation(data1);
    const stdDev2 = this.standardDeviation(data2);
    
    if (stdDev1 === 0 || stdDev2 === 0) return 0;
    
    return cov / (stdDev1 * stdDev2);
  }

  // Calculate percentile
  static percentile(data, p) {
    if (data.length === 0) return 0;
    
    const sorted = [...data].sort((a, b) => a - b);
    const index = (p / 100) * (sorted.length - 1);
    const lower = Math.floor(index);
    const upper = Math.ceil(index);
    
    if (lower === upper) {
      return sorted[lower];
    }
    
    return sorted[lower] * (upper - index) + sorted[upper] * (index - lower);
  }

  // Generate random sample from data
  static sample(data, size) {
    if (size >= data.length) return [...data];
    
    const sample = [];
    const dataCopy = [...data];
    
    for (let i = 0; i < size; i++) {
      const randomIndex = Math.floor(Math.random() * dataCopy.length);
      sample.push(dataCopy.splice(randomIndex, 1)[0]);
    }
    
    return sample;
  }
}

class StatisticalTests {
  // Z-test for single sample mean
  static zTest(sampleMean, populationMean, populationStdDev, sampleSize) {
    const standardError = populationStdDev / Math.sqrt(sampleSize);
    const zScore = (sampleMean - populationMean) / standardError;
    return zScore;
  }

  // T-test for single sample mean (when population std dev is unknown)
  static tTest(sampleMean, populationMean, sampleStdDev, sampleSize) {
    const standardError = sampleStdDev / Math.sqrt(sampleSize);
    const tScore = (sampleMean - populationMean) / standardError;
    return tScore;
  }

  // Chi-square test for independence (simplified version)
  static chiSquareTest(observed, expected) {
    if (observed.length !== expected.length) {
      throw new Error("Observed and expected arrays must have the same length");
    }
    
    let chiSquare = 0;
    for (let i = 0; i < observed.length; i++) {
      const diff = observed[i] - expected[i];
      chiSquare += (diff * diff) / expected[i];
    }
    
    return chiSquare;
  }

  // Calculate p-value from z-score (approximation)
  static pValueFromZScore(zScore) {
    // Approximation using the error function
    const erf = (x) => {
      // Save the sign of x
      const sign = x < 0 ? -1 : 1;
      x = Math.abs(x);
      
      // Constants
      const a1 =  0.254829592;
      const a2 = -0.284496736;
      const a3 =  1.421413741;
      const a4 = -1.453152027;
      const a5 =  1.061405429;
      const p  =  0.3275911;
      
      // A&S formula 7.1.26
      const t = 1.0 / (1.0 + p * x);
      const y = 1.0 - (((((a5 * t + a4) * t) + a3) * t + a2) * t + a1) * t * Math.exp(-x * x);
      
      return sign * y;
    };
    
    // Two-tailed test
    return 2 * (1 - Math.abs(erf(zScore / Math.sqrt(2))) / 2);
  }
}

class HypothesisTesting {
  // One-sample z-test
  static oneSampleZTest(data, hypothesizedMean, populationStdDev, alpha = 0.05) {
    const sampleMean = Statistics.mean(data);
    const sampleSize = data.length;
    const zScore = StatisticalTests.zTest(sampleMean, hypothesizedMean, populationStdDev, sampleSize);
    const pValue = StatisticalTests.pValueFromZScore(Math.abs(zScore));
    
    const result = {
      sampleMean: sampleMean,
      zScore: zScore,
      pValue: pValue,
      rejectNull: pValue < alpha,
      alpha: alpha
    };
    
    console.log("One-Sample Z-Test Results:");
    console.log(`Sample mean: ${sampleMean.toFixed(5)}`);
    console.log(`Hypothesized mean: ${hypothesizedMean}`);
    console.log(`Z-score: ${zScore.toFixed(5)}`);
    console.log(`P-value: ${pValue.toFixed(5)}`);
    console.log(`Significance level (α): ${alpha}`);
    console.log(`Reject null hypothesis: ${result.rejectNull ? "Yes" : "No"}`);
    
    return result;
  }

  // One-sample t-test
  static oneSampleTTest(data, hypothesizedMean, alpha = 0.05) {
    const sampleMean = Statistics.mean(data);
    const sampleStdDev = Statistics.standardDeviation(data);
    const sampleSize = data.length;
    const tScore = StatisticalTests.tTest(sampleMean, hypothesizedMean, sampleStdDev, sampleSize);
    
    // Approximate degrees of freedom for p-value calculation
    const df = sampleSize - 1;
    
    // Simplified p-value approximation for t-test
    // For more accurate results, a t-distribution table or more complex calculation would be needed
    const pValue = StatisticalTests.pValueFromZScore(Math.abs(tScore));
    
    const result = {
      sampleMean: sampleMean,
      sampleStdDev: sampleStdDev,
      tScore: tScore,
      pValue: pValue,
      rejectNull: pValue < alpha,
      alpha: alpha,
      degreesOfFreedom: df
    };
    
    console.log("One-Sample T-Test Results:");
    console.log(`Sample mean: ${sampleMean.toFixed(5)}`);
    console.log(`Sample std dev: ${sampleStdDev.toFixed(5)}`);
    console.log(`Hypothesized mean: ${hypothesizedMean}`);
    console.log(`T-score: ${tScore.toFixed(5)}`);
    console.log(`Degrees of freedom: ${df}`);
    console.log(`P-value: ${pValue.toFixed(5)}`);
    console.log(`Significance level (α): ${alpha}`);
    console.log(`Reject null hypothesis: ${result.rejectNull ? "Yes" : "No"}`);
    
    return result;
  }
}

// Generate sample data for testing
function generateSampleData(mean = 0, stdDev = 1, size = 100) {
  const data = [];
  for (let i = 0; i < size; i++) {
    // Box-Muller transform for normal distribution
    let u = 0, v = 0;
    while (u === 0) u = Math.random();
    while (v === 0) v = Math.random();
    
    const z = Math.sqrt(-2 * Math.log(u)) * Math.cos(2 * Math.PI * v);
    data.push(mean + stdDev * z);
  }
  return data;
}

// Demonstration of statistical analysis
function demonstrateStatistics() {
  console.log("Statistical Analysis for AI/ML - JavaScript Examples");
  console.log("===============================================");

  // Generate sample data
  const data1 = generateSampleData(5, 2, 100);
  const data2 = generateSampleData(7, 2.5, 100);
  
  console.log("\n1. Descriptive Statistics:");
  console.log(`Dataset 1 (mean=5, stdDev=2):`);
  console.log(`  Mean: ${Statistics.mean(data1).toFixed(5)}`);
  console.log(`  Median: ${Statistics.median(data1).toFixed(5)}`);
  console.log(`  Standard Deviation: ${Statistics.standardDeviation(data1).toFixed(5)}`);
  
  console.log(`\nDataset 2 (mean=7, stdDev=2.5):`);
  console.log(`  Mean: ${Statistics.mean(data2).toFixed(5)}`);
  console.log(`  Median: ${Statistics.median(data2).toFixed(5)}`);
  console.log(`  Standard Deviation: ${Statistics.standardDeviation(data2).toFixed(5)}`);

  // Correlation
  console.log("\n2. Correlation Analysis:");
  const correlation = Statistics.correlation(data1, data2);
  console.log(`Correlation between datasets: ${correlation.toFixed(5)}`);

  // Percentiles
  console.log("\n3. Percentiles:");
  const percentiles = [25, 50, 75, 90, 95];
  percentiles.forEach(p => {
    console.log(`  ${p}th percentile of dataset 1: ${Statistics.percentile(data1, p).toFixed(5)}`);
  });

  // Hypothesis testing
  console.log("\n4. Hypothesis Testing:");
  
  // One-sample Z-test
  console.log("\nOne-Sample Z-Test:");
  HypothesisTesting.oneSampleZTest(data1, 5, 2, 0.05);
  
  // One-sample T-test
  console.log("\nOne-Sample T-Test:");
  HypothesisTesting.oneSampleTTest(data1, 5, 0.05);

  // Chi-square test example
  console.log("\n5. Chi-Square Test:");
  const observed = [15, 25, 40, 20]; // Observed frequencies
  const expected = [25, 25, 25, 25]; // Expected frequencies
  const chiSquare = StatisticalTests.chiSquareTest(observed, expected);
  console.log(`Observed frequencies: [${observed.join(', ')}]`);
  console.log(`Expected frequencies: [${expected.join(', ')}]`);
  console.log(`Chi-square statistic: ${chiSquare.toFixed(5)}`);
}

// Run demonstrations if this file is executed directly
if (typeof require !== 'undefined' && require.main === module) {
  demonstrateStatistics();
}

// Export for use in other modules
if (typeof module !== 'undefined' && module.exports) {
  module.exports = { Statistics, StatisticalTests, HypothesisTesting, generateSampleData };
}