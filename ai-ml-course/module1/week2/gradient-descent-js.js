// Gradient Descent Implementation for Machine Learning
// Week 2: Calculus for Machine Learning

class GradientDescent {
  // Standard gradient descent
  static standard(func, gradientFunc, initialPoint, learningRate = 0.01, maxIterations = 1000, tolerance = 1e-6) {
    let point = [...initialPoint];  // Copy initial point
    let history = [{ point: [...point], value: func(...point) }];
    
    for (let i = 0; i < maxIterations; i++) {
      // Calculate gradient
      const gradient = gradientFunc(...point);
      
      // Update point
      const newPoint = point.map((val, idx) => val - learningRate * gradient[idx]);
      
      // Check for convergence
      const diff = Math.sqrt(
        point.reduce((sum, val, idx) => sum + Math.pow(val - newPoint[idx], 2), 0)
      );
      
      if (diff < tolerance) {
        console.log(`Converged after ${i + 1} iterations`);
        break;
      }
      
      point = newPoint;
      
      // Store history for visualization
      history.push({ point: [...point], value: func(...point) });
    }
    
    return { point, history };
  }

  // Stochastic gradient descent (simplified version for demonstration)
  static stochastic(func, gradientFunc, data, initialParams, learningRate = 0.01, epochs = 100) {
    let params = [...initialParams];
    let history = [{ params: [...params], loss: 0 }];
    
    for (let epoch = 0; epoch < epochs; epoch++) {
      let totalLoss = 0;
      
      // Shuffle data for each epoch
      const shuffledData = [...data].sort(() => Math.random() - 0.5);
      
      for (const sample of shuffledData) {
        // Calculate gradient for this sample
        const gradient = gradientFunc(params, sample);
        
        // Update parameters
        params = params.map((param, idx) => param - learningRate * gradient[idx]);
        
        // Calculate loss for this sample
        totalLoss += func(params, sample);
      }
      
      // Average loss for this epoch
      const avgLoss = totalLoss / data.length;
      history.push({ params: [...params], loss: avgLoss });
      
      // Decay learning rate
      learningRate *= 0.99;
    }
    
    return { params, history };
  }

  // Mini-batch gradient descent
  static miniBatch(func, gradientFunc, data, initialParams, batchSize = 32, learningRate = 0.01, epochs = 100) {
    let params = [...initialParams];
    let history = [{ params: [...params], loss: 0 }];
    
    for (let epoch = 0; epoch < epochs; epoch++) {
      let totalLoss = 0;
      
      // Shuffle data for each epoch
      const shuffledData = [...data].sort(() => Math.random() - 0.5);
      
      // Process in batches
      for (let i = 0; i < shuffledData.length; i += batchSize) {
        const batch = shuffledData.slice(i, i + batchSize);
        let batchGradient = new Array(params.length).fill(0);
        let batchLoss = 0;
        
        // Calculate average gradient for this batch
        for (const sample of batch) {
          const gradient = gradientFunc(params, sample);
          batchGradient = batchGradient.map((val, idx) => val + gradient[idx]);
          batchLoss += func(params, sample);
        }
        
        // Average the gradients and loss
        batchGradient = batchGradient.map(val => val / batch.length);
        batchLoss /= batch.length;
        
        // Update parameters
        params = params.map((param, idx) => param - learningRate * batchGradient[idx]);
        totalLoss += batchLoss;
      }
      
      // Average loss for this epoch
      const avgLoss = totalLoss / Math.ceil(data.length / batchSize);
      history.push({ params: [...params], loss: avgLoss });
    }
    
    return { params, history };
  }
}

// Example functions for optimization
class OptimizationExamples {
  // Simple quadratic function: f(x, y) = (x-3)^2 + (y-4)^2
  // Minimum at (3, 4)
  static quadraticFunction(x, y) {
    return Math.pow(x - 3, 2) + Math.pow(y - 4, 2);
  }

  // Gradient of quadratic function: ∇f = [2(x-3), 2(y-4)]
  static quadraticGradient(x, y) {
    return [2 * (x - 3), 2 * (y - 4)];
  }

  // Rosenbrock function: f(x, y) = (a-x)^2 + b(y-x^2)^2
  // Commonly used to test optimization algorithms
  static rosenbrockFunction(x, y, a = 1, b = 100) {
    return Math.pow(a - x, 2) + b * Math.pow(y - x * x, 2);
  }

  // Gradient of Rosenbrock function
  static rosenbrockGradient(x, y, a = 1, b = 100) {
    const dx = -2 * (a - x) - 4 * b * x * (y - x * x);
    const dy = 2 * b * (y - x * x);
    return [dx, dy];
  }

  // Linear regression cost function
  static linearRegressionCost(params, sample) {
    const [m, b] = params;  // slope and intercept
    const { x, y } = sample;
    const predicted = m * x + b;
    return Math.pow(predicted - y, 2);
  }

  // Gradient of linear regression cost function
  static linearRegressionGradient(params, sample) {
    const [m, b] = params;
    const { x, y } = sample;
    const predicted = m * x + b;
    const error = predicted - y;
    return [2 * error * x, 2 * error];  // [dJ/dm, dJ/db]
  }
}

// Generate synthetic data for linear regression
function generateLinearData(slope, intercept, noiseLevel = 0.5, count = 100) {
  return Array.from({ length: count }, () => {
    const x = Math.random() * 10;
    const noise = (Math.random() - 0.5) * noiseLevel;
    const y = slope * x + intercept + noise;
    return { x, y };
  });
}

// Demonstration of gradient descent
function demonstrateGradientDescent() {
  console.log("Gradient Descent Algorithms - JavaScript Examples");
  console.log("==============================================");

  // Example 1: Minimize simple quadratic function
  console.log("\n1. Minimizing Quadratic Function: f(x, y) = (x-3)^2 + (y-4)^2");
  const initialPoint1 = [0, 0];
  const result1 = GradientDescent.standard(
    OptimizationExamples.quadraticFunction,
    OptimizationExamples.quadraticGradient,
    initialPoint1,
    0.1,  // learning rate
    1000, // max iterations
    1e-6  // tolerance
  );
  
  console.log(`Initial point: [${initialPoint1}]`);
  console.log(`Final point: [${result1.point.map(p => p.toFixed(5)).join(', ')}]`);
  console.log(`Function value: ${OptimizationExamples.quadraticFunction(...result1.point).toFixed(5)}`);
  console.log(`Expected minimum: [3, 4]`);

  // Example 2: Minimize Rosenbrock function
  console.log("\n2. Minimizing Rosenbrock Function");
  const initialPoint2 = [-1, 1];
  const result2 = GradientDescent.standard(
    OptimizationExamples.rosenbrockFunction,
    OptimizationExamples.rosenbrockGradient,
    initialPoint2,
    0.001, // smaller learning rate for this challenging function
    10000, // more iterations
    1e-6
  );
  
  console.log(`Initial point: [${initialPoint2}]`);
  console.log(`Final point: [${result2.point.map(p => p.toFixed(5)).join(', ')}]`);
  console.log(`Function value: ${OptimizationExamples.rosenbrockFunction(...result2.point).toFixed(5)}`);
  console.log(`Expected minimum: [1, 1]`);

  // Example 3: Linear regression with SGD
  console.log("\n3. Linear Regression with Stochastic Gradient Descent");
  const trueSlope = 2.5;
  const trueIntercept = 1.0;
  const trainingData = generateLinearData(trueSlope, trueIntercept, 0.5, 100);
  
  console.log(`True parameters: slope=${trueSlope}, intercept=${trueIntercept}`);
  
  const initialParams = [0, 0];  // [slope, intercept]
  const sgdResult = GradientDescent.stochastic(
    OptimizationExamples.linearRegressionCost,
    OptimizationExamples.linearRegressionGradient,
    trainingData,
    initialParams,
    0.01, // learning rate
    100   // epochs
  );
  
  console.log(`Initial parameters: [${initialParams}]`);
  console.log(`Final parameters: [${sgdResult.params.map(p => p.toFixed(5)).join(', ')}]`);
  
  // Example 4: Linear regression with Mini-batch GD
  console.log("\n4. Linear Regression with Mini-batch Gradient Descent");
  const mbResult = GradientDescent.miniBatch(
    OptimizationExamples.linearRegressionCost,
    OptimizationExamples.linearRegressionGradient,
    trainingData,
    initialParams,
    32,    // batch size
    0.01,  // learning rate
    100    // epochs
  );
  
  console.log(`Initial parameters: [${initialParams}]`);
  console.log(`Final parameters: [${mbResult.params.map(p => p.toFixed(5)).join(', ')}]`);
}

// Run demonstrations if this file is executed directly
if (typeof require !== 'undefined' && require.main === module) {
  demonstrateGradientDescent();
}

// Export for use in other modules
if (typeof module !== 'undefined' && module.exports) {
  module.exports = { GradientDescent, OptimizationExamples, generateLinearData };
}