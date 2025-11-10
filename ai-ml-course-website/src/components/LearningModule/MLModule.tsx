import React, { useState, useEffect } from 'react';
import { useParams } from 'react-router-dom';
import LinearAlgebraViz from '../Visualizations/LinearAlgebraViz';
import CalculusViz from '../Visualizations/CalculusViz';
import DualCodeEditor from '../CodeEditor/DualCodeEditor';
import MathRenderer from '../../utils/mathRenderer';
import { courseStructure } from '../../data/courseData';
import useProgressTracking from '../../hooks/useProgressTracking';
import Quiz from '../Assessment/Quiz';

interface MLModuleProps {
  topic?: string;
}

const MLModule: React.FC<MLModuleProps> = ({ topic = "" }) => {
  const { weekNumber } = useParams<{ weekNumber: string }>();
  const week = weekNumber ? parseInt(weekNumber) : 0;
  
  const { 
    markLessonComplete, 
    markLessonIncomplete,
    markExerciseComplete,
    markExerciseIncomplete,
    isLessonCompleted,
    isExerciseCompleted,
    startTracking,
    stopTracking
  } = useProgressTracking();
  
  const [activeTab, setActiveTab] = useState<'theory' | 'visualization' | 'code' | 'exercises' | 'quiz'>('theory');
  const [parameters, setParameters] = useState<Record<string, number>>({
    learningRate: 0.01,
    epochs: 100,
    batchSize: 32
  });

  // Start tracking when component mounts
  useEffect(() => {
    startTracking(`week-${week}`);
    
    // Stop tracking when component unmounts
    return () => {
      stopTracking();
    };
  }, [week]);

  // Track tab changes for time tracking
  useEffect(() => {
    stopTracking();
    startTracking(`week-${week}-${activeTab}`);
  }, [activeTab, week]);

  // Find the current week data from course structure
  const currentWeekData = courseStructure.modules
    .flatMap(module => module.weeks)
    .find(w => w.week === week);

  // Check if current lesson is completed
  const isCurrentLessonCompleted = isLessonCompleted(week);

  // Toggle lesson completion
  const toggleLessonCompletion = () => {
    if (isCurrentLessonCompleted) {
      markLessonIncomplete(week);
    } else {
      markLessonComplete(week);
    }
  };

  // Generate theory content based on actual course data
  const renderTheoryContent = () => {
    if (!currentWeekData) {
      return (
        <div>
          <h3 className="text-lg font-semibold mb-2">{topic} Theory</h3>
          <p className="mb-3">
            This is the theoretical explanation of {topic}. In machine learning, {topic.toLowerCase()} 
            plays a crucial role in model training and optimization.
          </p>
          <p className="mb-3">
            The mathematical foundation of {topic.toLowerCase()} can be expressed as:
          </p>
          <div className="bg-gray-100 p-3 rounded-lg my-3">
            <MathRenderer formula="J(\theta) = \frac{1}{2m} \sum_{i=1}^{m} (h_\theta(x^{(i)}) - y^{(i)})^2" />
          </div>
          <p>
            Understanding {topic} is essential for building robust machine learning models.
          </p>
        </div>
      );
    }

    return (
      <div>
        <h3 className="text-lg font-semibold mb-2">{currentWeekData.title} Theory</h3>
        
        {week === 1 && (
          <div>
            <p className="mb-3">
              Linear algebra is the foundation of machine learning and artificial intelligence. It provides the mathematical framework 
              for representing and manipulating data in high-dimensional spaces. In AI/ML, we often work with vectors and matrices 
              to represent features, weights, and transformations.
            </p>
            
            <h4 className="font-semibold mt-4 mb-2">Vectors and Vector Operations</h4>
            <p className="mb-3">
              A vector is a mathematical object that has both magnitude and direction. In machine learning, vectors are used to 
              represent data points, features, or model parameters. For example, a data point representing a house might be 
              represented as a vector [price, size, bedrooms, bathrooms].
            </p>
            <p className="mb-3">
              Key vector operations include:
            </p>
            <ul className="list-disc pl-5 mb-3">
              <li><strong>Vector Addition:</strong> Adding corresponding elements of two vectors</li>
              <li><strong>Scalar Multiplication:</strong> Multiplying each element of a vector by a scalar</li>
              <li><strong>Dot Product:</strong> Sum of products of corresponding elements, resulting in a scalar</li>
              <li><strong>Magnitude (Norm):</strong> The length of a vector, calculated using the Pythagorean theorem</li>
            </ul>
            
            <h4 className="font-semibold mt-4 mb-2">Matrices and Matrix Operations</h4>
            <p className="mb-3">
              A matrix is a rectangular array of numbers arranged in rows and columns. In machine learning, matrices are used to 
              represent datasets (where each row is a data point and each column is a feature), transformations, and model parameters.
            </p>
            <p className="mb-3">
              Key matrix operations include:
            </p>
            <ul className="list-disc pl-5 mb-3">
              <li><strong>Matrix Addition:</strong> Adding corresponding elements of two matrices</li>
              <li><strong>Matrix Multiplication:</strong> Computing dot products of rows and columns</li>
              <li><strong>Transpose:</strong> Flipping a matrix over its diagonal</li>
              <li><strong>Inverse:</strong> A matrix that, when multiplied by the original, gives the identity matrix</li>
            </ul>
            
            <h4 className="font-semibold mt-4 mb-2">Systems of Linear Equations</h4>
            <p className="mb-3">
              Many machine learning problems can be expressed as systems of linear equations. For example, in linear regression, 
              we want to find weights that minimize the difference between predicted and actual values, which can be expressed 
              as a system of linear equations.
            </p>
            
            <h4 className="font-semibold mt-4 mb-2">Eigenvalues and Eigenvectors</h4>
            <p className="mb-3">
              Eigenvalues and eigenvectors are fundamental concepts in linear algebra that have important applications in 
              machine learning, particularly in dimensionality reduction techniques like Principal Component Analysis (PCA). 
              An eigenvector of a matrix is a non-zero vector that, when multiplied by the matrix, results in a scaled version 
              of itself. The scaling factor is the eigenvalue.
            </p>
            
            <h4 className="font-semibold mt-4 mb-2">Singular Value Decomposition (SVD)</h4>
            <p className="mb-3">
              SVD is a powerful matrix factorization technique that decomposes a matrix into three components. It has numerous 
              applications in machine learning, including data compression, noise reduction, and recommendation systems. SVD is 
              particularly useful for handling sparse matrices and finding low-dimensional representations of high-dimensional data.
            </p>
          </div>
        )}
        
        {week === 2 && (
          <div>
            <p className="mb-3">
              Calculus is essential for understanding how machine learning algorithms work and how they can be optimized. 
              In machine learning, we often need to minimize or maximize functions, which requires calculating derivatives 
              and using optimization techniques.
            </p>
            
            <h4 className="font-semibold mt-4 mb-2">Derivatives and Partial Derivatives</h4>
            <p className="mb-3">
              A derivative measures how a function changes as its input changes. In machine learning, we use derivatives to 
              understand how changing model parameters affects the model's performance. Partial derivatives extend this concept 
              to functions with multiple variables, which is common in machine learning where we have many parameters to optimize.
            </p>
            <p className="mb-3">
              For example, in linear regression, we want to minimize the cost function:
            </p>
            <div className="bg-gray-100 p-3 rounded-lg my-3">
              <MathRenderer formula="J(\theta) = \frac{1}{2m} \sum_{i=1}^{m} (h_\theta(x^{(i)}) - y^{(i)})^2" />
            </div>
            <p className="mb-3">
              To minimize this function, we need to compute its partial derivatives with respect to each parameter θ.
            </p>
            
            <h4 className="font-semibold mt-4 mb-2">Gradient and Gradient Descent</h4>
            <p className="mb-3">
              The gradient is a vector of partial derivatives. It points in the direction of the steepest increase of a function. 
              In machine learning, we use the negative gradient to find the direction of steepest decrease, which helps us minimize 
              our cost function.
            </p>
            <p className="mb-3">
              Gradient descent is an optimization algorithm that iteratively adjusts parameters in the direction opposite to 
              the gradient to minimize the cost function. The algorithm updates parameters using:
            </p>
            <div className="bg-gray-100 p-3 rounded-lg my-3">
              <MathRenderer formula="\theta_j := \theta_j - \alpha \frac{\partial}{\partial \theta_j} J(\theta)" />
            </div>
            <p className="mb-3">
              Where α is the learning rate, which controls the step size of each update.
            </p>
            
            <h4 className="font-semibold mt-4 mb-2">Chain Rule and Backpropagation</h4>
            <p className="mb-3">
              The chain rule is a fundamental concept in calculus that allows us to compute derivatives of composite functions. 
              In neural networks, we use the chain rule to compute gradients through multiple layers, which is the basis of 
              backpropagation.
            </p>
            <p className="mb-3">
              For a composite function f(g(x)), the chain rule states:
            </p>
            <div className="bg-gray-100 p-3 rounded-lg my-3">
              <MathRenderer formula="\frac{df}{dx} = \frac{df}{dg} \cdot \frac{dg}{dx}" />
            </div>
            <p className="mb-3">
              In backpropagation, we use the chain rule to propagate errors backward through the network, computing gradients 
              for each layer's parameters.
            </p>
            
            <h4 className="font-semibold mt-4 mb-2">Integration Basics</h4>
            <p className="mb-3">
              While less commonly used than derivatives in machine learning, integration has applications in probability theory 
              and computing areas under curves. In Bayesian machine learning, integration is used to compute posterior distributions.
            </p>
            
            <h4 className="font-semibold mt-4 mb-2">Multivariable Calculus</h4>
            <p className="mb-3">
              Multivariable calculus extends calculus concepts to functions with multiple variables. In machine learning, we 
              often work with cost functions that depend on many parameters, making multivariable calculus essential for 
              understanding optimization in high-dimensional spaces.
            </p>
          </div>
        )}
        
        {week !== 1 && week !== 2 && (
          <div>
            <p className="mb-3">
              This week covers {currentWeekData.title.toLowerCase()}, which is essential for understanding 
              machine learning concepts and building robust models.
            </p>
            <p className="mb-3">
              Key topics include:
            </p>
            <ul className="list-disc pl-5 mb-3">
              {currentWeekData.topics.map((topic, index) => <li key={index}>{topic}</li>)}
            </ul>
          </div>
        )}
        
        <p>
          Understanding these concepts is crucial for progressing through the course and successfully 
          implementing machine learning algorithms.
        </p>
      </div>
    );
  };

  const theoryContent = renderTheoryContent();

  // Generate exercise data based on actual course examples
  const getExercises = () => {
    if (!currentWeekData) {
      return [
        {
          id: `exercise-${week}-1`,
          title: 'Basic Implementation',
          description: 'Implement the basic algorithm in JavaScript',
          javascript: '// Write your JavaScript implementation here\nfunction algorithm(input) {\n  // Your code here\n  return result;\n}',
          python: '# Write your Python implementation here\ndef algorithm(input):\n    # Your code here\n    return result'
        },
        {
          id: `exercise-${week}-2`,
          title: 'Parameter Tuning',
          description: 'Experiment with different parameter values',
          javascript: '// Try different parameter values\nconst params = {\n  learningRate: 0.01,\n  iterations: 1000\n};',
          python: '# Try different parameter values\nparams = {\n    "learning_rate": 0.01,\n    "iterations": 1000\n}'
        }
      ];
    }

    if (week === 1) {
      return [
        {
          id: `exercise-${week}-1`,
          title: 'Implementation Practice',
          description: 'Implement the core concepts from this week in both JavaScript and Python',
          javascript: `// Week 1: Linear Algebra Implementation
// Vector operations
class Vector {
  constructor(elements) {
    this.elements = elements;
  }

  // Vector addition
  add(vector) {
    if (this.elements.length !== vector.elements.length) {
      throw new Error("Vectors must have the same dimensions for addition");
    }
    const result = this.elements.map((val, i) => val + vector.elements[i]);
    return new Vector(result);
  }

  // Dot product
  dot(vector) {
    if (this.elements.length !== vector.elements.length) {
      throw new Error("Vectors must have the same dimensions for dot product");
    }
    return this.elements.reduce((sum, val, i) => sum + val * vector.elements[i], 0);
  }

  // Magnitude (Euclidean norm)
  magnitude() {
    return Math.sqrt(this.elements.reduce((sum, val) => sum + val * val, 0));
  }
}

// Matrix operations
class Matrix {
  constructor(rows) {
    this.rows = rows;
    this.rowsCount = rows.length;
    this.colsCount = rows[0] ? rows[0].length : 0;
  }

  // Matrix multiplication
  multiplyMatrix(matrix) {
    if (this.colsCount !== matrix.rowsCount) {
      throw new Error("Number of columns in first matrix must equal number of rows in second matrix");
    }
    
    const result = [];
    for (let i = 0; i < this.rowsCount; i++) {
      const row = [];
      for (let j = 0; j < matrix.colsCount; j++) {
        let sum = 0;
        for (let k = 0; k < this.colsCount; k++) {
          sum += this.rows[i][k] * matrix.rows[k][j];
        }
        row.push(sum);
      }
      result.push(row);
    }
    
    return new Matrix(result);
  }
}

// Example usage:
const v1 = new Vector([1, 2, 3]);
const v2 = new Vector([4, 5, 6]);
console.log("Vector addition:", v1.add(v2));
console.log("Dot product:", v1.dot(v2));
console.log("Magnitude of v1:", v1.magnitude());

const m1 = new Matrix([[1, 2], [3, 4]]);
const m2 = new Matrix([[5, 6], [7, 8]]);
console.log("Matrix multiplication:");
console.log(m1.multiplyMatrix(m2));`,
          python: `# Week 1: Linear Algebra with NumPy
import numpy as np

# Vector operations
def vector_operations():
    # Create vectors
    v1 = np.array([1, 2, 3])
    v2 = np.array([4, 5, 6])
    
    print("Vector Operations:")
    print(f"v1 = {v1}")
    print(f"v2 = {v2}")
    
    # Vector addition
    v_add = v1 + v2
    print(f"v1 + v2 = {v_add}")
    
    # Dot product
    v_dot = np.dot(v1, v2)
    print(f"v1 · v2 = {v_dot}")
    
    # Magnitude
    v_mag = np.linalg.norm(v1)
    print(f"|v1| = {v_mag}")
    
    # Normalize
    v_norm = v1 / np.linalg.norm(v1)
    print(f"normalized v1 = {v_norm}")

# Matrix operations
def matrix_operations():
    # Create matrices
    A = np.array([[1, 2], [3, 4]])
    B = np.array([[5, 6], [7, 8]])
    
    print("\\nMatrix Operations:")
    print(f"A = \\n{A}")
    print(f"B = \\n{B}")
    
    # Matrix multiplication
    M_mult = np.dot(A, B)
    print(f"A * B = \\n{M_mult}")

# Example usage:
vector_operations()
matrix_operations()`
        },
        {
          id: `exercise-${week}-2`,
          title: 'Experiment with Examples',
          description: 'Try modifying the parameters and observing the results',
          javascript: `// Week 1: Experiment with Linear Algebra Transformations
const { Vector, Matrix } = require('./linear-algebra-js.js');

// Try different vector values
const vector1 = new Vector([2, 3]);
const vector2 = new Vector([1, 4]);

console.log("Vector 1:", vector1.toString());
console.log("Vector 2:", vector2.toString());
console.log("Dot product:", vector1.dot(vector2));

// Try different transformation matrices
const rotationMatrix = new Matrix([
  [Math.cos(Math.PI/4), -Math.sin(Math.PI/4)],
  [Math.sin(Math.PI/4), Math.cos(Math.PI/4)]
]);

const scalingMatrix = new Matrix([
  [2, 0],
  [0, 3]
]);

console.log("\\nRotation Matrix:");
console.log(rotationMatrix.toString());

console.log("\\nScaling Matrix:");
console.log(scalingMatrix.toString());

// Apply transformations
const vector = new Vector([1, 0]);
console.log("\\nOriginal vector:", vector.toString());

// Apply rotation
const rotated = rotationMatrix.multiplyMatrix(new Matrix([[vector.elements[0]], [vector.elements[1]]]));
console.log("Rotated vector:", \`[\${rotated.rows[0][0].toFixed(2)}, \${rotated.rows[1][0].toFixed(2)}]\`);

// Apply scaling
const scaled = scalingMatrix.multiplyMatrix(new Matrix([[vector.elements[0]], [vector.elements[1]]]));
console.log("Scaled vector:", \`[\${scaled.rows[0][0].toFixed(2)}, \${scaled.rows[1][0].toFixed(2)}]\`);`,
          python: `# Week 1: Experiment with Linear Algebra using NumPy
import numpy as np

# Try different vector values
v1 = np.array([2, 3])
v2 = np.array([1, 4])

print("Vector 1:", v1)
print("Vector 2:", v2)
print("Dot product:", np.dot(v1, v2))

# Try different transformation matrices
theta = np.pi / 4  # 45 degrees
rotation_matrix = np.array([
    [np.cos(theta), -np.sin(theta)],
    [np.sin(theta), np.cos(theta)]
])

scaling_matrix = np.array([
    [2, 0],
    [0, 3]
])

print("\\nRotation Matrix:")
print(rotation_matrix)

print("\\nScaling Matrix:")
print(scaling_matrix)

# Apply transformations
vector = np.array([1, 0])
print("\\nOriginal vector:", vector)

# Apply rotation
rotated = np.dot(rotation_matrix, vector)
print("Rotated vector:", rotated)

# Apply scaling
scaled = np.dot(scaling_matrix, vector)
print("Scaled vector:", scaled)`
        }
      ];
    }

    if (week === 2) {
      return [
        {
          id: `exercise-${week}-1`,
          title: 'Implementation Practice',
          description: 'Implement the core concepts from this week in both JavaScript and Python',
          javascript: `// Week 2: Calculus Implementation - Gradient Descent
class GradientDescent {
  // Standard gradient descent for a single variable function
  static standard(func, derivativeFunc, initialPoint, learningRate = 0.01, maxIterations = 1000, tolerance = 1e-6) {
    let point = initialPoint;
    let history = [{ point: point, value: func(point) }];
    
    for (let i = 0; i < maxIterations; i++) {
      // Calculate gradient (derivative)
      const gradient = derivativeFunc(point);
      
      // Update point
      const newPoint = point - learningRate * gradient;
      
      // Check for convergence
      const diff = Math.abs(newPoint - point);
      
      if (diff < tolerance) {
        console.log(\`Converged after \${i + 1} iterations\`);
        break;
      }
      
      point = newPoint;
      
      // Store history for visualization
      history.push({ point: point, value: func(point) });
    }
    
    return { point, history };
  }

  // Numerical derivative using central difference method
  static numericalDerivative(func, x, h = 1e-5) {
    return (func(x + h) - func(x - h)) / (2 * h);
  }
}

// Example function to minimize: f(x) = (x-3)^2 + 1
function quadraticFunction(x) {
  return Math.pow(x - 3, 2) + 1;
}

// Analytical derivative: f'(x) = 2(x-3)
function quadraticDerivative(x) {
  return 2 * (x - 3);
}

// Example usage:
console.log("Minimizing f(x) = (x-3)^2 + 1 using gradient descent");

const result = GradientDescent.standard(
  quadraticFunction,
  quadraticDerivative,
  0,      // initial point
  0.1,    // learning rate
  1000,   // max iterations
  1e-6    // tolerance
);

console.log(\`Minimum found at x = \${result.point.toFixed(5)}\`);
console.log(\`Function value at minimum: \${quadraticFunction(result.point).toFixed(5)}\`);
console.log("Expected minimum: x = 3, f(3) = 1");`,
          python: `# Week 2: Calculus Implementation - Gradient Descent
import numpy as np
import matplotlib.pyplot as plt

class GradientDescent:
    @staticmethod
    def standard(func, derivative_func, initial_point, learning_rate=0.01, max_iterations=1000, tolerance=1e-6):
        """Standard gradient descent for a single variable function"""
        point = initial_point
        history = [{'point': point, 'value': func(point)}]
        
        for i in range(max_iterations):
            # Calculate gradient (derivative)
            gradient = derivative_func(point)
            
            # Update point
            new_point = point - learning_rate * gradient
            
            # Check for convergence
            diff = abs(new_point - point)
            
            if diff < tolerance:
                print(f"Converged after {i + 1} iterations")
                break
            
            point = new_point
            
            # Store history for visualization
            history.append({'point': point, 'value': func(point)})
        
        return {'point': point, 'history': history}
    
    @staticmethod
    def numerical_derivative(func, x, h=1e-5):
        """Numerical derivative using central difference method"""
        return (func(x + h) - func(x - h)) / (2 * h)

# Example function to minimize: f(x) = (x-3)^2 + 1
def quadratic_function(x):
    return (x - 3)**2 + 1

# Analytical derivative: f'(x) = 2(x-3)
def quadratic_derivative(x):
    return 2 * (x - 3)

# Example usage:
print("Minimizing f(x) = (x-3)^2 + 1 using gradient descent")

result = GradientDescent.standard(
    quadratic_function,
    quadratic_derivative,
    0,      # initial point
    0.1,    # learning rate
    1000,   # max iterations
    1e-6    # tolerance
)

print(f"Minimum found at x = {result['point']:.5f}")
print(f"Function value at minimum: {quadratic_function(result['point']):.5f}")
print("Expected minimum: x = 3, f(3) = 1")`
        },
        {
          id: `exercise-${week}-2`,
          title: 'Experiment with Examples',
          description: 'Try modifying the parameters and observing the results',
          javascript: `// Week 2: Experiment with Gradient Descent Parameters
class GradientDescent {
  static standard(func, derivativeFunc, initialPoint, learningRate = 0.01, maxIterations = 1000, tolerance = 1e-6) {
    let point = initialPoint;
    let history = [{ point: point, value: func(point) }];
    
    for (let i = 0; i < maxIterations; i++) {
      const gradient = derivativeFunc(point);
      const newPoint = point - learningRate * gradient;
      const diff = Math.abs(newPoint - point);
      
      if (diff < tolerance) {
        console.log(\`Converged after \${i + 1} iterations\`);
        break;
      }
      
      point = newPoint;
      history.push({ point: point, value: func(point) });
    }
    
    return { point, history };
  }
}

// Different test functions
function quadraticFunction(x) {
  return Math.pow(x - 3, 2) + 1;
}

function quarticFunction(x) {
  return Math.pow(x - 2, 4) + Math.pow(x - 2, 2) + 1;
}

function derivativeQuartic(x) {
  return 4 * Math.pow(x - 2, 3) + 2 * (x - 2);
}

// Experiment with different learning rates
console.log("Experiment 1: Different Learning Rates for Quadratic Function");
const learningRates = [0.01, 0.1, 0.5, 1.0];
learningRates.forEach(lr => {
  console.log(\`\\nLearning Rate: \${lr}\`);
  const result = GradientDescent.standard(quadraticFunction, (x) => 2 * (x - 3), 0, lr, 1000, 1e-6);
  console.log(\`  Minimum: x = \${result.point.toFixed(5)}, f(x) = \${quadraticFunction(result.point).toFixed(5)}\`);
});

// Experiment with different starting points
console.log("\\nExperiment 2: Different Starting Points");
const startPoints = [-5, 0, 5, 10];
startPoints.forEach(sp => {
  console.log(\`\\nStarting Point: \${sp}\`);
  const result = GradientDescent.standard(quadraticFunction, (x) => 2 * (x - 3), sp, 0.1, 1000, 1e-6);
  console.log(\`  Minimum: x = \${result.point.toFixed(5)}, f(x) = \${quadraticFunction(result.point).toFixed(5)}\`);
});

// Experiment with a more complex function
console.log("\\nExperiment 3: Quartic Function");
const quarticResult = GradientDescent.standard(quarticFunction, derivativeQuartic, 0, 0.01, 10000, 1e-6);
console.log(\`Minimum: x = \${quarticResult.point.toFixed(5)}, f(x) = \${quarticFunction(quarticResult.point).toFixed(5)}\`);`,
          python: `# Week 2: Experiment with Gradient Descent Parameters
import numpy as np

class GradientDescent:
    @staticmethod
    def standard(func, derivative_func, initial_point, learning_rate=0.01, max_iterations=1000, tolerance=1e-6):
        point = initial_point
        history = [{'point': point, 'value': func(point)}]
        
        for i in range(max_iterations):
            gradient = derivative_func(point)
            new_point = point - learning_rate * gradient
            diff = abs(new_point - point)
            
            if diff < tolerance:
                print(f"Converged after {i + 1} iterations")
                break
            
            point = new_point
            history.append({'point': point, 'value': func(point)})
        
        return {'point': point, 'history': history}

# Different test functions
def quadratic_function(x):
    return (x - 3)**2 + 1

def quartic_function(x):
    return (x - 2)**4 + (x - 2)**2 + 1

def derivative_quartic(x):
    return 4 * (x - 2)**3 + 2 * (x - 2)

# Experiment with different learning rates
print("Experiment 1: Different Learning Rates for Quadratic Function")
learning_rates = [0.01, 0.1, 0.5, 1.0]
for lr in learning_rates:
    print(f"\\nLearning Rate: {lr}")
    result = GradientDescent.standard(quadratic_function, lambda x: 2 * (x - 3), 0, lr, 1000, 1e-6)
    print(f"  Minimum: x = {result['point']:.5f}, f(x) = {quadratic_function(result['point']):.5f}")

# Experiment with different starting points
print("\\nExperiment 2: Different Starting Points")
start_points = [-5, 0, 5, 10]
for sp in start_points:
    print(f"\\nStarting Point: {sp}")
    result = GradientDescent.standard(quadratic_function, lambda x: 2 * (x - 3), sp, 0.1, 1000, 1e-6)
    print(f"  Minimum: x = {result['point']:.5f}, f(x) = {quadratic_function(result['point']):.5f}")

# Experiment with a more complex function
print("\\nExperiment 3: Quartic Function")
quartic_result = GradientDescent.standard(quartic_function, derivative_quartic, 0, 0.01, 10000, 1e-6)
print(f"Minimum: x = {quartic_result['point']:.5f}, f(x) = {quartic_function(quartic_result['point']):.5f}")`
        }
      ];
    }

    // Default exercises for other weeks
    return [
      {
        id: `exercise-${week}-1`,
        title: 'Basic Implementation',
        description: 'Implement the basic algorithm in JavaScript',
        javascript: '// Write your JavaScript implementation here\nfunction algorithm(input) {\n  // Your code here\n  return result;\n}',
        python: '# Write your Python implementation here\ndef algorithm(input):\n    # Your code here\n    return result'
      },
      {
        id: `exercise-${week}-2`,
        title: 'Parameter Tuning',
        description: 'Experiment with different parameter values',
        javascript: '// Try different parameter values\nconst params = {\n  learningRate: 0.01,\n  iterations: 1000\n};',
        python: '# Try different parameter values\nparams = {\n    "learning_rate": 0.01,\n    "iterations": 1000\n}'
      }
    ];
  };

  const exercises = getExercises();

  const updateParameter = (param: string, value: number) => {
    setParameters(prev => ({
      ...prev,
      [param]: value
    }));
  };

  return (
    <div className="bg-white rounded-lg shadow-md overflow-hidden">
      <div className="border-b border-gray-200">
        <div className="flex justify-between items-center p-4">
          <div className="flex">
            <button
              className={`px-4 py-2 font-medium text-sm ${
                activeTab === 'theory'
                  ? 'text-blue-600 border-b-2 border-blue-600'
                  : 'text-gray-500 hover:text-gray-700'
              }`}
              onClick={() => setActiveTab('theory')}
            >
              Theory
            </button>
            <button
              className={`px-4 py-2 font-medium text-sm ${
                activeTab === 'visualization'
                  ? 'text-blue-600 border-b-2 border-blue-600'
                  : 'text-gray-500 hover:text-gray-700'
              }`}
              onClick={() => setActiveTab('visualization')}
            >
              Visualization
            </button>
            <button
              className={`px-4 py-2 font-medium text-sm ${
                activeTab === 'code'
                  ? 'text-blue-600 border-b-2 border-blue-600'
                  : 'text-gray-500 hover:text-gray-700'
              }`}
              onClick={() => setActiveTab('code')}
            >
              Code Examples
            </button>
            <button
              className={`px-4 py-2 font-medium text-sm ${
                activeTab === 'exercises'
                  ? 'text-blue-600 border-b-2 border-blue-600'
                  : 'text-gray-500 hover:text-gray-700'
              }`}
              onClick={() => setActiveTab('exercises')}
            >
              Exercises
            </button>
            <button
              className={`px-4 py-2 font-medium text-sm ${
                activeTab === 'quiz'
                  ? 'text-blue-600 border-b-2 border-blue-600'
                  : 'text-gray-500 hover:text-gray-700'
              }`}
              onClick={() => setActiveTab('quiz')}
            >
              Quiz
            </button>
          </div>
          <button
            onClick={toggleLessonCompletion}
            className={`px-4 py-2 rounded-lg font-medium text-sm ${
              isCurrentLessonCompleted
                ? 'bg-green-100 text-green-800 hover:bg-green-200'
                : 'bg-gray-100 text-gray-800 hover:bg-gray-200'
            }`}
          >
            {isCurrentLessonCompleted ? 'Completed ✓' : 'Mark Complete'}
          </button>
        </div>
      </div>

      <div className="p-6">
        {activeTab === 'theory' && (
          <div>
            <h2 className="text-xl font-bold text-gray-800 mb-4">Week {week}: {currentWeekData ? currentWeekData.title : topic}</h2>
            <div dangerouslySetInnerHTML={{ __html: theoryContent }} />
            
            {currentWeekData && (
              <div className="mt-6">
                <h3 className="text-lg font-semibold mb-2">This Week's Files</h3>
                <div className="grid grid-cols-1 md:grid-cols-2 gap-4">
                  <div>
                    <h4 className="font-medium text-gray-700 mb-2">JavaScript Examples:</h4>
                    <ul className="list-disc pl-5 space-y-1">
                      {currentWeekData.examples.javascript.map((example, index) => (
                        <li key={index} className="text-sm text-gray-600">{example}</li>
                      ))}
                    </ul>
                  </div>
                  <div>
                    <h4 className="font-medium text-gray-700 mb-2">Python Examples:</h4>
                    <ul className="list-disc pl-5 space-y-1">
                      {currentWeekData.examples.python.map((example, index) => (
                        <li key={index} className="text-sm text-gray-600">{example}</li>
                      ))}
                    </ul>
                  </div>
                </div>
              </div>
            )}
          </div>
        )}

        {activeTab === 'visualization' && (
          <div>
            <h2 className="text-xl font-bold text-gray-800 mb-4">Interactive Visualization</h2>
            <p className="mb-4 text-gray-600">
              Adjust the parameters below to see how they affect the algorithm:
            </p>
            
            {week === 2 ? (
              <CalculusViz />
            ) : (
              <>
                <div className="grid grid-cols-1 md:grid-cols-3 gap-4 mb-6">
                  <div className="border border-gray-200 rounded-lg p-3">
                    <label className="block text-sm font-medium text-gray-700 mb-1">
                      Learning Rate: {parameters.learningRate}
                    </label>
                    <input
                      type="range"
                      min="0.001"
                      max="0.1"
                      step="0.001"
                      value={parameters.learningRate}
                      onChange={(e) => updateParameter('learningRate', parseFloat(e.target.value))}
                      className="w-full"
                    />
                  </div>
                  
                  <div className="border border-gray-200 rounded-lg p-3">
                    <label className="block text-sm font-medium text-gray-700 mb-1">
                      Epochs: {parameters.epochs}
                    </label>
                    <input
                      type="range"
                      min="10"
                      max="1000"
                      step="10"
                      value={parameters.epochs}
                      onChange={(e) => updateParameter('epochs', parseInt(e.target.value))}
                      className="w-full"
                    />
                  </div>
                  
                  <div className="border border-gray-200 rounded-lg p-3">
                    <label className="block text-sm font-medium text-gray-700 mb-1">
                      Batch Size: {parameters.batchSize}
                    </label>
                    <input
                      type="range"
                      min="1"
                      max="128"
                      step="1"
                      value={parameters.batchSize}
                      onChange={(e) => updateParameter('batchSize', parseInt(e.target.value))}
                      className="w-full"
                    />
                  </div>
                </div>
                
                <LinearAlgebraViz />
              </>
            )}
          </div>
        )}

        {activeTab === 'code' && (
          <div>
            <h2 className="text-xl font-bold text-gray-800 mb-4">Code Examples</h2>
            {currentWeekData ? (
              <div>
                <p className="mb-4 text-gray-600">
                  This week's implementations include the following files:
                </p>
                <div className="grid grid-cols-1 md:grid-cols-2 gap-6">
                  <div>
                    <h3 className="text-lg font-semibold mb-2">JavaScript Implementations</h3>
                    {currentWeekData.examples.javascript.map((example, index) => (
                      <div key={index} className="mb-4">
                        <h4 className="font-medium text-gray-700">{example.split(' - ')[0]}</h4>
                        <p className="text-sm text-gray-600 mb-2">{example.split(' - ')[1] || example}</p>
                        <div className="bg-gray-800 text-green-400 p-3 rounded-lg font-mono text-sm">
                          {/* In a real implementation, we would load the actual code content here */}
                        </div>
                      </div>
                    ))}
                  </div>
                  <div>
                    <h3 className="text-lg font-semibold mb-2">Python Implementations</h3>
                    {currentWeekData.examples.python.map((example, index) => (
                      <div key={index} className="mb-4">
                        <h4 className="font-medium text-gray-700">{example.split(' - ')[0]}</h4>
                        <p className="text-sm text-gray-600 mb-2">{example.split(' - ')[1] || example}</p>
                        <div className="bg-gray-800 text-green-400 p-3 rounded-lg font-mono text-sm">
                          {/* In a real implementation, we would load the actual code content here */}
                        </div>
                      </div>
                    ))}
                  </div>
                </div>
              </div>
            ) : (
              <div>
                <div className="mb-4">
                  <h3 className="text-lg font-semibold mb-2">JavaScript Implementation</h3>
                  <div className="bg-gray-800 text-green-400 p-4 rounded-lg font-mono text-sm whitespace-pre">
                    {`// Linear Regression Example
function linearRegression(X, y) {
  // Implementation details
  return { weights, bias };
}

// Usage
const model = linearRegression(trainingData, labels);`}
                  </div>
                </div>
                
                <div>
                  <h3 className="text-lg font-semibold mb-2">Python Implementation</h3>
                  <div className="bg-gray-800 text-green-400 p-4 rounded-lg font-mono text-sm whitespace-pre">
                    {`# Linear Regression Example
import numpy as np

def linear_regression(X, y):
    # Implementation details
    return weights, bias

# Usage
model = linear_regression(training_data, labels)`}
                  </div>
                </div>
              </div>
            )}
          </div>
        )}

        {activeTab === 'exercises' && (
          <div>
            <h2 className="text-xl font-bold text-gray-800 mb-4">Practice Exercises</h2>
            <div className="space-y-6">
              {exercises.map((exercise) => {
                const isCompleted = isExerciseCompleted(exercise.id);
                return (
                  <div key={exercise.id} className="border border-gray-200 rounded-lg p-4">
                    <div className="flex justify-between items-center mb-4">
                      <h3 className="text-lg font-semibold text-gray-800">{exercise.title}</h3>
                      <button
                        onClick={() => {
                          if (isCompleted) {
                            markExerciseIncomplete(exercise.id);
                          } else {
                            markExerciseComplete(exercise.id);
                          }
                        }}
                        className={`px-3 py-1 rounded text-sm ${
                          isCompleted
                            ? 'bg-green-100 text-green-800'
                            : 'bg-gray-100 text-gray-800'
                        }`}
                      >
                        {isCompleted ? 'Completed ✓' : 'Mark Complete'}
                      </button>
                    </div>
                    <p className="text-gray-600 mb-4">{exercise.description}</p>
                    <DualCodeEditor 
                      javascriptCode={exercise.javascript}
                      pythonCode={exercise.python}
                      exercise={exercise.title}
                    />
                  </div>
                );
              })}
            </div>
          </div>
        )}

        {activeTab === 'quiz' && (
          <Quiz />
        )}
      </div>
    </div>
  );
};

export default MLModule;