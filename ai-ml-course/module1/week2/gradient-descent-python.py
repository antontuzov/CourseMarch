"""
Gradient Descent Implementation for Machine Learning - Python Examples
Week 2: Calculus for Machine Learning
"""

import numpy as np
import torch
import torch.nn as nn
import matplotlib.pyplot as plt


class GradientDescentPython:
    """Gradient descent implementations in Python"""
    
    @staticmethod
    def standard(func, gradient_func, initial_point, learning_rate=0.01, max_iterations=1000, tolerance=1e-6):
        """Standard gradient descent"""
        point = np.array(initial_point, dtype=float)
        history = [{'point': point.copy(), 'value': func(*point)}]
        
        for i in range(max_iterations):
            # Calculate gradient
            gradient = np.array(gradient_func(*point))
            
            # Update point
            new_point = point - learning_rate * gradient
            
            # Check for convergence
            diff = np.linalg.norm(point - new_point)
            
            if diff < tolerance:
                print(f"Converged after {i + 1} iterations")
                break
            
            point = new_point
            
            # Store history for visualization
            history.append({'point': point.copy(), 'value': func(*point)})
        
        return {'point': point, 'history': history}
    
    @staticmethod
    def stochastic(func, gradient_func, data, initial_params, learning_rate=0.01, epochs=100):
        """Stochastic gradient descent"""
        params = np.array(initial_params, dtype=float)
        history = [{'params': params.copy(), 'loss': 0}]
        
        for epoch in range(epochs):
            total_loss = 0
            
            # Shuffle data for each epoch
            shuffled_data = data[np.random.permutation(len(data))]
            
            for sample in shuffled_data:
                # Calculate gradient for this sample
                gradient = np.array(gradient_func(params, sample))
                
                # Update parameters
                params = params - learning_rate * gradient
                
                # Calculate loss for this sample
                total_loss += func(params, sample)
            
            # Average loss for this epoch
            avg_loss = total_loss / len(data)
            history.append({'params': params.copy(), 'loss': avg_loss})
            
            # Decay learning rate
            learning_rate *= 0.99
        
        return {'params': params, 'history': history}


class OptimizationExamples:
    """Example functions for optimization"""
    
    @staticmethod
    def quadratic_function(x, y):
        """Simple quadratic function: f(x, y) = (x-3)^2 + (y-4)^2"""
        return (x - 3)**2 + (y - 4)**2
    
    @staticmethod
    def quadratic_gradient(x, y):
        """Gradient of quadratic function: ∇f = [2(x-3), 2(y-4)]"""
        return [2 * (x - 3), 2 * (y - 4)]
    
    @staticmethod
    def rosenbrock_function(x, y, a=1, b=100):
        """Rosenbrock function: f(x, y) = (a-x)^2 + b(y-x^2)^2"""
        return (a - x)**2 + b * (y - x**2)**2
    
    @staticmethod
    def rosenbrock_gradient(x, y, a=1, b=100):
        """Gradient of Rosenbrock function"""
        dx = -2 * (a - x) - 4 * b * x * (y - x**2)
        dy = 2 * b * (y - x**2)
        return [dx, dy]
    
    @staticmethod
    def linear_regression_cost(params, sample):
        """Linear regression cost function"""
        m, b = params  # slope and intercept
        x, y = sample
        predicted = m * x + b
        return (predicted - y)**2
    
    @staticmethod
    def linear_regression_gradient(params, sample):
        """Gradient of linear regression cost function"""
        m, b = params
        x, y = sample
        predicted = m * x + b
        error = predicted - y
        return [2 * error * x, 2 * error]  # [dJ/dm, dJ/db]


def generate_linear_data(slope, intercept, noise_level=0.5, count=100):
    """Generate synthetic data for linear regression"""
    np.random.seed(42)  # For reproducibility
    x = np.random.uniform(0, 10, count)
    noise = np.random.normal(0, noise_level, count)
    y = slope * x + intercept + noise
    return np.column_stack((x, y))


class PyTorchLinearRegression:
    """Linear regression using PyTorch with automatic differentiation"""
    
    def __init__(self):
        self.model = nn.Linear(1, 1)
        self.loss_fn = nn.MSELoss()
        self.optimizer = None
    
    def fit(self, X, y, learning_rate=0.01, epochs=1000):
        """Fit the model using gradient descent"""
        # Convert to PyTorch tensors
        X_tensor = torch.FloatTensor(X).reshape(-1, 1)
        y_tensor = torch.FloatTensor(y).reshape(-1, 1)
        
        # Initialize optimizer
        self.optimizer = torch.optim.SGD(self.model.parameters(), lr=learning_rate)
        
        # Training loop
        losses = []
        for epoch in range(epochs):
            # Forward pass
            y_pred = self.model(X_tensor)
            loss = self.loss_fn(y_pred, y_tensor)
            
            # Backward pass
            self.optimizer.zero_grad()
            loss.backward()
            self.optimizer.step()
            
            # Record loss
            losses.append(loss.item())
            
            # Print progress
            if epoch % 100 == 0:
                print(f'Epoch {epoch}, Loss: {loss.item():.4f}')
        
        return losses
    
    def predict(self, X):
        """Make predictions"""
        if self.model is None:
            raise ValueError("Model not trained yet")
        
        X_tensor = torch.FloatTensor(X).reshape(-1, 1)
        with torch.no_grad():
            y_pred = self.model(X_tensor)
        return y_pred.numpy().flatten()


def demonstrate_gradient_descent():
    """Demonstrate gradient descent algorithms"""
    print("Gradient Descent Algorithms - Python Examples")
    print("=" * 50)
    
    # Example 1: Minimize simple quadratic function
    print("\n1. Minimizing Quadratic Function: f(x, y) = (x-3)^2 + (y-4)^2")
    initial_point1 = [0, 0]
    result1 = GradientDescentPython.standard(
        OptimizationExamples.quadratic_function,
        OptimizationExamples.quadratic_gradient,
        initial_point1,
        0.1,   # learning rate
        1000,  # max iterations
        1e-6   # tolerance
    )
    
    print(f"Initial point: {initial_point1}")
    print(f"Final point: [{result1['point'][0]:.5f}, {result1['point'][1]:.5f}]")
    print(f"Function value: {OptimizationExamples.quadratic_function(*result1['point']):.5f}")
    print("Expected minimum: [3, 4]")
    
    # Example 2: Minimize Rosenbrock function
    print("\n2. Minimizing Rosenbrock Function")
    initial_point2 = [-1, 1]
    result2 = GradientDescentPython.standard(
        OptimizationExamples.rosenbrock_function,
        OptimizationExamples.rosenbrock_gradient,
        initial_point2,
        0.001,  # smaller learning rate for this challenging function
        10000,  # more iterations
        1e-6
    )
    
    print(f"Initial point: {initial_point2}")
    print(f"Final point: [{result2['point'][0]:.5f}, {result2['point'][1]:.5f}]")
    print(f"Function value: {OptimizationExamples.rosenbrock_function(*result2['point']):.5f}")
    print("Expected minimum: [1, 1]")
    
    # Example 3: Linear regression with SGD
    print("\n3. Linear Regression with Stochastic Gradient Descent")
    true_slope = 2.5
    true_intercept = 1.0
    training_data = generate_linear_data(true_slope, true_intercept, 0.5, 100)
    
    print(f"True parameters: slope={true_slope}, intercept={true_intercept}")
    
    initial_params = [0, 0]  # [slope, intercept]
    sgd_result = GradientDescentPython.stochastic(
        OptimizationExamples.linear_regression_cost,
        OptimizationExamples.linear_regression_gradient,
        training_data,
        initial_params,
        0.01,  # learning rate
        100    # epochs
    )
    
    print(f"Initial parameters: {initial_params}")
    print(f"Final parameters: [{sgd_result['params'][0]:.5f}, {sgd_result['params'][1]:.5f}]")


def demonstrate_pytorch_autograd():
    """Demonstrate automatic differentiation with PyTorch"""
    print("\n4. Automatic Differentiation with PyTorch")
    print("=" * 40)
    
    # Create tensors with gradient tracking
    x = torch.tensor(2.0, requires_grad=True)
    y = torch.tensor(3.0, requires_grad=True)
    
    # Define a function: f(x, y) = x^2 + y^3
    f = x**2 + y**3
    
    # Compute gradients
    f.backward()
    
    print(f"f(x, y) = x^2 + y^3")
    print(f"At x={x.item()}, y={y.item()}:")
    print(f"f = {f.item()}")
    print(f"∂f/∂x = {x.grad.item()}")  # type: ignore
    print(f"∂f/∂y = {y.grad.item()}")  # type: ignore
    
    # Verify analytically: ∂f/∂x = 2x, ∂f/∂y = 3y^2
    print(f"Analytical ∂f/∂x = 2*{x.item()} = {2*x.item()}")
    print(f"Analytical ∂f/∂y = 3*{y.item()}^2 = {3*y.item()**2}")


def demonstrate_pytorch_linear_regression():
    """Demonstrate linear regression with PyTorch"""
    print("\n5. Linear Regression with PyTorch")
    print("=" * 35)
    
    # Generate data
    true_slope = 2.5
    true_intercept = 1.0
    data = generate_linear_data(true_slope, true_intercept, 0.5, 100)
    X = data[:, 0]
    y = data[:, 1]
    
    print(f"True parameters: slope={true_slope}, intercept={true_intercept}")
    
    # Create and train model
    model = PyTorchLinearRegression()
    losses = model.fit(X, y, learning_rate=0.01, epochs=1000)
    
    # Get learned parameters
    with torch.no_grad():
        learned_slope = model.model.weight.item()  # type: ignore
        learned_intercept = model.model.bias.item()  # type: ignore
    
    print(f"Learned parameters: slope={learned_slope:.5f}, intercept={learned_intercept:.5f}")


if __name__ == "__main__":
    demonstrate_gradient_descent()
    demonstrate_pytorch_autograd()
    demonstrate_pytorch_linear_regression()