"""
Calculus for Machine Learning - Python Examples
Week 2: Calculus for Machine Learning
"""

import numpy as np
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D


class CalculusPython:
    """Calculus examples in Python"""
    
    @staticmethod
    def derivative_numerical(func, x, h=1e-5):
        """Numerical derivative using central difference method"""
        return (func(x + h) - func(x - h)) / (2 * h)
    
    @staticmethod
    def partial_derivative_x(func, x, y, h=1e-5):
        """Partial derivative with respect to x"""
        return (func(x + h, y) - func(x - h, y)) / (2 * h)
    
    @staticmethod
    def partial_derivative_y(func, x, y, h=1e-5):
        """Partial derivative with respect to y"""
        return (func(x, y + h) - func(x, y - h)) / (2 * h)
    
    @staticmethod
    def gradient(func, x, y, h=1e-5):
        """Gradient of a function of two variables"""
        dx = CalculusPython.partial_derivative_x(func, x, y, h)
        dy = CalculusPython.partial_derivative_y(func, x, y, h)
        return np.array([dx, dy])
    
    @staticmethod
    def hessian(func, x, y, h=1e-5):
        """Hessian matrix (second order partial derivatives)"""
        # Second partial derivatives
        fxx = (func(x + h, y) - 2 * func(x, y) + func(x - h, y)) / (h * h)
        fyy = (func(x, y + h) - 2 * func(x, y) + func(x, y - h)) / (h * h)
        fxy = (func(x + h, y + h) - func(x + h, y - h) - func(x - h, y + h) + func(x - h, y - h)) / (4 * h * h)
        
        return np.array([[fxx, fxy], [fxy, fyy]])  # By Clairaut's theorem, fxy = fyx
    
    @staticmethod
    def integrate_trapezoidal(func, a, b, n=1000):
        """Numerical integration using trapezoidal rule"""
        h = (b - a) / n
        x = np.linspace(a, b, n+1)
        y = func(x)
        return h * (0.5 * y[0] + np.sum(y[1:-1]) + 0.5 * y[-1])


# Example functions for demonstration
class ExampleFunctions:
    @staticmethod
    def quadratic(x):
        """Simple quadratic function: f(x) = x^2"""
        return x * x
    
    @staticmethod
    def quadratic_derivative(x):
        """Derivative of quadratic function: f'(x) = 2x"""
        return 2 * x
    
    @staticmethod
    def sum_of_squares(x, y):
        """Multivariable function: f(x, y) = x^2 + y^2"""
        return x * x + y * y
    
    @staticmethod
    def complex_function(x, y):
        """Multivariable function: f(x, y) = x^2 * y + sin(y)"""
        return x * x * y + np.sin(y)


def visualize_function():
    """Visualize a 2D function and its gradient"""
    # Create a grid of points
    x = np.linspace(-3, 3, 20)
    y = np.linspace(-3, 3, 20)
    X, Y = np.meshgrid(x, y)
    
    # Evaluate function on the grid
    Z = ExampleFunctions.sum_of_squares(X, Y)
    
    # Calculate gradient vectors
    grad_x = np.zeros_like(X)
    grad_y = np.zeros_like(Y)
    
    for i in range(X.shape[0]):  # type: ignore
        for j in range(X.shape[1]):  # type: ignore
            grad = CalculusPython.gradient(ExampleFunctions.sum_of_squares, X[i, j], Y[i, j])
            grad_x[i, j] = grad[0]
            grad_y[i, j] = grad[1]
    
    # Plot
    fig = plt.figure(figsize=(12, 5))
    
    # Contour plot with gradient vectors
    ax1 = fig.add_subplot(121)
    contour = ax1.contour(X, Y, Z, levels=20)
    ax1.clabel(contour, inline=True, fontsize=8)
    ax1.quiver(X[::2, ::2], Y[::2, ::2], grad_x[::2, ::2], grad_y[::2, ::2], 
               color='red', scale=50, width=0.002)
    ax1.set_title('Function Contours with Gradient Vectors')
    ax1.set_xlabel('x')
    ax1.set_ylabel('y')
    ax1.grid(True)
    
    # 3D surface plot
    ax2 = fig.add_subplot(122, projection='3d')  # type: ignore
    surf = ax2.plot_surface(X, Y, Z, cmap='viridis', alpha=0.8)  # type: ignore
    ax2.set_title('3D Surface Plot')
    ax2.set_xlabel('x')
    ax2.set_ylabel('y')
    ax2.set_zlabel('f(x,y)')  # type: ignore
    fig.colorbar(surf, ax=ax2, shrink=0.5)
    
    plt.tight_layout()
    plt.show()


def demonstrate_calculus():
    """Demonstrate calculus operations"""
    print("Calculus for Machine Learning - Python Examples")
    print("=" * 50)
    
    # Derivative examples
    print("\n1. Derivative Examples:")
    x = 3
    numerical_derivative = CalculusPython.derivative_numerical(ExampleFunctions.quadratic, x)
    analytical_derivative = ExampleFunctions.quadratic_derivative(x)
    
    print(f"f(x) = x^2 at x = {x}")
    print(f"Numerical derivative: {numerical_derivative:.5f}")
    print(f"Analytical derivative: {analytical_derivative}")
    print(f"Error: {abs(numerical_derivative - analytical_derivative):.5f}")
    
    # Partial derivative examples
    print("\n2. Partial Derivative Examples:")
    x1, y1 = 2, 3
    grad = CalculusPython.gradient(ExampleFunctions.sum_of_squares, x1, y1)
    
    print(f"f(x, y) = x^2 + y^2 at (x, y) = ({x1}, {y1})")
    print(f"∂f/∂x = {grad[0]:.5f}")
    print(f"∂f/∂y = {grad[1]:.5f}")
    print(f"Gradient = (∂f/∂x, ∂f/∂y) = ({grad[0]:.5f}, {grad[1]:.5f})")
    
    # Hessian matrix examples
    print("\n3. Hessian Matrix Examples:")
    hessian = CalculusPython.hessian(ExampleFunctions.sum_of_squares, x1, y1)
    
    print(f"f(x, y) = x^2 + y^2 at (x, y) = ({x1}, {y1})")
    print(f"∂²f/∂x² = {hessian[0, 0]:.5f}")
    print(f"∂²f/∂y² = {hessian[1, 1]:.5f}")
    print(f"∂²f/∂x∂y = {hessian[0, 1]:.5f}")
    print("Hessian matrix:")
    print(hessian)
    
    # Integration examples
    print("\n4. Integration Examples:")
    integral = CalculusPython.integrate_trapezoidal(ExampleFunctions.quadratic, 0, 2)
    analytical_result = 8/3
    print(f"∫(x^2) from 0 to 2 = {integral:.5f}")
    print(f"Analytical result = {analytical_result} = {analytical_result:.5f}")
    print(f"Error: {abs(integral - analytical_result):.5f}")


if __name__ == "__main__":
    demonstrate_calculus()
    # Uncomment the line below to show visualization (requires matplotlib)
    # visualize_function()