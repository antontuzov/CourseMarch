// Calculus for Machine Learning - JavaScript Examples
// Week 2: Calculus for Machine Learning

class Calculus {
  // Numerical derivative using central difference method
  static derivative(func, x, h = 1e-5) {
    return (func(x + h) - func(x - h)) / (2 * h);
  }

  // Partial derivative with respect to x
  static partialDerivativeX(func, x, y, h = 1e-5) {
    return (func(x + h, y) - func(x - h, y)) / (2 * h);
  }

  // Partial derivative with respect to y
  static partialDerivativeY(func, x, y, h = 1e-5) {
    return (func(x, y + h) - func(x, y - h)) / (2 * h);
  }

  // Gradient of a function of two variables
  static gradient(func, x, y, h = 1e-5) {
    const dx = this.partialDerivativeX(func, x, y, h);
    const dy = this.partialDerivativeY(func, x, y, h);
    return { dx, dy };
  }

  // Hessian matrix (second order partial derivatives)
  static hessian(func, x, y, h = 1e-5) {
    // Second partial derivatives
    const fxx = (func(x + h, y) - 2 * func(x, y) + func(x - h, y)) / (h * h);
    const fyy = (func(x, y + h) - 2 * func(x, y) + func(x, y - h)) / (h * h);
    const fxy = (func(x + h, y + h) - func(x + h, y - h) - func(x - h, y + h) + func(x - h, y - h)) / (4 * h * h);
    
    return {
      fxx: fxx,
      fyy: fyy,
      fxy: fxy,
      fyx: fxy  // By Clairaut's theorem, fxy = fyx
    };
  }

  // Chain rule implementation for composite functions
  static chainRule(outerDerivative, innerDerivative, innerValue) {
    return outerDerivative(innerValue) * innerDerivative;
  }

  // Numerical integration using trapezoidal rule
  static integrate(func, a, b, n = 1000) {
    const h = (b - a) / n;
    let sum = 0.5 * (func(a) + func(b));
    
    for (let i = 1; i < n; i++) {
      sum += func(a + i * h);
    }
    
    return sum * h;
  }
}

// Example functions for demonstration
class ExampleFunctions {
  // Simple quadratic function: f(x) = x^2
  static quadratic(x) {
    return x * x;
  }

  // Derivative of quadratic function: f'(x) = 2x
  static quadraticDerivative(x) {
    return 2 * x;
  }

  // Multivariable function: f(x, y) = x^2 + y^2
  static sumOfSquares(x, y) {
    return x * x + y * y;
  }

  // Multivariable function: f(x, y) = x^2 * y + sin(y)
  static complexFunction(x, y) {
    return x * x * y + Math.sin(y);
  }

  // Composite function: f(g(x)) where g(x) = x^2 and f(u) = sin(u)
  static composite(x) {
    return Math.sin(x * x);  // sin(x^2)
  }

  // Derivative of outer function f(u) = sin(u) is f'(u) = cos(u)
  static outerDerivative(u) {
    return Math.cos(u);
  }

  // Derivative of inner function g(x) = x^2 is g'(x) = 2x
  static innerDerivative(x) {
    return 2 * x;
  }
}

// Demonstration of calculus operations
function demonstrateCalculus() {
  console.log("Calculus for Machine Learning - JavaScript Examples");
  console.log("================================================");

  // Derivative examples
  console.log("\n1. Derivative Examples:");
  const x = 3;
  const numericalDerivative = Calculus.derivative(ExampleFunctions.quadratic, x);
  const analyticalDerivative = ExampleFunctions.quadraticDerivative(x);
  
  console.log(`f(x) = x^2 at x = ${x}`);
  console.log(`Numerical derivative: ${numericalDerivative.toFixed(5)}`);
  console.log(`Analytical derivative: ${analyticalDerivative}`);
  console.log(`Error: ${Math.abs(numericalDerivative - analyticalDerivative).toFixed(5)}`);

  // Partial derivative examples
  console.log("\n2. Partial Derivative Examples:");
  const x1 = 2, y1 = 3;
  const grad = Calculus.gradient(ExampleFunctions.sumOfSquares, x1, y1);
  
  console.log(`f(x, y) = x^2 + y^2 at (x, y) = (${x1}, ${y1})`);
  console.log(`∂f/∂x = ${grad.dx.toFixed(5)}`);
  console.log(`∂f/∂y = ${grad.dy.toFixed(5)}`);
  console.log(`Gradient = (∂f/∂x, ∂f/∂y) = (${grad.dx.toFixed(5)}, ${grad.dy.toFixed(5)})`);

  // Hessian matrix examples
  console.log("\n3. Hessian Matrix Examples:");
  const hessian = Calculus.hessian(ExampleFunctions.sumOfSquares, x1, y1);
  
  console.log(`f(x, y) = x^2 + y^2 at (x, y) = (${x1}, ${y1})`);
  console.log(`∂²f/∂x² = ${hessian.fxx.toFixed(5)}`);
  console.log(`∂²f/∂y² = ${hessian.fyy.toFixed(5)}`);
  console.log(`∂²f/∂x∂y = ${hessian.fxy.toFixed(5)}`);

  // Chain rule examples
  console.log("\n4. Chain Rule Examples:");
  const x2 = 1.5;
  const compositeValue = ExampleFunctions.composite(x2);
  const chainResult = Calculus.chainRule(
    ExampleFunctions.outerDerivative,
    ExampleFunctions.innerDerivative(x2),
    x2 * x2
  );
  
  console.log(`f(g(x)) = sin(x^2) at x = ${x2}`);
  console.log(`f(g(x)) = ${compositeValue.toFixed(5)}`);
  console.log(`df/dx (chain rule) = ${chainResult.toFixed(5)}`);

  // Integration examples
  console.log("\n5. Integration Examples:");
  const integral = Calculus.integrate(ExampleFunctions.quadratic, 0, 2);
  console.log(`∫(x^2) from 0 to 2 = ${integral.toFixed(5)}`);
  console.log(`Analytical result = ${8/3} = ${(8/3).toFixed(5)}`);
}

// Run demonstrations if this file is executed directly
if (typeof require !== 'undefined' && require.main === module) {
  demonstrateCalculus();
}

// Export for use in other modules
if (typeof module !== 'undefined' && module.exports) {
  module.exports = { Calculus, ExampleFunctions };
}