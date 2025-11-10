import React, { useState, useEffect } from 'react';
import MathRenderer from '../../utils/mathRenderer';

const CalculusViz: React.FC = () => {
  const [visualizationType, setVisualizationType] = useState<'gradient' | 'derivative' | 'optimization'>('gradient');
  const [pointX, setPointX] = useState<number>(2);
  const [learningRate, setLearningRate] = useState<number>(0.1);
  const [iterations, setIterations] = useState<number>(10);
  const [animationSpeed, setAnimationSpeed] = useState<number>(500);
  const [isAnimating, setIsAnimating] = useState<boolean>(false);
  const [currentIteration, setCurrentIteration] = useState<number>(0);
  const [path, setPath] = useState<Array<{x: number, y: number}>>([]);

  // Simple quadratic function: f(x) = (x-3)^2 + 1
  const quadraticFunction = (x: number): number => {
    return Math.pow(x - 3, 2) + 1;
  };

  // Derivative of quadratic function: f'(x) = 2(x-3)
  const quadraticDerivative = (x: number): number => {
    return 2 * (x - 3);
  };

  // Gradient descent implementation
  const gradientDescentStep = (x: number, lr: number): number => {
    const gradient = quadraticDerivative(x);
    return x - lr * gradient;
  };

  // Run gradient descent animation
  useEffect(() => {
    let animationTimer: NodeJS.Timeout;
    
    if (isAnimating && currentIteration < iterations) {
      animationTimer = setTimeout(() => {
        const newX = gradientDescentStep(path[path.length - 1].x, learningRate);
        const newY = quadraticFunction(newX);
        
        setPath(prev => [...prev, {x: newX, y: newY}]);
        setCurrentIteration(prev => prev + 1);
      }, animationSpeed);
    } else if (isAnimating && currentIteration >= iterations) {
      setIsAnimating(false);
    }
    
    return () => {
      if (animationTimer) clearTimeout(animationTimer);
    };
  }, [isAnimating, currentIteration, path, learningRate, iterations, animationSpeed]);

  const startAnimation = () => {
    setPath([{x: pointX, y: quadraticFunction(pointX)}]);
    setCurrentIteration(0);
    setIsAnimating(true);
  };

  const resetAnimation = () => {
    setIsAnimating(false);
    setPath([{x: pointX, y: quadraticFunction(pointX)}]);
    setCurrentIteration(0);
  };

  const getCurrentPoint = () => {
    return path.length > 0 ? path[path.length - 1] : {x: pointX, y: quadraticFunction(pointX)};
  };

  return (
    <div className="bg-white rounded-lg shadow-md p-6">
      <h2 className="text-xl font-bold text-gray-800 mb-4">Calculus Visualization</h2>
      
      {/* Visualization Type Selector */}
      <div className="flex space-x-4 mb-6">
        <button
          className={`px-4 py-2 rounded-lg ${visualizationType === 'gradient' ? 'bg-blue-600 text-white' : 'bg-gray-200 text-gray-700'}`}
          onClick={() => setVisualizationType('gradient')}
        >
          Gradient Descent
        </button>
        <button
          className={`px-4 py-2 rounded-lg ${visualizationType === 'derivative' ? 'bg-blue-600 text-white' : 'bg-gray-200 text-gray-700'}`}
          onClick={() => setVisualizationType('derivative')}
        >
          Derivatives
        </button>
        <button
          className={`px-4 py-2 rounded-lg ${visualizationType === 'optimization' ? 'bg-blue-600 text-white' : 'bg-gray-200 text-gray-700'}`}
          onClick={() => setVisualizationType('optimization')}
        >
          Function Optimization
        </button>
      </div>

      {visualizationType === 'gradient' && (
        <div>
          <div className="grid grid-cols-1 md:grid-cols-2 gap-6 mb-6">
            {/* Parameters */}
            <div className="border border-gray-200 rounded-lg p-4">
              <h3 className="font-semibold text-gray-700 mb-3">Gradient Descent Parameters</h3>
              
              <div className="space-y-4">
                <div>
                  <label className="block text-sm font-medium text-gray-700 mb-1">
                    Starting Point: x = {pointX.toFixed(2)}
                  </label>
                  <input
                    type="range"
                    min="-2"
                    max="8"
                    step="0.1"
                    value={pointX}
                    onChange={(e) => {
                      const newX = parseFloat(e.target.value);
                      setPointX(newX);
                      if (!isAnimating) {
                        setPath([{x: newX, y: quadraticFunction(newX)}]);
                      }
                    }}
                    className="w-full"
                    disabled={isAnimating}
                  />
                </div>
                
                <div>
                  <label className="block text-sm font-medium text-gray-700 mb-1">
                    Learning Rate: {learningRate.toFixed(2)}
                  </label>
                  <input
                    type="range"
                    min="0.01"
                    max="1"
                    step="0.01"
                    value={learningRate}
                    onChange={(e) => setLearningRate(parseFloat(e.target.value))}
                    className="w-full"
                    disabled={isAnimating}
                  />
                </div>
                
                <div>
                  <label className="block text-sm font-medium text-gray-700 mb-1">
                    Iterations: {iterations}
                  </label>
                  <input
                    type="range"
                    min="1"
                    max="50"
                    step="1"
                    value={iterations}
                    onChange={(e) => setIterations(parseInt(e.target.value))}
                    className="w-full"
                    disabled={isAnimating}
                  />
                </div>
                
                <div>
                  <label className="block text-sm font-medium text-gray-700 mb-1">
                    Animation Speed: {animationSpeed}ms
                  </label>
                  <input
                    type="range"
                    min="100"
                    max="2000"
                    step="100"
                    value={animationSpeed}
                    onChange={(e) => setAnimationSpeed(parseInt(e.target.value))}
                    className="w-full"
                  />
                </div>
              </div>
              
              <div className="flex space-x-3 mt-4">
                <button
                  onClick={startAnimation}
                  disabled={isAnimating}
                  className={`px-4 py-2 rounded ${isAnimating ? 'bg-gray-300' : 'bg-blue-600 text-white hover:bg-blue-700'}`}
                >
                  {isAnimating ? 'Running...' : 'Start'}
                </button>
                <button
                  onClick={resetAnimation}
                  className="px-4 py-2 rounded bg-gray-200 text-gray-700 hover:bg-gray-300"
                >
                  Reset
                </button>
              </div>
            </div>
            
            {/* Function Information */}
            <div className="border border-gray-200 rounded-lg p-4">
              <h3 className="font-semibold text-gray-700 mb-3">Function Details</h3>
              <div className="text-sm">
                <p className="mb-2">We're minimizing the function:</p>
                <MathRenderer formula="f(x) = (x-3)^2 + 1" />
                <p className="mt-3 mb-2">The derivative is:</p>
                <MathRenderer formula="f'(x) = 2(x-3)" />
                <p className="mt-3 mb-2">The minimum occurs at x = 3 with f(3) = 1</p>
                
                <div className="mt-4 p-3 bg-blue-50 rounded">
                  <p className="font-medium">Current Point:</p>
                  <MathRenderer formula={`x = ${getCurrentPoint().x.toFixed(3)}, f(x) = ${getCurrentPoint().y.toFixed(3)}`} />
                  <p className="mt-2">Iteration: {currentIteration} of {iterations}</p>
                </div>
              </div>
            </div>
          </div>
          
          {/* Visualization */}
          <div className="border border-gray-200 rounded-lg p-4">
            <h3 className="font-semibold text-gray-700 mb-3">Gradient Descent Path</h3>
            <div className="h-64 relative bg-gray-50 rounded">
              {/* This would be replaced with an actual visualization library like D3.js in a real implementation */}
              <div className="absolute inset-0 flex items-center justify-center">
                <p className="text-gray-500">Gradient descent visualization would appear here</p>
              </div>
              
              {/* Path information */}
              <div className="absolute bottom-2 left-2 text-xs">
                <p>Path points: {path.length}</p>
                {path.length > 0 && (
                  <p>Current: ({getCurrentPoint().x.toFixed(2)}, {getCurrentPoint().y.toFixed(2)})</p>
                )}
              </div>
            </div>
            
            <div className="mt-4 text-sm text-gray-600">
              <p>Gradient descent is a fundamental optimization algorithm in machine learning. It works by:</p>
              <ol className="list-decimal pl-5 mt-2 space-y-1">
                <li>Computing the gradient (derivative) of the cost function</li>
                <li>Moving in the direction opposite to the gradient</li>
                <li>Repeating until convergence to a minimum</li>
              </ol>
            </div>
          </div>
        </div>
      )}

      {visualizationType === 'derivative' && (
        <div>
          <div className="border border-gray-200 rounded-lg p-4">
            <h3 className="font-semibold text-gray-700 mb-3">Derivative Visualization</h3>
            <div className="h-64 relative bg-gray-50 rounded">
              <div className="absolute inset-0 flex items-center justify-center">
                <p className="text-gray-500">Derivative visualization would appear here</p>
              </div>
            </div>
            
            <div className="mt-4">
              <MathRenderer formula="f(x) = (x-3)^2 + 1" />
              <MathRenderer formula="f'(x) = 2(x-3)" className="mt-2" />
              
              <div className="mt-4 text-sm text-gray-600">
                <p>Derivatives are crucial in machine learning because they tell us:</p>
                <ul className="list-disc pl-5 mt-2 space-y-1">
                  <li>The slope of a function at any point</li>
                  <li>The direction of steepest increase</li>
                  <li>How to update model parameters to reduce error</li>
                </ul>
              </div>
            </div>
          </div>
        </div>
      )}

      {visualizationType === 'optimization' && (
        <div>
          <div className="border border-gray-200 rounded-lg p-4">
            <h3 className="font-semibold text-gray-700 mb-3">Function Optimization</h3>
            <div className="h-64 relative bg-gray-50 rounded">
              <div className="absolute inset-0 flex items-center justify-center">
                <p className="text-gray-500">Optimization visualization would appear here</p>
              </div>
            </div>
            
            <div className="mt-4">
              <MathRenderer formula="\\min_{x} f(x) = (x-3)^2 + 1" />
              
              <div className="mt-4 text-sm text-gray-600">
                <p>Optimization in machine learning involves:</p>
                <ul className="list-disc pl-5 mt-2 space-y-1">
                  <li>Defining a cost or loss function</li>
                  <li>Finding parameters that minimize this function</li>
                  <li>Using algorithms like gradient descent</li>
                  <li>Balancing model complexity and performance</li>
                </ul>
              </div>
            </div>
          </div>
        </div>
      )}
    </div>
  );
};

export default CalculusViz;