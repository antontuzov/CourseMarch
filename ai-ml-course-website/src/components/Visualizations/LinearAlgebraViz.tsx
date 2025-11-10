import React, { useState } from 'react';
import MathRenderer from '../../utils/mathRenderer';

const LinearAlgebraViz: React.FC = () => {
  const [vectorX, setVectorX] = useState<number>(1);
  const [vectorY, setVectorY] = useState<number>(1);
  const [matrix, setMatrix] = useState<number[][]>([
    [1, 0],
    [0, 1]
  ]);
  const [visualizationType, setVisualizationType] = useState<'transformation' | 'dotProduct' | 'magnitude'>('transformation');

  // In a real implementation, this would use D3.js or another visualization library
  const transformVector = () => {
    const resultX = matrix[0][0] * vectorX + matrix[0][1] * vectorY;
    const resultY = matrix[1][0] * vectorX + matrix[1][1] * vectorY;
    return { x: resultX, y: resultY };
  };

  const calculateDotProduct = () => {
    // For demonstration, we'll use the current vector and a fixed vector [2, 3]
    const fixedVectorX = 2;
    const fixedVectorY = 3;
    return vectorX * fixedVectorX + vectorY * fixedVectorY;
  };

  const calculateMagnitude = () => {
    return Math.sqrt(vectorX * vectorX + vectorY * vectorY);
  };

  const transformed = transformVector();
  const dotProduct = calculateDotProduct();
  const magnitude = calculateMagnitude();

  return (
    <div className="bg-white rounded-lg shadow-md p-6">
      <h2 className="text-xl font-bold text-gray-800 mb-4">Linear Algebra Visualization</h2>
      
      {/* Visualization Type Selector */}
      <div className="flex space-x-4 mb-6">
        <button
          className={`px-4 py-2 rounded-lg ${visualizationType === 'transformation' ? 'bg-blue-600 text-white' : 'bg-gray-200 text-gray-700'}`}
          onClick={() => setVisualizationType('transformation')}
        >
          Matrix Transformation
        </button>
        <button
          className={`px-4 py-2 rounded-lg ${visualizationType === 'dotProduct' ? 'bg-blue-600 text-white' : 'bg-gray-200 text-gray-700'}`}
          onClick={() => setVisualizationType('dotProduct')}
        >
          Dot Product
        </button>
        <button
          className={`px-4 py-2 rounded-lg ${visualizationType === 'magnitude' ? 'bg-blue-600 text-white' : 'bg-gray-200 text-gray-700'}`}
          onClick={() => setVisualizationType('magnitude')}
        >
          Vector Magnitude
        </button>
      </div>

      {visualizationType === 'transformation' && (
        <div>
          <div className="grid grid-cols-1 md:grid-cols-2 gap-6">
            {/* Vector Input */}
            <div className="border border-gray-200 rounded-lg p-4">
              <h3 className="font-semibold text-gray-700 mb-3">Vector</h3>
              <div className="flex items-center space-x-4 mb-3">
                <label className="flex items-center">
                  <span className="mr-2">X:</span>
                  <input
                    type="range"
                    min="-5"
                    max="5"
                    step="0.1"
                    value={vectorX}
                    onChange={(e) => setVectorX(parseFloat(e.target.value))}
                    className="w-24"
                  />
                  <span className="ml-2 w-10">{vectorX.toFixed(1)}</span>
                </label>
                <label className="flex items-center">
                  <span className="mr-2">Y:</span>
                  <input
                    type="range"
                    min="-5"
                    max="5"
                    step="0.1"
                    value={vectorY}
                    onChange={(e) => setVectorY(parseFloat(e.target.value))}
                    className="w-24"
                  />
                  <span className="ml-2 w-10">{vectorY.toFixed(1)}</span>
                </label>
              </div>
              <div className="text-sm">
                <MathRenderer formula={`\\vec{v} = \\begin{bmatrix} ${vectorX} \\\\ ${vectorY} \\end{bmatrix}`} />
              </div>
            </div>
            
            {/* Matrix Input */}
            <div className="border border-gray-200 rounded-lg p-4">
              <h3 className="font-semibold text-gray-700 mb-3">Transformation Matrix</h3>
              <div className="grid grid-cols-2 gap-2 mb-3">
                {matrix.map((row, i) => 
                  row.map((val, j) => (
                    <input
                      key={`${i}-${j}`}
                      type="number"
                      step="0.1"
                      value={val}
                      onChange={(e) => {
                        const newMatrix = [...matrix];
                        newMatrix[i][j] = parseFloat(e.target.value) || 0;
                        setMatrix(newMatrix);
                      }}
                      className="border border-gray-300 rounded p-2 w-20"
                    />
                  ))
                )}
              </div>
              <div className="text-sm">
                <MathRenderer formula={`A = \\begin{bmatrix} ${matrix[0][0]} & ${matrix[0][1]} \\\\ ${matrix[1][0]} & ${matrix[1][1]} \\end{bmatrix}`} />
              </div>
            </div>
          </div>
          
          {/* Transformation Result */}
          <div className="mt-6 p-4 bg-blue-50 rounded-lg">
            <h3 className="font-semibold text-gray-700 mb-2">Transformation Result</h3>
            <div className="text-center">
              <MathRenderer formula={`A \\cdot \\vec{v} = \\begin{bmatrix} ${matrix[0][0]} & ${matrix[0][1]} \\\\ ${matrix[1][0]} & ${matrix[1][1]} \\end{bmatrix} \\cdot \\begin{bmatrix} ${vectorX} \\\\ ${vectorY} \\end{bmatrix} = \\begin{bmatrix} ${transformed.x.toFixed(2)} \\\\ ${transformed.y.toFixed(2)} \\end{bmatrix}`} />
            </div>
            <div className="mt-4 text-sm text-gray-600">
              <p>Matrix transformations are fundamental in machine learning for operations like:</p>
              <ul className="list-disc pl-5 mt-2">
                <li>Rotating data points in feature space</li>
                <li>Scaling features to normalize data</li>
                <li>Applying linear transformations in neural networks</li>
              </ul>
            </div>
          </div>
        </div>
      )}

      {visualizationType === 'dotProduct' && (
        <div>
          <div className="grid grid-cols-1 md:grid-cols-2 gap-6">
            {/* Vector Input */}
            <div className="border border-gray-200 rounded-lg p-4">
              <h3 className="font-semibold text-gray-700 mb-3">Vector 1</h3>
              <div className="flex items-center space-x-4 mb-3">
                <label className="flex items-center">
                  <span className="mr-2">X:</span>
                  <input
                    type="range"
                    min="-5"
                    max="5"
                    step="0.1"
                    value={vectorX}
                    onChange={(e) => setVectorX(parseFloat(e.target.value))}
                    className="w-24"
                  />
                  <span className="ml-2 w-10">{vectorX.toFixed(1)}</span>
                </label>
                <label className="flex items-center">
                  <span className="mr-2">Y:</span>
                  <input
                    type="range"
                    min="-5"
                    max="5"
                    step="0.1"
                    value={vectorY}
                    onChange={(e) => setVectorY(parseFloat(e.target.value))}
                    className="w-24"
                  />
                  <span className="ml-2 w-10">{vectorY.toFixed(1)}</span>
                </label>
              </div>
              <div className="text-sm">
                <MathRenderer formula={`\\vec{v_1} = \\begin{bmatrix} ${vectorX} \\\\ ${vectorY} \\end{bmatrix}`} />
              </div>
            </div>
            
            {/* Fixed Vector */}
            <div className="border border-gray-200 rounded-lg p-4">
              <h3 className="font-semibold text-gray-700 mb-3">Vector 2 (Fixed)</h3>
              <div className="flex items-center space-x-4 mb-3">
                <div className="flex items-center">
                  <span className="mr-2">X:</span>
                  <span className="w-10">2.0</span>
                </div>
                <div className="flex items-center">
                  <span className="mr-2">Y:</span>
                  <span className="w-10">3.0</span>
                </div>
              </div>
              <div className="text-sm">
                <MathRenderer formula={`\\vec{v_2} = \\begin{bmatrix} 2 \\\\ 3 \\end{bmatrix}`} />
              </div>
            </div>
          </div>
          
          {/* Dot Product Result */}
          <div className="mt-6 p-4 bg-green-50 rounded-lg">
            <h3 className="font-semibold text-gray-700 mb-2">Dot Product Result</h3>
            <div className="text-center">
              <MathRenderer formula={`\\vec{v_1} \\cdot \\vec{v_2} = ${vectorX} \\times 2 + ${vectorY} \\times 3 = ${dotProduct.toFixed(2)}`} />
            </div>
            <div className="mt-4 text-sm text-gray-600">
              <p>The dot product is used in machine learning for:</p>
              <ul className="list-disc pl-5 mt-2">
                <li>Calculating similarity between vectors (cosine similarity)</li>
                <li>Computing projections of one vector onto another</li>
                <li>Determining the angle between vectors</li>
                <li>Implementing neural network activation functions</li>
              </ul>
            </div>
          </div>
        </div>
      )}

      {visualizationType === 'magnitude' && (
        <div>
          <div className="border border-gray-200 rounded-lg p-4">
            <h3 className="font-semibold text-gray-700 mb-3">Vector</h3>
            <div className="flex items-center space-x-4 mb-3">
              <label className="flex items-center">
                <span className="mr-2">X:</span>
                <input
                  type="range"
                  min="-5"
                  max="5"
                  step="0.1"
                  value={vectorX}
                  onChange={(e) => setVectorX(parseFloat(e.target.value))}
                  className="w-24"
                />
                <span className="ml-2 w-10">{vectorX.toFixed(1)}</span>
              </label>
              <label className="flex items-center">
                <span className="mr-2">Y:</span>
                <input
                  type="range"
                  min="-5"
                  max="5"
                  step="0.1"
                  value={vectorY}
                  onChange={(e) => setVectorY(parseFloat(e.target.value))}
                  className="w-24"
                />
                <span className="ml-2 w-10">{vectorY.toFixed(1)}</span>
              </label>
            </div>
            <div className="text-sm">
              <MathRenderer formula={`\\vec{v} = \\begin{bmatrix} ${vectorX} \\\\ ${vectorY} \\end{bmatrix}`} />
            </div>
          </div>
          
          {/* Magnitude Result */}
          <div className="mt-6 p-4 bg-purple-50 rounded-lg">
            <h3 className="font-semibold text-gray-700 mb-2">Vector Magnitude (Length)</h3>
            <div className="text-center">
              <MathRenderer formula={`|\\vec{v}| = \\sqrt{${vectorX}^2 + ${vectorY}^2} = ${magnitude.toFixed(2)}`} />
            </div>
            <div className="mt-4 text-sm text-gray-600">
              <p>Vector magnitude is important in machine learning for:</p>
              <ul className="list-disc pl-5 mt-2">
                <li>Normalizing vectors to unit length</li>
                <li>Calculating distances between data points</li>
                <li>Regularization techniques to prevent overfitting</li>
                <li>Gradient descent optimization algorithms</li>
              </ul>
            </div>
          </div>
        </div>
      )}
    </div>
  );
};

export default LinearAlgebraViz;