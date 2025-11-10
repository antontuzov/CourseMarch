// Vector Transformations for AI/ML Course
// Week 1: Linear Algebra for AI

// Import our linear algebra library
const { Vector, Matrix } = require('./linear-algebra-js.js');

class VectorTransformations {
  // Rotation matrix for 2D vectors (counterclockwise rotation by angle theta)
  static rotation2D(theta) {
    const cosTheta = Math.cos(theta);
    const sinTheta = Math.sin(theta);
    return new Matrix([
      [cosTheta, -sinTheta],
      [sinTheta, cosTheta]
    ]);
  }

  // Scaling matrix for 2D vectors
  static scaling2D(sx, sy) {
    return new Matrix([
      [sx, 0],
      [0, sy]
    ]);
  }

  // Reflection matrix across x-axis
  static reflectionX() {
    return new Matrix([
      [1, 0],
      [0, -1]
    ]);
  }

  // Reflection matrix across y-axis
  static reflectionY() {
    return new Matrix([
      [-1, 0],
      [0, 1]
    ]);
  }

  // Shear transformation matrix
  static shear2D(shx, shy) {
    return new Matrix([
      [1, shx],
      [shy, 1]
    ]);
  }

  // Apply transformation matrix to a 2D vector
  static applyTransformation(matrix, vector) {
    if (vector.elements.length !== 2) {
      throw new Error("Vector must be 2D for this transformation");
    }
    
    // Convert vector to column matrix
    const vectorMatrix = new Matrix([[vector.elements[0]], [vector.elements[1]]]);
    
    // Apply transformation
    const resultMatrix = matrix.multiplyMatrix(vectorMatrix);
    
    // Convert back to vector
    return new Vector([resultMatrix.rows[0][0], resultMatrix.rows[1][0]]);
  }

  // Compose multiple transformations
  static composeTransformations(...matrices) {
    if (matrices.length === 0) return null;
    
    // Start with the last transformation and work backwards
    let result = matrices[matrices.length - 1];
    
    // Multiply transformations from right to left
    for (let i = matrices.length - 2; i >= 0; i--) {
      result = matrices[i].multiplyMatrix(result);
    }
    
    return result;
  }
}

// Example usage and demonstrations
function demonstrateTransformations() {
  console.log("Vector Transformations in 2D Space");
  console.log("====================================");

  // Create a sample vector
  const vector = new Vector([3, 4]);
  console.log(`Original vector: ${vector.toString()}`);

  // Rotation by 90 degrees (π/2 radians)
  const rotation90 = VectorTransformations.rotation2D(Math.PI / 2);
  const rotatedVector = VectorTransformations.applyTransformation(rotation90, vector);
  console.log(`Rotated 90°: ${rotatedVector.toString()}`);

  // Scaling by 2 in x-direction and 0.5 in y-direction
  const scaling = VectorTransformations.scaling2D(2, 0.5);
  const scaledVector = VectorTransformations.applyTransformation(scaling, vector);
  console.log(`Scaled (2x, 0.5y): ${scaledVector.toString()}`);

  // Reflection across x-axis
  const reflectionX = VectorTransformations.reflectionX();
  const reflectedVector = VectorTransformations.applyTransformation(reflectionX, vector);
  console.log(`Reflected across x-axis: ${reflectedVector.toString()}`);

  // Shear transformation
  const shear = VectorTransformations.shear2D(0.5, 0);
  const shearedVector = VectorTransformations.applyTransformation(shear, vector);
  console.log(`Sheared (shx=0.5): ${shearedVector.toString()}`);

  // Compose transformations: rotate then scale
  const composed = VectorTransformations.composeTransformations(scaling, rotation90);
  const composedVector = VectorTransformations.applyTransformation(composed, vector);
  console.log(`Composed (rotate then scale): ${composedVector.toString()}`);
}

// Run demonstrations if this file is executed directly
if (typeof require !== 'undefined' && require.main === module) {
  demonstrateTransformations();
}

// Export for use in other modules
if (typeof module !== 'undefined' && module.exports) {
  module.exports = { VectorTransformations };
}