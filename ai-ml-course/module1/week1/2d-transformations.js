// 2D Transformations Visualization for AI/ML Course
// Week 1: Linear Algebra for AI

// Import our linear algebra library and vector transformations
const { Vector, Matrix } = require('./linear-algebra-js.js');
const { VectorTransformations } = require('./vector-transformations.js');

class Transformations2D {
  // Create a set of points representing a simple shape (square)
  static createSquare() {
    return [
      new Vector([0, 0]),
      new Vector([1, 0]),
      new Vector([1, 1]),
      new Vector([0, 1]),
      new Vector([0, 0])  // Close the square
    ];
  }

  // Create a set of points representing a triangle
  static createTriangle() {
    return [
      new Vector([0, 0]),
      new Vector([1, 0]),
      new Vector([0.5, 1]),
      new Vector([0, 0])  // Close the triangle
    ];
  }

  // Apply transformation to all points in a shape
  static transformShape(points, transformation) {
    return points.map(point => VectorTransformations.applyTransformation(transformation, point));
  }

  // Print shape points
  static printShape(name, points) {
    console.log(`${name}:`);
    points.forEach((point, index) => {
      console.log(`  Point ${index}: ${point.toString()}`);
    });
  }

  // Calculate bounding box of a shape
  static boundingBox(points) {
    let minX = Infinity, minY = Infinity;
    let maxX = -Infinity, maxY = -Infinity;

    points.forEach(point => {
      minX = Math.min(minX, point.elements[0]);
      minY = Math.min(minY, point.elements[1]);
      maxX = Math.max(maxX, point.elements[0]);
      maxY = Math.max(maxY, point.elements[1]);
    });

    return { minX, minY, maxX, maxY };
  }

  // Normalize shape to fit in unit square
  static normalizeShape(points) {
    const bbox = this.boundingBox(points);
    const width = bbox.maxX - bbox.minX;
    const height = bbox.maxY - bbox.minY;

    // Avoid division by zero
    if (width === 0 && height === 0) return points;

    // Scale factor to fit in unit square
    const scale = Math.max(width, height);
    const scaleX = scale !== 0 ? 1 / scale : 1;
    const scaleY = scale !== 0 ? 1 / scale : 1;

    // Translation to center at origin
    const translateX = -(bbox.minX + width / 2);
    const translateY = -(bbox.minY + height / 2);

    // Transformation matrix: translate then scale
    const translation = new Matrix([
      [1, 0, translateX],
      [0, 1, translateY],
      [0, 0, 1]
    ]);

    const scaling = new Matrix([
      [scaleX, 0, 0],
      [0, scaleY, 0],
      [0, 0, 1]
    ]);

    // For 2D transformations on 2D points, we need to extend points to homogeneous coordinates
    return points.map(point => {
      // Extend to homogeneous coordinates [x, y, 1]
      const homogenous = new Matrix([[point.elements[0]], [point.elements[1]], [1]]);
      
      // Apply transformations
      let transformed = translation.multiplyMatrix(homogenous);
      transformed = scaling.multiplyMatrix(transformed);
      
      // Return as 2D vector
      return new Vector([transformed.rows[0][0], transformed.rows[1][0]]);
    });
  }
}

// Demonstration of 2D transformations
function demonstrate2DTransformations() {
  console.log("2D Transformations Visualization");
  console.log("===============================");

  // Create a square shape
  let square = Transformations2D.createSquare();
  Transformations2D.printShape("Original Square", square);

  // Rotate the square by 45 degrees
  const rotation45 = VectorTransformations.rotation2D(Math.PI / 4);
  const rotatedSquare = Transformations2D.transformShape(square, rotation45);
  Transformations2D.printShape("Rotated Square (45°)", rotatedSquare);

  // Scale the square
  const scaling = VectorTransformations.scaling2D(2, 0.5);
  const scaledSquare = Transformations2D.transformShape(square, scaling);
  Transformations2D.printShape("Scaled Square (2x, 0.5y)", scaledSquare);

  // Reflect the square across the x-axis
  const reflection = VectorTransformations.reflectionX();
  const reflectedSquare = Transformations2D.transformShape(square, reflection);
  Transformations2D.printShape("Reflected Square (x-axis)", reflectedSquare);

  // Shear the square
  const shear = VectorTransformations.shear2D(0.5, 0);
  const shearedSquare = Transformations2D.transformShape(square, shear);
  Transformations2D.printShape("Sheared Square (shx=0.5)", shearedSquare);

  // Compose transformations: rotate then scale
  const composed = VectorTransformations.composeTransformations(scaling, rotation45);
  const composedSquare = Transformations2D.transformShape(square, composed);
  Transformations2D.printShape("Composed Transformation (rotate then scale)", composedSquare);

  // Demonstrate normalization
  console.log("\nNormalization Example:");
  const irregularShape = [
    new Vector([10, 20]),
    new Vector([30, 20]),
    new Vector([30, 40]),
    new Vector([10, 40]),
    new Vector([10, 20])
  ];
  
  Transformations2D.printShape("Irregular Shape", irregularShape);
  const normalizedShape = Transformations2D.normalizeShape(irregularShape);
  Transformations2D.printShape("Normalized Shape", normalizedShape);
}

// Run demonstrations if this file is executed directly
if (typeof require !== 'undefined' && require.main === module) {
  demonstrate2DTransformations();
}

// Export for use in other modules
if (typeof module !== 'undefined' && module.exports) {
  module.exports = { Transformations2D };
}