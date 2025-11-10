// Linear Algebra Library for AI/ML Course
// Week 1: Linear Algebra for AI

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

  // Vector subtraction
  subtract(vector) {
    if (this.elements.length !== vector.elements.length) {
      throw new Error("Vectors must have the same dimensions for subtraction");
    }
    const result = this.elements.map((val, i) => val - vector.elements[i]);
    return new Vector(result);
  }

  // Scalar multiplication
  multiply(scalar) {
    const result = this.elements.map(val => val * scalar);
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

  // Normalize vector
  normalize() {
    const mag = this.magnitude();
    if (mag === 0) {
      throw new Error("Cannot normalize zero vector");
    }
    return this.multiply(1 / mag);
  }

  // Print vector
  toString() {
    return `[${this.elements.join(', ')}]`;
  }
}

class Matrix {
  constructor(rows) {
    this.rows = rows;
    this.rowsCount = rows.length;
    this.colsCount = rows[0] ? rows[0].length : 0;
    
    // Validate matrix dimensions
    for (let i = 0; i < this.rowsCount; i++) {
      if (this.rows[i].length !== this.colsCount) {
        throw new Error("All rows must have the same number of columns");
      }
    }
  }

  // Matrix addition
  add(matrix) {
    if (this.rowsCount !== matrix.rowsCount || this.colsCount !== matrix.colsCount) {
      throw new Error("Matrices must have the same dimensions for addition");
    }
    
    const result = [];
    for (let i = 0; i < this.rowsCount; i++) {
      const row = [];
      for (let j = 0; j < this.colsCount; j++) {
        row.push(this.rows[i][j] + matrix.rows[i][j]);
      }
      result.push(row);
    }
    
    return new Matrix(result);
  }

  // Matrix subtraction
  subtract(matrix) {
    if (this.rowsCount !== matrix.rowsCount || this.colsCount !== matrix.colsCount) {
      throw new Error("Matrices must have the same dimensions for subtraction");
    }
    
    const result = [];
    for (let i = 0; i < this.rowsCount; i++) {
      const row = [];
      for (let j = 0; j < this.colsCount; j++) {
        row.push(this.rows[i][j] - matrix.rows[i][j]);
      }
      result.push(row);
    }
    
    return new Matrix(result);
  }

  // Scalar multiplication
  multiply(scalar) {
    const result = [];
    for (let i = 0; i < this.rowsCount; i++) {
      const row = [];
      for (let j = 0; j < this.colsCount; j++) {
        row.push(this.rows[i][j] * scalar);
      }
      result.push(row);
    }
    
    return new Matrix(result);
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

  // Transpose matrix
  transpose() {
    const result = [];
    for (let j = 0; j < this.colsCount; j++) {
      const row = [];
      for (let i = 0; i < this.rowsCount; i++) {
        row.push(this.rows[i][j]);
      }
      result.push(row);
    }
    
    return new Matrix(result);
  }

  // Create identity matrix
  static identity(size) {
    const rows = [];
    for (let i = 0; i < size; i++) {
      const row = [];
      for (let j = 0; j < size; j++) {
        row.push(i === j ? 1 : 0);
      }
      rows.push(row);
    }
    return new Matrix(rows);
  }

  // Create zero matrix
  static zeros(rows, cols) {
    const matrixRows = [];
    for (let i = 0; i < rows; i++) {
      const row = [];
      for (let j = 0; j < cols; j++) {
        row.push(0);
      }
      matrixRows.push(row);
    }
    return new Matrix(matrixRows);
  }

  // Print matrix
  toString() {
    return this.rows.map(row => `[${row.join(', ')}]`).join('\n');
  }
}

// Export classes for use in other modules
if (typeof module !== 'undefined' && module.exports) {
  module.exports = { Vector, Matrix };
}