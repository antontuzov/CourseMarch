/**
 * Capstone Project 1: Linear Algebra Library
 * A comprehensive linear algebra library implemented from scratch
 */

// Vector class
class Vector {
  constructor(elements) {
    if (!Array.isArray(elements)) {
      throw new Error("Elements must be an array");
    }
    this.elements = elements.map(e => parseFloat(e));
  }

  // Get vector dimension
  dimension() {
    return this.elements.length;
  }

  // Vector addition
  add(vector) {
    if (this.dimension() !== vector.dimension()) {
      throw new Error("Vectors must have the same dimension for addition");
    }
    const result = this.elements.map((val, i) => val + vector.elements[i]);
    return new Vector(result);
  }

  // Vector subtraction
  subtract(vector) {
    if (this.dimension() !== vector.dimension()) {
      throw new Error("Vectors must have the same dimension for subtraction");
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
    if (this.dimension() !== vector.dimension()) {
      throw new Error("Vectors must have the same dimension for dot product");
    }
    return this.elements.reduce((sum, val, i) => sum + val * vector.elements[i], 0);
  }

  // Cross product (only for 3D vectors)
  cross(vector) {
    if (this.dimension() !== 3 || vector.dimension() !== 3) {
      throw new Error("Cross product is only defined for 3D vectors");
    }
    
    const a = this.elements;
    const b = vector.elements;
    const result = [
      a[1] * b[2] - a[2] * b[1],
      a[2] * b[0] - a[0] * b[2],
      a[0] * b[1] - a[1] * b[0]
    ];
    
    return new Vector(result);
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

  // Get element at index
  get(index) {
    if (index < 0 || index >= this.dimension()) {
      throw new Error("Index out of bounds");
    }
    return this.elements[index];
  }

  // Set element at index
  set(index, value) {
    if (index < 0 || index >= this.dimension()) {
      throw new Error("Index out of bounds");
    }
    this.elements[index] = parseFloat(value);
    return this;
  }

  // Convert to array
  toArray() {
    return [...this.elements];
  }

  // String representation
  toString() {
    return `[${this.elements.join(', ')}]`;
  }
}

// Matrix class
class Matrix {
  constructor(rows) {
    if (!Array.isArray(rows) || rows.length === 0) {
      throw new Error("Rows must be a non-empty array");
    }
    
    this.rows = rows.map(row => {
      if (!Array.isArray(row)) {
        throw new Error("Each row must be an array");
      }
      return row.map(e => parseFloat(e));
    });
    
    this.rowsCount = rows.length;
    this.colsCount = rows[0].length;
    
    // Validate matrix dimensions
    for (let i = 0; i < this.rowsCount; i++) {
      if (this.rows[i].length !== this.colsCount) {
        throw new Error("All rows must have the same number of columns");
      }
    }
  }

  // Get matrix dimensions
  dimensions() {
    return { rows: this.rowsCount, cols: this.colsCount };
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

  // Get element at position (i, j)
  get(i, j) {
    if (i < 0 || i >= this.rowsCount || j < 0 || j >= this.colsCount) {
      throw new Error("Index out of bounds");
    }
    return this.rows[i][j];
  }

  // Set element at position (i, j)
  set(i, j, value) {
    if (i < 0 || i >= this.rowsCount || j < 0 || j >= this.colsCount) {
      throw new Error("Index out of bounds");
    }
    this.rows[i][j] = parseFloat(value);
    return this;
  }

  // Get row
  getRow(index) {
    if (index < 0 || index >= this.rowsCount) {
      throw new Error("Row index out of bounds");
    }
    return new Vector([...this.rows[index]]);
  }

  // Get column
  getColumn(index) {
    if (index < 0 || index >= this.colsCount) {
      throw new Error("Column index out of bounds");
    }
    const column = [];
    for (let i = 0; i < this.rowsCount; i++) {
      column.push(this.rows[i][index]);
    }
    return new Vector(column);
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

  // Create matrix filled with ones
  static ones(rows, cols) {
    const matrixRows = [];
    for (let i = 0; i < rows; i++) {
      const row = [];
      for (let j = 0; j < cols; j++) {
        row.push(1);
      }
      matrixRows.push(row);
    }
    return new Matrix(matrixRows);
  }

  // Create diagonal matrix from vector
  static diagonal(vector) {
    if (!Array.isArray(vector) && !(vector instanceof Vector)) {
      throw new Error("Input must be an array or Vector");
    }
    
    const elements = Array.isArray(vector) ? vector : vector.elements;
    const size = elements.length;
    const rows = [];
    
    for (let i = 0; i < size; i++) {
      const row = [];
      for (let j = 0; j < size; j++) {
        row.push(i === j ? elements[i] : 0);
      }
      rows.push(row);
    }
    
    return new Matrix(rows);
  }

  // Convert to array
  toArray() {
    return this.rows.map(row => [...row]);
  }

  // String representation
  toString() {
    return this.rows.map(row => `[${row.join(', ')}]`).join('\n');
  }
}

// Advanced linear algebra operations
class LinearAlgebra {
  // Calculate determinant (for square matrices)
  static determinant(matrix) {
    const { rows, cols } = matrix.dimensions();
    if (rows !== cols) {
      throw new Error("Determinant is only defined for square matrices");
    }
    
    if (rows === 1) {
      return matrix.get(0, 0);
    }
    
    if (rows === 2) {
      return matrix.get(0, 0) * matrix.get(1, 1) - matrix.get(0, 1) * matrix.get(1, 0);
    }
    
    // For larger matrices, use cofactor expansion
    let det = 0;
    for (let j = 0; j < cols; j++) {
      det += matrix.get(0, j) * this.cofactor(matrix, 0, j);
    }
    
    return det;
  }

  // Calculate cofactor
  static cofactor(matrix, row, col) {
    const sign = Math.pow(-1, row + col);
    const minor = this.minor(matrix, row, col);
    return sign * this.determinant(minor);
  }

  // Calculate minor (matrix with row and column removed)
  static minor(matrix, removeRow, removeCol) {
    const { rows, cols } = matrix.dimensions();
    const minorRows = [];
    
    for (let i = 0; i < rows; i++) {
      if (i !== removeRow) {
        const minorRow = [];
        for (let j = 0; j < cols; j++) {
          if (j !== removeCol) {
            minorRow.push(matrix.get(i, j));
          }
        }
        minorRows.push(minorRow);
      }
    }
    
    return new Matrix(minorRows);
  }

  // Calculate inverse (for square matrices)
  static inverse(matrix) {
    const { rows, cols } = matrix.dimensions();
    if (rows !== cols) {
      throw new Error("Inverse is only defined for square matrices");
    }
    
    const det = this.determinant(matrix);
    if (Math.abs(det) < 1e-10) {
      throw new Error("Matrix is singular and cannot be inverted");
    }
    
    if (rows === 1) {
      return new Matrix([[1 / matrix.get(0, 0)]]);
    }
    
    // Calculate adjugate matrix
    const adjugateRows = [];
    for (let i = 0; i < rows; i++) {
      const adjugateRow = [];
      for (let j = 0; j < cols; j++) {
        const cofactor = this.cofactor(matrix, j, i); // Note: transposed indices
        adjugateRow.push(cofactor);
      }
      adjugateRows.push(adjugateRow);
    }
    
    const adjugate = new Matrix(adjugateRows);
    return adjugate.multiply(1 / det);
  }

  // Solve linear system Ax = b using inverse
  static solve(matrixA, vectorB) {
    const { rows, cols } = matrixA.dimensions();
    if (rows !== cols) {
      throw new Error("Matrix A must be square");
    }
    
    if (vectorB.dimension() !== rows) {
      throw new Error("Vector b must have the same dimension as matrix A rows");
    }
    
    const A_inv = this.inverse(matrixA);
    const b_matrix = new Matrix(vectorB.elements.map(e => [e]));
    const x_matrix = A_inv.multiplyMatrix(b_matrix);
    
    return new Vector(x_matrix.toArray().map(row => row[0]));
  }

  // Calculate eigenvalues and eigenvectors (simple implementation for 2x2 matrices)
  static eigen(matrix) {
    const { rows, cols } = matrix.dimensions();
    if (rows !== cols) {
      throw new Error("Eigenvalues are only defined for square matrices");
    }
    
    if (rows === 2) {
      // For 2x2 matrix [[a, b], [c, d]]
      const a = matrix.get(0, 0);
      const b = matrix.get(0, 1);
      const c = matrix.get(1, 0);
      const d = matrix.get(1, 1);
      
      // Characteristic polynomial: λ² - (a+d)λ + (ad-bc) = 0
      const trace = a + d;
      const det = a * d - b * c;
      const discriminant = trace * trace - 4 * det;
      
      if (discriminant < 0) {
        // Complex eigenvalues
        const realPart = trace / 2;
        const imagPart = Math.sqrt(-discriminant) / 2;
        return {
          eigenvalues: [
            { real: realPart, imag: imagPart },
            { real: realPart, imag: -imagPart }
          ],
          eigenvectors: null // Not implemented for complex case
        };
      } else {
        // Real eigenvalues
        const lambda1 = (trace + Math.sqrt(discriminant)) / 2;
        const lambda2 = (trace - Math.sqrt(discriminant)) / 2;
        
        // Find eigenvectors
        // For λ1: (A - λ1*I)v = 0
        const eigenvector1 = this._findEigenvector(matrix, lambda1);
        const eigenvector2 = this._findEigenvector(matrix, lambda2);
        
        return {
          eigenvalues: [lambda1, lambda2],
          eigenvectors: [eigenvector1, eigenvector2]
        };
      }
    } else {
      throw new Error("Eigenvalue calculation only implemented for 2x2 matrices");
    }
  }

  // Helper method to find eigenvector for a given eigenvalue
  static _findEigenvector(matrix, eigenvalue) {
    const { rows } = matrix.dimensions();
    // Create (A - λI)
    const shifted = Matrix.identity(rows).multiply(eigenvalue).subtract(matrix);
    
    // Simple approach: assume first component is 1, solve for others
    // This is a simplified approach and may not work for all cases
    if (Math.abs(shifted.get(0, 0)) > 1e-10) {
      // Solve for x2 in terms of x1 = 1
      const x2 = -shifted.get(0, 0) / shifted.get(0, 1);
      return new Vector([1, x2]).normalize();
    } else {
      // Try another approach
      return new Vector([1, 0]); // Simplified
    }
  }
}

// Demonstration and testing
function demonstrateLinearAlgebraLibrary() {
  console.log("Linear Algebra Library Capstone Project");
  console.log("=====================================");
  
  // Vector operations
  console.log("\n1. Vector Operations:");
  const v1 = new Vector([1, 2, 3]);
  const v2 = new Vector([4, 5, 6]);
  
  console.log(`v1 = ${v1}`);
  console.log(`v2 = ${v2}`);
  console.log(`v1 + v2 = ${v1.add(v2)}`);
  console.log(`v1 - v2 = ${v1.subtract(v2)}`);
  console.log(`v1 * 2 = ${v1.multiply(2)}`);
  console.log(`v1 · v2 = ${v1.dot(v2)}`);
  console.log(`|v1| = ${v1.magnitude().toFixed(4)}`);
  console.log(`normalize(v1) = ${v1.normalize()}`);
  
  // 3D vector cross product
  const v3 = new Vector([1, 0, 0]);
  const v4 = new Vector([0, 1, 0]);
  console.log(`v3 × v4 = ${v3.cross(v4)}`);
  
  // Matrix operations
  console.log("\n2. Matrix Operations:");
  const m1 = new Matrix([
    [1, 2, 3],
    [4, 5, 6]
  ]);
  
  const m2 = new Matrix([
    [7, 8],
    [9, 10],
    [11, 12]
  ]);
  
  console.log("Matrix m1:");
  console.log(m1.toString());
  console.log("Matrix m2:");
  console.log(m2.toString());
  console.log("m1 * m2:");
  console.log(m1.multiplyMatrix(m2).toString());
  
  // Square matrix operations
  console.log("\n3. Square Matrix Operations:");
  const squareMatrix = new Matrix([
    [4, 2],
    [1, 3]
  ]);
  
  console.log("Square matrix A:");
  console.log(squareMatrix.toString());
  console.log(`Determinant of A: ${LinearAlgebra.determinant(squareMatrix)}`);
  
  try {
    const invA = LinearAlgebra.inverse(squareMatrix);
    console.log("Inverse of A:");
    console.log(invA.toString());
    
    // Verify inverse: A * A^(-1) = I
    const product = squareMatrix.multiplyMatrix(invA);
    console.log("A * A^(-1) (should be identity):");
    console.log(product.toString());
  } catch (e) {
    console.log(`Error computing inverse: ${e.message}`);
  }
  
  // Solving linear system Ax = b
  console.log("\n4. Solving Linear System Ax = b:");
  const A = new Matrix([
    [2, 1],
    [1, -1]
  ]);
  
  const b = new Vector([5, 1]);
  
  console.log("A:");
  console.log(A.toString());
  console.log(`b = ${b}`);
  
  try {
    const x = LinearAlgebra.solve(A, b);
    console.log(`Solution x = ${x}`);
    
    // Verify solution: A * x should equal b
    const Ax = A.multiplyMatrix(new Matrix(x.elements.map(e => [e])));
    const result = new Vector(Ax.toArray().map(row => row[0]));
    console.log(`A * x = ${result}`);
    console.log(`Verified: ${result.elements.every((val, i) => Math.abs(val - b.elements[i]) < 1e-10)}`);
  } catch (e) {
    console.log(`Error solving system: ${e.message}`);
  }
  
  // Eigenvalues and eigenvectors
  console.log("\n5. Eigenvalues and Eigenvectors:");
  const eigenMatrix = new Matrix([
    [4, -2],
    [1, 1]
  ]);
  
  console.log("Matrix for eigenvalue computation:");
  console.log(eigenMatrix.toString());
  
  try {
    const eigenResult = LinearAlgebra.eigen(eigenMatrix);
    console.log(`Eigenvalues: ${eigenResult.eigenvalues.join(', ')}`);
    if (eigenResult.eigenvectors) {
      console.log(`Eigenvectors: ${eigenResult.eigenvectors.map(v => v.toString()).join(', ')}`);
    }
  } catch (e) {
    console.log(`Error computing eigenvalues: ${e.message}`);
  }
  
  // Special matrices
  console.log("\n6. Special Matrices:");
  console.log("3x3 Identity matrix:");
  console.log(Matrix.identity(3).toString());
  
  console.log("2x4 Zero matrix:");
  console.log(Matrix.zeros(2, 4).toString());
  
  console.log("3x3 Matrix of ones:");
  console.log(Matrix.ones(3, 3).toString());
  
  const diagVector = new Vector([1, 2, 3]);
  console.log("Diagonal matrix from vector [1, 2, 3]:");
  console.log(Matrix.diagonal(diagVector).toString());
}

// Run demonstration if this file is executed directly
if (typeof require !== 'undefined' && require.main === module) {
  demonstrateLinearAlgebraLibrary();
}

// Export classes for use in other modules
if (typeof module !== 'undefined' && module.exports) {
  module.exports = { Vector, Matrix, LinearAlgebra };
}