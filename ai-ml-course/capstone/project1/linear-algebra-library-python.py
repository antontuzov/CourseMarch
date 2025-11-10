"""
Capstone Project 1: Linear Algebra Library
A comprehensive linear algebra library implemented from scratch
"""

import numpy as np
from typing import List, Union, Tuple
import math


class Vector:
    """Vector class for linear algebra operations"""
    
    def __init__(self, elements: List[Union[int, float]]):
        if not isinstance(elements, (list, tuple)):
            raise ValueError("Elements must be a list or tuple")
        self.elements = [float(e) for e in elements]
    
    def dimension(self) -> int:
        """Get vector dimension"""
        return len(self.elements)
    
    def __add__(self, other: 'Vector') -> 'Vector':
        """Vector addition"""
        if self.dimension() != other.dimension():
            raise ValueError("Vectors must have the same dimension for addition")
        result = [a + b for a, b in zip(self.elements, other.elements)]
        return Vector(result)
    
    def __sub__(self, other: 'Vector') -> 'Vector':
        """Vector subtraction"""
        if self.dimension() != other.dimension():
            raise ValueError("Vectors must have the same dimension for subtraction")
        result = [a - b for a, b in zip(self.elements, other.elements)]
        return Vector(result)
    
    def __mul__(self, scalar: Union[int, float]) -> 'Vector':
        """Scalar multiplication"""
        result = [e * scalar for e in self.elements]
        return Vector(result)
    
    def __rmul__(self, scalar: Union[int, float]) -> 'Vector':
        """Right scalar multiplication"""
        return self.__mul__(scalar)
    
    def dot(self, other: 'Vector') -> float:
        """Dot product"""
        if self.dimension() != other.dimension():
            raise ValueError("Vectors must have the same dimension for dot product")
        return sum(a * b for a, b in zip(self.elements, other.elements))
    
    def cross(self, other: 'Vector') -> 'Vector':
        """Cross product (only for 3D vectors)"""
        if self.dimension() != 3 or other.dimension() != 3:
            raise ValueError("Cross product is only defined for 3D vectors")
        
        a, b = self.elements, other.elements
        result = [
            a[1] * b[2] - a[2] * b[1],
            a[2] * b[0] - a[0] * b[2],
            a[0] * b[1] - a[1] * b[0]
        ]
        return Vector(result)
    
    def magnitude(self) -> float:
        """Magnitude (Euclidean norm)"""
        return math.sqrt(sum(e * e for e in self.elements))
    
    def normalize(self) -> 'Vector':
        """Normalize vector"""
        mag = self.magnitude()
        if mag == 0:
            raise ValueError("Cannot normalize zero vector")
        return self * (1.0 / mag)
    
    def __getitem__(self, index: int) -> float:
        """Get element at index"""
        if index < 0 or index >= self.dimension():
            raise IndexError("Index out of bounds")
        return self.elements[index]
    
    def __setitem__(self, index: int, value: Union[int, float]) -> None:
        """Set element at index"""
        if index < 0 or index >= self.dimension():
            raise IndexError("Index out of bounds")
        self.elements[index] = float(value)
    
    def to_list(self) -> List[float]:
        """Convert to list"""
        return self.elements.copy()
    
    def __str__(self) -> str:
        """String representation"""
        return f"[{', '.join(f'{e:.4f}' for e in self.elements)}]"
    
    def __repr__(self) -> str:
        """Representation"""
        return f"Vector({self.elements})"


class Matrix:
    """Matrix class for linear algebra operations"""
    
    def __init__(self, rows: List[List[Union[int, float]]]):
        if not rows or not isinstance(rows, (list, tuple)):
            raise ValueError("Rows must be a non-empty list")
        
        self.rows = [[float(e) for e in row] for row in rows]
        self.rows_count = len(rows)
        self.cols_count = len(rows[0]) if rows else 0
        
        # Validate matrix dimensions
        for i, row in enumerate(rows):
            if not isinstance(row, (list, tuple)):
                raise ValueError(f"Row {i} must be a list")
            if len(row) != self.cols_count:
                raise ValueError("All rows must have the same number of columns")
    
    def dimensions(self) -> Tuple[int, int]:
        """Get matrix dimensions"""
        return (self.rows_count, self.cols_count)
    
    def __add__(self, other: 'Matrix') -> 'Matrix':
        """Matrix addition"""
        if (self.rows_count != other.rows_count or 
            self.cols_count != other.cols_count):
            raise ValueError("Matrices must have the same dimensions for addition")
        
        result = []
        for i in range(self.rows_count):
            row = [a + b for a, b in zip(self.rows[i], other.rows[i])]
            result.append(row)
        return Matrix(result)
    
    def __sub__(self, other: 'Matrix') -> 'Matrix':
        """Matrix subtraction"""
        if (self.rows_count != other.rows_count or 
            self.cols_count != other.cols_count):
            raise ValueError("Matrices must have the same dimensions for subtraction")
        
        result = []
        for i in range(self.rows_count):
            row = [a - b for a, b in zip(self.rows[i], other.rows[i])]
            result.append(row)
        return Matrix(result)
    
    def __mul__(self, scalar: Union[int, float]) -> 'Matrix':
        """Scalar multiplication"""
        result = []
        for i in range(self.rows_count):
            row = [e * scalar for e in self.rows[i]]
            result.append(row)
        return Matrix(result)
    
    def __rmul__(self, scalar: Union[int, float]) -> 'Matrix':
        """Right scalar multiplication"""
        return self.__mul__(scalar)
    
    def __matmul__(self, other: 'Matrix') -> 'Matrix':
        """Matrix multiplication"""
        if self.cols_count != other.rows_count:
            raise ValueError("Number of columns in first matrix must equal number of rows in second matrix")
        
        result = []
        for i in range(self.rows_count):
            row = []
            for j in range(other.cols_count):
                sum_val = sum(self.rows[i][k] * other.rows[k][j] for k in range(self.cols_count))
                row.append(sum_val)
            result.append(row)
        return Matrix(result)
    
    def transpose(self) -> 'Matrix':
        """Transpose matrix"""
        result = []
        for j in range(self.cols_count):
            row = [self.rows[i][j] for i in range(self.rows_count)]
            result.append(row)
        return Matrix(result)
    
    def __getitem__(self, key: Tuple[int, int]) -> float:
        """Get element at position (i, j)"""
        i, j = key
        if i < 0 or i >= self.rows_count or j < 0 or j >= self.cols_count:
            raise IndexError("Index out of bounds")
        return self.rows[i][j]
    
    def __setitem__(self, key: Tuple[int, int], value: Union[int, float]) -> None:
        """Set element at position (i, j)"""
        i, j = key
        if i < 0 or i >= self.rows_count or j < 0 or j >= self.cols_count:
            raise IndexError("Index out of bounds")
        self.rows[i][j] = float(value)
    
    def get_row(self, index: int) -> Vector:
        """Get row as vector"""
        if index < 0 or index >= self.rows_count:
            raise IndexError("Row index out of bounds")
        return Vector(self.rows[index])
    
    def get_column(self, index: int) -> Vector:
        """Get column as vector"""
        if index < 0 or index >= self.cols_count:
            raise IndexError("Column index out of bounds")
        column = [self.rows[i][index] for i in range(self.rows_count)]
        return Vector(column)
    
    @staticmethod
    def identity(size: int) -> 'Matrix':
        """Create identity matrix"""
        rows = []
        for i in range(size):
            row = [1.0 if i == j else 0.0 for j in range(size)]
            rows.append(row)
        return Matrix(rows)
    
    @staticmethod
    def zeros(rows: int, cols: int) -> 'Matrix':
        """Create zero matrix"""
        return Matrix([[0.0 for _ in range(cols)] for _ in range(rows)])
    
    @staticmethod
    def ones(rows: int, cols: int) -> 'Matrix':
        """Create matrix filled with ones"""
        return Matrix([[1.0 for _ in range(cols)] for _ in range(rows)])
    
    @staticmethod
    def diagonal(vector: Union[List[Union[int, float]], Vector]) -> 'Matrix':
        """Create diagonal matrix from vector"""
        if isinstance(vector, Vector):
            elements = vector.elements
        elif isinstance(vector, (list, tuple)):
            elements = [float(e) for e in vector]
        else:
            raise ValueError("Input must be a list or Vector")
        
        size = len(elements)
        rows = []
        for i in range(size):
            row = [elements[i] if i == j else 0.0 for j in range(size)]
            rows.append(row)
        return Matrix(rows)
    
    def to_list(self) -> List[List[float]]:
        """Convert to list of lists"""
        return [row.copy() for row in self.rows]
    
    def __str__(self) -> str:
        """String representation"""
        return '\n'.join([f"[{', '.join(f'{e:8.4f}' for e in row)}]" for row in self.rows])
    
    def __repr__(self) -> str:
        """Representation"""
        return f"Matrix({self.rows})"


class LinearAlgebra:
    """Advanced linear algebra operations"""
    
    @staticmethod
    def determinant(matrix: Matrix) -> float:
        """Calculate determinant (for square matrices)"""
        rows, cols = matrix.dimensions()
        if rows != cols:
            raise ValueError("Determinant is only defined for square matrices")
        
        if rows == 1:
            return matrix[0, 0]
        
        if rows == 2:
            return matrix[0, 0] * matrix[1, 1] - matrix[0, 1] * matrix[1, 0]
        
        # For larger matrices, use cofactor expansion
        det = 0.0
        for j in range(cols):
            det += matrix[0, j] * LinearAlgebra.cofactor(matrix, 0, j)
        
        return det
    
    @staticmethod
    def cofactor(matrix: Matrix, row: int, col: int) -> float:
        """Calculate cofactor"""
        sign = (-1) ** (row + col)
        minor = LinearAlgebra.minor(matrix, row, col)
        return sign * LinearAlgebra.determinant(minor)
    
    @staticmethod
    def minor(matrix: Matrix, remove_row: int, remove_col: int) -> Matrix:
        """Calculate minor (matrix with row and column removed)"""
        rows, cols = matrix.dimensions()
        minor_rows = []
        
        for i in range(rows):
            if i != remove_row:
                minor_row = []
                for j in range(cols):
                    if j != remove_col:
                        minor_row.append(matrix[i, j])
                minor_rows.append(minor_row)
        
        return Matrix(minor_rows)
    
    @staticmethod
    def inverse(matrix: Matrix) -> Matrix:
        """Calculate inverse (for square matrices)"""
        rows, cols = matrix.dimensions()
        if rows != cols:
            raise ValueError("Inverse is only defined for square matrices")
        
        det = LinearAlgebra.determinant(matrix)
        if abs(det) < 1e-10:
            raise ValueError("Matrix is singular and cannot be inverted")
        
        if rows == 1:
            return Matrix([[1.0 / matrix[0, 0]]])
        
        # Calculate adjugate matrix
        adjugate_rows = []
        for i in range(rows):
            adjugate_row = []
            for j in range(cols):
                cofactor = LinearAlgebra.cofactor(matrix, j, i)  # Note: transposed indices
                adjugate_row.append(cofactor)
            adjugate_rows.append(adjugate_row)
        
        adjugate = Matrix(adjugate_rows)
        return adjugate * (1.0 / det)
    
    @staticmethod
    def solve(matrix_a: Matrix, vector_b: Vector) -> Vector:
        """Solve linear system Ax = b using inverse"""
        rows, cols = matrix_a.dimensions()
        if rows != cols:
            raise ValueError("Matrix A must be square")
        
        if vector_b.dimension() != rows:
            raise ValueError("Vector b must have the same dimension as matrix A rows")
        
        a_inv = LinearAlgebra.inverse(matrix_a)
        b_matrix = Matrix([[e] for e in vector_b.elements])
        x_matrix = a_inv @ b_matrix
        
        return Vector([row[0] for row in x_matrix.rows])
    
    @staticmethod
    def eigen(matrix: Matrix) -> dict:
        """Calculate eigenvalues and eigenvectors (simple implementation for 2x2 matrices)"""
        rows, cols = matrix.dimensions()
        if rows != cols:
            raise ValueError("Eigenvalues are only defined for square matrices")
        
        if rows == 2:
            # For 2x2 matrix [[a, b], [c, d]]
            a, b = matrix[0, 0], matrix[0, 1]
            c, d = matrix[1, 0], matrix[1, 1]
            
            # Characteristic polynomial: λ² - (a+d)λ + (ad-bc) = 0
            trace = a + d
            det = a * d - b * c
            discriminant = trace * trace - 4 * det
            
            if discriminant < 0:
                # Complex eigenvalues
                real_part = trace / 2
                imag_part = math.sqrt(-discriminant) / 2
                return {
                    'eigenvalues': [
                        {'real': real_part, 'imag': imag_part},
                        {'real': real_part, 'imag': -imag_part}
                    ],
                    'eigenvectors': None  # Not implemented for complex case
                }
            else:
                # Real eigenvalues
                lambda1 = (trace + math.sqrt(discriminant)) / 2
                lambda2 = (trace - math.sqrt(discriminant)) / 2
                
                # Find eigenvectors
                eigenvector1 = LinearAlgebra._find_eigenvector(matrix, lambda1)
                eigenvector2 = LinearAlgebra._find_eigenvector(matrix, lambda2)
                
                return {
                    'eigenvalues': [lambda1, lambda2],
                    'eigenvectors': [eigenvector1, eigenvector2]
                }
        else:
            raise ValueError("Eigenvalue calculation only implemented for 2x2 matrices")
    
    @staticmethod
    def _find_eigenvector(matrix: Matrix, eigenvalue: float) -> Vector:
        """Helper method to find eigenvector for a given eigenvalue"""
        rows, _ = matrix.dimensions()
        # Create (A - λI)
        shifted = Matrix.identity(rows) * eigenvalue - matrix
        
        # Simple approach: assume first component is 1, solve for others
        # This is a simplified approach and may not work for all cases
        if abs(shifted[0, 0]) > 1e-10:
            # Solve for x2 in terms of x1 = 1
            x2 = -shifted[0, 0] / shifted[0, 1]
            return Vector([1, x2]).normalize()
        else:
            # Try another approach
            return Vector([1, 0])  # Simplified


def demonstrate_linear_algebra_library():
    """Demonstrate the linear algebra library"""
    print("Linear Algebra Library Capstone Project")
    print("=====================================")
    
    # Vector operations
    print("\n1. Vector Operations:")
    v1 = Vector([1, 2, 3])
    v2 = Vector([4, 5, 6])
    
    print(f"v1 = {v1}")
    print(f"v2 = {v2}")
    print(f"v1 + v2 = {v1 + v2}")
    print(f"v1 - v2 = {v1 - v2}")
    print(f"v1 * 2 = {v1 * 2}")
    print(f"v1 · v2 = {v1.dot(v2)}")
    print(f"|v1| = {v1.magnitude():.4f}")
    print(f"normalize(v1) = {v1.normalize()}")
    
    # 3D vector cross product
    v3 = Vector([1, 0, 0])
    v4 = Vector([0, 1, 0])
    print(f"v3 × v4 = {v3.cross(v4)}")
    
    # Matrix operations
    print("\n2. Matrix Operations:")
    m1 = Matrix([
        [1, 2, 3],
        [4, 5, 6]
    ])
    
    m2 = Matrix([
        [7, 8],
        [9, 10],
        [11, 12]
    ])
    
    print("Matrix m1:")
    print(m1)
    print("Matrix m2:")
    print(m2)
    print("m1 @ m2:")
    print(m1 @ m2)
    
    # Square matrix operations
    print("\n3. Square Matrix Operations:")
    square_matrix = Matrix([
        [4, 2],
        [1, 3]
    ])
    
    print("Square matrix A:")
    print(square_matrix)
    print(f"Determinant of A: {LinearAlgebra.determinant(square_matrix)}")
    
    try:
        inv_a = LinearAlgebra.inverse(square_matrix)
        print("Inverse of A:")
        print(inv_a)
        
        # Verify inverse: A * A^(-1) = I
        product = square_matrix @ inv_a
        print("A @ A^(-1) (should be identity):")
        print(product)
    except ValueError as e:
        print(f"Error computing inverse: {e}")
    
    # Solving linear system Ax = b
    print("\n4. Solving Linear System Ax = b:")
    A = Matrix([
        [2, 1],
        [1, -1]
    ])
    
    b = Vector([5, 1])
    
    print("A:")
    print(A)
    print(f"b = {b}")
    
    try:
        x = LinearAlgebra.solve(A, b)
        print(f"Solution x = {x}")
        
        # Verify solution: A * x should equal b
        Ax = A @ Matrix([[e] for e in x.elements])
        result = Vector([row[0] for row in Ax.rows])
        print(f"A @ x = {result}")
        verified = all(abs(result[i] - b[i]) < 1e-10 for i in range(b.dimension()))
        print(f"Verified: {verified}")
    except ValueError as e:
        print(f"Error solving system: {e}")
    
    # Eigenvalues and eigenvectors
    print("\n5. Eigenvalues and Eigenvectors:")
    eigen_matrix = Matrix([
        [4, -2],
        [1, 1]
    ])
    
    print("Matrix for eigenvalue computation:")
    print(eigen_matrix)
    
    try:
        eigen_result = LinearAlgebra.eigen(eigen_matrix)
        eigenvalues = eigen_result['eigenvalues']
        if isinstance(eigenvalues[0], dict):
            # Complex eigenvalues
            print(f"Eigenvalues: {eigenvalues}")
        else:
            # Real eigenvalues
            print(f"Eigenvalues: {[f'{val:.4f}' for val in eigenvalues]}")
            if eigen_result['eigenvectors']:
                eigenvectors = eigen_result['eigenvectors']
                print(f"Eigenvectors: {[str(v) for v in eigenvectors]}")
    except ValueError as e:
        print(f"Error computing eigenvalues: {e}")
    
    # Special matrices
    print("\n6. Special Matrices:")
    print("3x3 Identity matrix:")
    print(Matrix.identity(3))
    
    print("2x4 Zero matrix:")
    print(Matrix.zeros(2, 4))
    
    print("3x3 Matrix of ones:")
    print(Matrix.ones(3, 3))
    
    diag_vector = Vector([1, 2, 3])
    print("Diagonal matrix from vector [1, 2, 3]:")
    print(Matrix.diagonal(diag_vector))


if __name__ == "__main__":
    demonstrate_linear_algebra_library()