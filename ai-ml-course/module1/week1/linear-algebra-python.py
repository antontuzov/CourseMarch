"""
Linear Algebra Examples for AI/ML Course
Week 1: Linear Algebra for AI
"""

import numpy as np
from scipy.linalg import eig, svd


class LinearAlgebraExamples:
    """Examples of linear algebra operations for AI/ML"""
    
    @staticmethod
    def vector_operations():
        """Demonstrate vector operations"""
        # Create vectors
        v1 = np.array([1, 2, 3])
        v2 = np.array([4, 5, 6])
        
        print("Vector Operations:")
        print(f"v1 = {v1}")
        print(f"v2 = {v2}")
        
        # Vector addition
        v_add = v1 + v2
        print(f"v1 + v2 = {v_add}")
        
        # Vector subtraction
        v_sub = v1 - v2
        print(f"v1 - v2 = {v_sub}")
        
        # Scalar multiplication
        v_scalar = v1 * 3
        print(f"v1 * 3 = {v_scalar}")
        
        # Dot product
        v_dot = np.dot(v1, v2)
        print(f"v1 · v2 = {v_dot}")
        
        # Magnitude
        v_mag = np.linalg.norm(v1)
        print(f"|v1| = {v_mag}")
        
        # Normalize
        v_norm = v1 / np.linalg.norm(v1)
        print(f"normalized v1 = {v_norm}")
        
        print("-" * 40)
    
    @staticmethod
    def matrix_operations():
        """Demonstrate matrix operations"""
        # Create matrices
        A = np.array([[1, 2], [3, 4]])
        B = np.array([[5, 6], [7, 8]])
        
        print("Matrix Operations:")
        print(f"A = \n{A}")
        print(f"B = \n{B}")
        
        # Matrix addition
        M_add = A + B
        print(f"A + B = \n{M_add}")
        
        # Matrix subtraction
        M_sub = A - B
        print(f"A - B = \n{M_sub}")
        
        # Scalar multiplication
        M_scalar = A * 3
        print(f"A * 3 = \n{M_scalar}")
        
        # Matrix multiplication
        M_mult = np.dot(A, B)
        print(f"A * B = \n{M_mult}")
        
        # Transpose
        A_transpose = A.T
        print(f"A^T = \n{A_transpose}")
        
        # Determinant
        det_A = np.linalg.det(A)
        print(f"det(A) = {det_A}")
        
        # Inverse
        try:
            A_inv = np.linalg.inv(A)
            print(f"A^(-1) = \n{A_inv}")
        except np.linalg.LinAlgError:
            print("Matrix A is not invertible")
        
        print("-" * 40)
    
    @staticmethod
    def solve_linear_system():
        """Solve system of linear equations Ax = b"""
        # Define system:
        # 2x + 3y = 7
        # x - y = 1
        
        A = np.array([[2, 3], [1, -1]])
        b = np.array([7, 1])
        
        print("Solving Linear System Ax = b:")
        print(f"A = \n{A}")
        print(f"b = {b}")
        
        # Solve using numpy
        x = np.linalg.solve(A, b)
        print(f"Solution x = {x}")
        
        # Verify solution
        verification = np.dot(A, x)
        print(f"A * x = {verification}")
        print(f"b = {b}")
        print(f"Verified: {np.allclose(verification, b)}")
        
        print("-" * 40)
    
    @staticmethod
    def eigenvalue_decomposition():
        """Compute eigenvalues and eigenvectors"""
        # Create a symmetric matrix
        A = np.array([[4, 2], [2, 3]])
        
        print("Eigenvalue Decomposition:")
        print(f"A = \n{A}")
        
        # Compute eigenvalues and eigenvectors
        result = eig(A)
        eigenvalues: np.ndarray = np.asarray(result[0])
        eigenvectors: np.ndarray = np.asarray(result[1])
        print(f"Eigenvalues: {eigenvalues}")
        print(f"Eigenvectors: \n{eigenvectors}")
        
        # Verify: A * v = λ * v
        print("Verification (A * v = λ * v):")
        for i in range(len(eigenvalues)):
            Av = np.dot(A, eigenvectors[:, i])
            lambda_v = eigenvalues[i] * eigenvectors[:, i]
            print(f"  For eigenvalue {eigenvalues[i]:.3f}:")
            print(f"    A*v = {Av}")
            print(f"    λ*v = {lambda_v}")
            print(f"    Equal: {np.allclose(Av, lambda_v)}")
        
        print("-" * 40)
    
    @staticmethod
    def singular_value_decomposition():
        """Perform Singular Value Decomposition"""
        # Create a matrix
        A = np.array([[1, 2, 3], [4, 5, 6], [7, 8, 9]])
        
        print("Singular Value Decomposition (SVD):")
        print(f"A = \n{A}")
        
        # Perform SVD
        U, s, Vt = svd(A)
        
        print(f"U = \n{U}")
        print(f"Singular values = {s}")
        print(f"V^T = \n{Vt}")
        
        # Reconstruct original matrix
        S = np.zeros((U.shape[1], Vt.shape[0]))
        np.fill_diagonal(S, s)
        A_reconstructed = np.dot(U, np.dot(S, Vt))
        
        print(f"Reconstructed A = \n{A_reconstructed}")
        print(f"Reconstruction error: {np.linalg.norm(A - A_reconstructed)}")
        
        print("-" * 40)


def main():
    """Run all linear algebra examples"""
    print("Linear Algebra for AI/ML - Python Examples")
    print("=" * 50)
    
    # Run all examples
    LinearAlgebraExamples.vector_operations()
    LinearAlgebraExamples.matrix_operations()
    LinearAlgebraExamples.solve_linear_system()
    LinearAlgebraExamples.eigenvalue_decomposition()
    LinearAlgebraExamples.singular_value_decomposition()


if __name__ == "__main__":
    main()