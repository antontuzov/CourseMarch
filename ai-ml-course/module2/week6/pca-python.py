"""
Principal Component Analysis (PCA) Implementation with Scikit-learn
Week 6: Unsupervised Learning
"""

import numpy as np
import matplotlib.pyplot as plt
from sklearn.decomposition import PCA
from sklearn.datasets import make_classification
from sklearn.preprocessing import StandardScaler
import seaborn as sns


class PCADemo:
    """PCA demonstrations"""
    
    @staticmethod
    def generate_data(n_samples=1000, n_features=10):
        """Generate sample PCA data"""
        np.random.seed(42)
        data = make_classification(n_samples=n_samples, n_features=n_features, 
                                 n_informative=5, n_redundant=3, n_clusters_per_class=1,
                                 random_state=42)
        X = data[0]
        return X
    
    @staticmethod
    def basic_pca():
        """Basic PCA example"""
        print("Basic PCA Example:")
        print("-" * 15)
        
        # Generate data
        X = PCADemo.generate_data(1000, 10)
        
        # Standardize features (recommended for PCA)
        scaler = StandardScaler()
        X_scaled = scaler.fit_transform(X)
        
        # Create and train PCA model
        pca = PCA(n_components=2)
        X_pca = pca.fit_transform(X_scaled)
        
        print(f"Original data shape: {X.shape}")  # type: ignore
        print(f"Transformed data shape: {X_pca.shape}")  # type: ignore
        print(f"Number of components: {pca.n_components_}")
        
        # Explained variance
        print("\nExplained Variance:")
        for i, (var, ratio) in enumerate(zip(pca.explained_variance_, pca.explained_variance_ratio_)):
            print(f"  PC {i+1}: {var:.5f} ({ratio*100:.2f}%)")
        
        total_variance = np.sum(pca.explained_variance_ratio_)
        print(f"  Total explained variance: {total_variance*100:.2f}%")
        
        # Principal components
        print("\nPrincipal Components (Eigenvectors):")
        for i, component in enumerate(pca.components_):
            print(f"  PC {i+1}: {[f'{val:.5f}' for val in component]}")
        
        return pca, scaler, X_scaled, X_pca
    
    @staticmethod
    def variance_explained_plot():
        """Plot explained variance by number of components"""
        print("\n\nExplained Variance Analysis:")
        print("-" * 25)
        
        # Generate data
        X = PCADemo.generate_data(1000, 10)
        
        # Standardize features
        scaler = StandardScaler()
        X_scaled = scaler.fit_transform(X)
        
        # Fit PCA with all components
        pca_full = PCA()
        pca_full.fit(X_scaled)
        
        # Calculate cumulative variance
        cumsum_variance = np.cumsum(pca_full.explained_variance_ratio_)
        
        # Plot
        plt.figure(figsize=(12, 4))
        
        # Individual explained variance
        plt.subplot(1, 2, 1)
        plt.bar(range(1, len(pca_full.explained_variance_ratio_) + 1), 
                pca_full.explained_variance_ratio_)
        plt.xlabel('Principal Component')
        plt.ylabel('Explained Variance Ratio')
        plt.title('Explained Variance by Component')
        plt.grid(True, alpha=0.3)
        
        # Cumulative explained variance
        plt.subplot(1, 2, 2)
        plt.plot(range(1, len(cumsum_variance) + 1), cumsum_variance, 'bo-')
        plt.axhline(y=0.95, color='r', linestyle='--', label='95% Variance')
        plt.xlabel('Number of Components')
        plt.ylabel('Cumulative Explained Variance Ratio')
        plt.title('Cumulative Explained Variance')
        plt.legend()
        plt.grid(True, alpha=0.3)
        
        plt.tight_layout()
        plt.show()
        
        # Find number of components for 95% variance
        n_components_95 = np.argmax(cumsum_variance >= 0.95) + 1
        print(f"Number of components to explain 95% variance: {n_components_95}")
        
        return n_components_95, cumsum_variance
    
    @staticmethod
    def reconstruction_error():
        """Analyze reconstruction error"""
        print("\n\nReconstruction Error Analysis:")
        print("-" * 30)
        
        # Generate data
        X = PCADemo.generate_data(1000, 10)
        
        # Standardize features
        scaler = StandardScaler()
        X_scaled = scaler.fit_transform(X)
        
        # Test different numbers of components
        n_components_range = range(1, X.shape[1] + 1)  # type: ignore
        reconstruction_errors = []
        
        for n in n_components_range:
            # Fit PCA
            pca = PCA(n_components=n)
            X_pca = pca.fit_transform(X_scaled)
            
            # Reconstruct data
            X_reconstructed = pca.inverse_transform(X_pca)
            
            # Calculate reconstruction error (MSE)
            mse = np.mean((X_scaled - X_reconstructed) ** 2)
            reconstruction_errors.append(mse)
            
            print(f"  n_components={n}: Reconstruction MSE = {mse:.5f}")
        
        # Plot reconstruction error
        plt.figure(figsize=(8, 5))
        plt.plot(n_components_range, reconstruction_errors, 'go-')
        plt.xlabel('Number of Components')
        plt.ylabel('Reconstruction Error (MSE)')
        plt.title('PCA Reconstruction Error')
        plt.grid(True, alpha=0.3)
        plt.show()
        
        return n_components_range, reconstruction_errors


def visualize_pca(X_pca, title):
    """Visualize PCA results"""
    plt.figure(figsize=(10, 8))
    
    # Scatter plot of first two principal components
    plt.scatter(X_pca[:, 0], X_pca[:, 1], alpha=0.7)
    plt.xlabel('First Principal Component')
    plt.ylabel('Second Principal Component')
    plt.title(title)
    plt.grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.show()


def demonstrate_pca():
    """Demonstrate PCA concepts"""
    # Basic PCA
    pca, scaler, X_scaled, X_pca = PCADemo.basic_pca()
    
    # Variance explained analysis
    PCADemo.variance_explained_plot()
    
    # Reconstruction error analysis
    PCADemo.reconstruction_error()
    
    # Visualize results
    visualize_pca(X_pca, "PCA: First Two Principal Components")


if __name__ == "__main__":
    demonstrate_pca()
