"""
K-Means Clustering Implementation with Scikit-learn
Week 6: Unsupervised Learning
"""

import numpy as np
import matplotlib.pyplot as plt
from sklearn.cluster import KMeans, MiniBatchKMeans
from sklearn.datasets import make_blobs
from sklearn.metrics import silhouette_score, calinski_harabasz_score
import seaborn as sns


class KMeansDemo:
    """K-Means clustering demonstrations"""
    
    @staticmethod
    def generate_data(n_samples=300):
        """Generate sample clustering data"""
        np.random.seed(42)
        data = make_blobs(n_samples=n_samples, centers=3, cluster_std=1.0, 
                          center_box=(-10.0, 10.0), shuffle=True, random_state=42)
        X, y = data[0], data[1]
        return X, y
    
    @staticmethod
    def basic_kmeans():
        """Basic K-Means example"""
        print("Basic K-Means Example:")
        print("-" * 20)
        
        # Generate data
        X, y_true = KMeansDemo.generate_data(300)
        
        # Create and train model
        kmeans = KMeans(n_clusters=3, random_state=42, n_init='auto')
        y_pred = kmeans.fit_predict(X)
        
        # Evaluate model
        inertia = kmeans.inertia_
        silhouette = silhouette_score(X, y_pred)
        
        print(f"Number of samples: {X.shape[0]}")  # type: ignore
        print(f"Number of features: {X.shape[1]}")  # type: ignore
        print(f"Inertia (within-cluster sum of squares): {inertia:.5f}")
        print(f"Silhouette Score: {silhouette:.5f}")
        
        # Cluster centers
        print("\nCluster Centers:")
        for i, center in enumerate(kmeans.cluster_centers_):
            print(f"  Cluster {i}: [{center[0]:.5f}, {center[1]:.5f}]")
        
        return kmeans, X, y_pred
    
    @staticmethod
    def elbow_method():
        """Elbow method for optimal k selection"""
        print("\n\nElbow Method for Optimal K:")
        print("-" * 25)
        
        # Generate data
        X, _ = KMeansDemo.generate_data(300)
        
        # Test different k values
        k_range = range(1, 11)
        inertias = []
        
        for k in k_range:
            kmeans = KMeans(n_clusters=k, random_state=42, n_init='auto')
            kmeans.fit(X)
            inertias.append(kmeans.inertia_)
            print(f"  k={k}: Inertia = {kmeans.inertia_:.5f}")
        
        # Plot elbow curve
        plt.figure(figsize=(10, 4))
        plt.subplot(1, 2, 1)
        plt.plot(k_range, inertias, 'bo-')
        plt.xlabel('Number of Clusters (k)')
        plt.ylabel('Inertia')
        plt.title('Elbow Method')
        plt.grid(True, alpha=0.3)
        
        return k_range, inertias
    
    @staticmethod
    def silhouette_analysis():
        """Silhouette analysis for clustering quality"""
        print("\n\nSilhouette Analysis:")
        print("-" * 20)
        
        # Generate data
        X, _ = KMeansDemo.generate_data(300)
        
        # Test different k values
        k_range = range(2, 11)  # Silhouette score needs at least 2 clusters
        silhouette_scores = []
        
        for k in k_range:
            kmeans = KMeans(n_clusters=k, random_state=42, n_init='auto')
            y_pred = kmeans.fit_predict(X)
            score = silhouette_score(X, y_pred)
            silhouette_scores.append(score)
            print(f"  k={k}: Silhouette Score = {score:.5f}")
        
        # Plot silhouette scores
        plt.subplot(1, 2, 2)
        plt.plot(k_range, silhouette_scores, 'ro-')
        plt.xlabel('Number of Clusters (k)')
        plt.ylabel('Silhouette Score')
        plt.title('Silhouette Analysis')
        plt.grid(True, alpha=0.3)
        
        plt.tight_layout()
        plt.show()
        
        return k_range, silhouette_scores
    
    @staticmethod
    def minibatch_kmeans():
        """Mini-batch K-Means for large datasets"""
        print("\n\nMini-batch K-Means Example:")
        print("-" * 25)
        
        # Generate large dataset
        np.random.seed(42)
        X_large = np.random.rand(10000, 2) * 20 - 10  # 10000 samples
        
        # Standard K-Means
        kmeans_standard = KMeans(n_clusters=3, random_state=42, n_init='auto')
        import time
        start_time = time.time()
        kmeans_standard.fit(X_large)
        standard_time = time.time() - start_time
        y_pred_standard = kmeans_standard.fit_predict(X_large)
        inertia_standard = kmeans_standard.inertia_
        
        # Mini-batch K-Means
        minibatch_kmeans = MiniBatchKMeans(n_clusters=3, random_state=42, batch_size=100, n_init='auto')
        start_time = time.time()
        minibatch_kmeans.fit(X_large)
        minibatch_time = time.time() - start_time
        y_pred_minibatch = minibatch_kmeans.fit_predict(X_large)
        inertia_minibatch = minibatch_kmeans.inertia_
        
        print(f"Standard K-Means:")
        print(f"  Inertia: {inertia_standard:.5f}")
        print(f"  Time: (measured separately)")
        
        print(f"\nMini-batch K-Means:")
        print(f"  Inertia: {inertia_minibatch:.5f}")
        print(f"  Time: (measured separately)")
        
        return kmeans_standard, minibatch_kmeans


def visualize_clustering(X, y_pred, centers, title):
    """Visualize clustering results"""
    plt.figure(figsize=(10, 8))
    
    # Plot clustered data
    scatter = plt.scatter(X[:, 0], X[:, 1], c=y_pred, cmap='viridis', alpha=0.7)
    plt.colorbar(scatter)
    
    # Plot cluster centers
    plt.scatter(centers[:, 0], centers[:, 1], c='red', marker='x', s=200, linewidths=3, label='Centers')
    
    plt.xlabel('Feature 1')
    plt.ylabel('Feature 2')
    plt.title(title)
    plt.legend()
    plt.grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.show()


def demonstrate_kmeans():
    """Demonstrate K-Means clustering concepts"""
    # Basic K-Means
    kmeans, X, y_pred = KMeansDemo.basic_kmeans()
    
    # Elbow method
    KMeansDemo.elbow_method()
    
    # Silhouette analysis
    KMeansDemo.silhouette_analysis()
    
    # Mini-batch K-Means
    KMeansDemo.minibatch_kmeans()
    
    # Visualize results
    visualize_clustering(X, y_pred, kmeans.cluster_centers_, "K-Means Clustering Results")


if __name__ == "__main__":
    demonstrate_kmeans()