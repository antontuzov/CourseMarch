"""
K-Nearest Neighbors (KNN) Implementation with Scikit-learn
Week 5: Supervised Learning II
"""

import numpy as np
import matplotlib.pyplot as plt
from sklearn.neighbors import KNeighborsClassifier
from sklearn.model_selection import train_test_split, cross_val_score, GridSearchCV
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from sklearn.preprocessing import StandardScaler
import seaborn as sns


class KNNDemo:
    """KNN demonstrations"""
    
    @staticmethod
    def generate_data(n_samples=1000):
        """Generate sample classification data"""
        np.random.seed(42)
        X = np.random.rand(n_samples, 2) * 10  # Two features
        
        # Create circular decision boundaries
        y = np.zeros(n_samples)
        # Circle around (3,3)
        y[(X[:, 0] - 3)**2 + (X[:, 1] - 3)**2 < 4] = 0
        # Circle around (7,7)
        y[(X[:, 0] - 7)**2 + (X[:, 1] - 7)**2 < 4] = 1
        # Rest
        y[y == 0] = 2
        
        return X, y
    
    @staticmethod
    def basic_knn():
        """Basic KNN example"""
        print("Basic KNN Example:")
        print("-" * 20)
        
        # Generate data
        X, y = KNNDemo.generate_data(1000)
        
        # Split data
        X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
        
        # Scale features (important for KNN)
        scaler = StandardScaler()
        X_train_scaled = scaler.fit_transform(X_train)
        X_test_scaled = scaler.transform(X_test)
        
        # Create and train model
        model = KNeighborsClassifier(n_neighbors=5)
        model.fit(X_train_scaled, y_train)
        
        # Make predictions
        y_pred = model.predict(X_test_scaled)
        
        # Evaluate model
        accuracy = accuracy_score(y_test, y_pred)
        
        print(f"Training samples: {X_train.shape[0]}")  # type: ignore
        print(f"Test samples: {X_test.shape[0]}")  # type: ignore
        print(f"Accuracy: {accuracy:.5f}")
        
        # Detailed classification report
        print("\nClassification Report:")
        print(classification_report(y_test, y_pred))
        
        return model, scaler, X_test_scaled, y_test, y_pred
    
    @staticmethod
    def different_k_values():
        """Test different k values"""
        print("\n\nTesting Different K Values:")
        print("-" * 25)
        
        # Generate data
        X, y = KNNDemo.generate_data(1000)
        
        # Split data
        X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
        
        # Scale features
        scaler = StandardScaler()
        X_train_scaled = scaler.fit_transform(X_train)
        X_test_scaled = scaler.transform(X_test)
        
        # Test different k values
        k_values = [1, 3, 5, 7, 9, 11, 15, 21]
        accuracies = []
        
        for k in k_values:
            model = KNeighborsClassifier(n_neighbors=k)
            model.fit(X_train_scaled, y_train)
            accuracy = accuracy_score(y_test, model.predict(X_test_scaled))
            accuracies.append(accuracy)
            print(f"  k={k}: Accuracy = {accuracy:.5f}")
        
        return k_values, accuracies
    
    @staticmethod
    def different_distance_metrics():
        """Test different distance metrics"""
        print("\n\nTesting Different Distance Metrics:")
        print("-" * 35)
        
        # Generate data
        X, y = KNNDemo.generate_data(1000)
        
        # Split data
        X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
        
        # Scale features
        scaler = StandardScaler()
        X_train_scaled = scaler.fit_transform(X_train)
        X_test_scaled = scaler.transform(X_test)
        
        # Test different distance metrics
        metrics = ['euclidean', 'manhattan', 'chebyshev', 'minkowski']
        accuracies = []
        
        for metric in metrics:
            if metric == 'minkowski':
                model = KNeighborsClassifier(n_neighbors=5, metric=metric, p=3)
            else:
                model = KNeighborsClassifier(n_neighbors=5, metric=metric)
            model.fit(X_train_scaled, y_train)
            accuracy = accuracy_score(y_test, model.predict(X_test_scaled))
            accuracies.append(accuracy)
            print(f"  {metric}: Accuracy = {accuracy:.5f}")
        
        return metrics, accuracies
    
    @staticmethod
    def cross_validation():
        """Cross-validation example"""
        print("\n\nCross-Validation Example:")
        print("-" * 25)
        
        # Generate data
        X, y = KNNDemo.generate_data(1000)
        
        # Scale features
        scaler = StandardScaler()
        X_scaled = scaler.fit_transform(X)
        
        # Create model
        model = KNeighborsClassifier(n_neighbors=5)
        
        # Perform cross-validation
        cv_scores = cross_val_score(model, X_scaled, y, cv=5, scoring='accuracy')
        
        print(f"Cross-validation accuracy scores: {[f'{score:.5f}' for score in cv_scores]}")
        print(f"Mean CV accuracy: {cv_scores.mean():.5f} (+/- {cv_scores.std() * 2:.5f})")
        
        return cv_scores
    
    @staticmethod
    def hyperparameter_tuning():
        """Hyperparameter tuning with GridSearchCV"""
        print("\n\nHyperparameter Tuning with GridSearchCV:")
        print("-" * 40)
        
        # Generate data
        X, y = KNNDemo.generate_data(1000)
        
        # Scale features
        scaler = StandardScaler()
        X_scaled = scaler.fit_transform(X)
        
        # Define parameter grid
        param_grid = {
            'n_neighbors': [3, 5, 7, 9, 11],
            'weights': ['uniform', 'distance'],
            'metric': ['euclidean', 'manhattan']
        }
        
        # Create model
        knn = KNeighborsClassifier()
        
        # Perform grid search
        grid_search = GridSearchCV(knn, param_grid, cv=5, scoring='accuracy', n_jobs=-1)
        grid_search.fit(X_scaled, y)
        
        print(f"Best parameters: {grid_search.best_params_}")
        print(f"Best cross-validation score: {grid_search.best_score_:.5f}")
        
        return grid_search.best_estimator_, grid_search.best_params_


def visualize_knn_results(X, y, model, scaler):
    """Visualize KNN results"""
    plt.figure(figsize=(15, 5))
    
    # Plot original data
    plt.subplot(1, 3, 1)
    scatter = plt.scatter(X[:, 0], X[:, 1], c=y, cmap='viridis', alpha=0.7)
    plt.xlabel('Feature 1')
    plt.ylabel('Feature 2')
    plt.title('Original Data')
    plt.colorbar(scatter)
    
    # Plot decision boundaries
    plt.subplot(1, 3, 2)
    h = 0.5
    x_min, x_max = X[:, 0].min() - 1, X[:, 0].max() + 1
    y_min, y_max = X[:, 1].min() - 1, X[:, 1].max() + 1
    xx, yy = np.meshgrid(np.arange(x_min, x_max, h),
                         np.arange(y_min, y_max, h))
    
    # Scale the mesh grid
    grid_points = np.c_[xx.ravel(), yy.ravel()]
    grid_points_scaled = scaler.transform(grid_points)
    
    Z = model.predict(grid_points_scaled)
    Z = Z.reshape(xx.shape)
    
    plt.contourf(xx, yy, Z, alpha=0.3, cmap='viridis')
    scatter = plt.scatter(X[:, 0], X[:, 1], c=y, cmap='viridis', alpha=0.7)
    plt.xlabel('Feature 1')
    plt.ylabel('Feature 2')
    plt.title('KNN Predictions')
    plt.colorbar(scatter)
    
    # Plot k values comparison
    plt.subplot(1, 3, 3)
    k_values, accuracies = [1, 3, 5, 7, 9, 11, 15, 21], []
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
    scaler_local = StandardScaler()
    X_train_scaled = scaler_local.fit_transform(X_train)
    X_test_scaled = scaler_local.transform(X_test)
    
    for k in k_values:
        model_local = KNeighborsClassifier(n_neighbors=k)
        model_local.fit(X_train_scaled, y_train)
        accuracy = accuracy_score(y_test, model_local.predict(X_test_scaled))
        accuracies.append(accuracy)
    
    plt.plot(k_values, accuracies, marker='o')
    plt.xlabel('K Value')
    plt.ylabel('Accuracy')
    plt.title('KNN Performance vs K Value')
    plt.grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.show()


def demonstrate_knn():
    """Demonstrate KNN concepts"""
    # Basic KNN
    model, scaler, X_test, y_test, y_pred = KNNDemo.basic_knn()
    
    # Different k values
    KNNDemo.different_k_values()
    
    # Different distance metrics
    KNNDemo.different_distance_metrics()
    
    # Cross-validation
    KNNDemo.cross_validation()
    
    # Hyperparameter tuning
    best_model, best_params = KNNDemo.hyperparameter_tuning()
    
    # Generate data for visualization
    X, y = KNNDemo.generate_data(500)
    
    # Visualize results
    visualize_knn_results(X, y, model, scaler)


if __name__ == "__main__":
    demonstrate_knn()