"""
Decision Tree Implementation with Scikit-learn
Week 5: Supervised Learning II
"""

import numpy as np
import matplotlib.pyplot as plt
from sklearn.tree import DecisionTreeClassifier, plot_tree
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
import seaborn as sns


class DecisionTreeDemo:
    """Decision tree demonstrations"""
    
    @staticmethod
    def generate_data(n_samples=1000):
        """Generate sample classification data"""
        np.random.seed(42)
        X = np.random.rand(n_samples, 2) * 10  # Two features
        
        # Create decision boundaries
        y = np.zeros(n_samples)
        y[(X[:, 0] < 3) & (X[:, 1] < 3)] = 0
        y[(X[:, 0] > 7) & (X[:, 1] > 7)] = 1
        y[(X[:, 0] > 5) & (X[:, 1] < 5)] = 2
        
        # Random assignment for overlapping regions
        mask = (y == 0) & ~((X[:, 0] < 3) & (X[:, 1] < 3)) & ~((X[:, 0] > 7) & (X[:, 1] > 7)) & ~((X[:, 0] > 5) & (X[:, 1] < 5))
        y[mask] = np.random.choice([0, 1, 2], np.sum(mask))
        
        return X, y
    
    @staticmethod
    def basic_decision_tree():
        """Basic decision tree example"""
        print("Basic Decision Tree Example:")
        print("-" * 30)
        
        # Generate data
        X, y = DecisionTreeDemo.generate_data(1000)
        
        # Split data
        X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
        
        # Create and train model
        model = DecisionTreeClassifier(max_depth=5, min_samples_split=2, min_samples_leaf=1, random_state=42)
        model.fit(X_train, y_train)
        
        # Make predictions
        y_pred = model.predict(X_test)
        
        # Evaluate model
        accuracy = accuracy_score(y_test, y_pred)
        
        print(f"Training samples: {X_train.shape[0]}")  # type: ignore
        print(f"Test samples: {X_test.shape[0]}")  # type: ignore
        print(f"Accuracy: {accuracy:.5f}")
        
        # Detailed classification report
        print("\nClassification Report:")
        print(classification_report(y_test, y_pred))
        
        return model, X_test, y_test, y_pred
    
    @staticmethod
    def random_forest():
        """Random forest example"""
        print("\n\nRandom Forest Example:")
        print("-" * 20)
        
        # Generate data
        X, y = DecisionTreeDemo.generate_data(1000)
        
        # Split data
        X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
        
        # Create and train models
        # Single decision tree
        dt_model = DecisionTreeClassifier(max_depth=5, random_state=42)
        dt_model.fit(X_train, y_train)
        dt_accuracy = accuracy_score(y_test, dt_model.predict(X_test))
        
        # Random forest
        rf_model = RandomForestClassifier(n_estimators=10, max_depth=5, random_state=42)
        rf_model.fit(X_train, y_train)
        rf_accuracy = accuracy_score(y_test, rf_model.predict(X_test))
        
        print(f"Decision Tree Accuracy: {dt_accuracy:.5f}")
        print(f"Random Forest Accuracy: {rf_accuracy:.5f}")
        
        # Feature importance
        print("\nFeature Importance (Random Forest):")
        for i, importance in enumerate(rf_model.feature_importances_):
            print(f"  Feature {i+1}: {importance:.5f}")
        
        return rf_model
    
    @staticmethod
    def hyperparameter_tuning():
        """Hyperparameter tuning example"""
        print("\n\nHyperparameter Tuning Example:")
        print("-" * 30)
        
        # Generate data
        X, y = DecisionTreeDemo.generate_data(1000)
        
        # Split data
        X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
        
        # Test different max_depth values
        depths = [3, 5, 7, 10, None]
        accuracies = []
        
        for depth in depths:
            model = DecisionTreeClassifier(max_depth=depth, random_state=42)
            model.fit(X_train, y_train)
            accuracy = accuracy_score(y_test, model.predict(X_test))
            accuracies.append(accuracy)
            print(f"  max_depth={depth}: Accuracy = {accuracy:.5f}")
        
        # Cross-validation example
        print("\nCross-Validation Example:")
        model = DecisionTreeClassifier(max_depth=5, random_state=42)
        cv_scores = cross_val_score(model, X, y, cv=5, scoring='accuracy')
        print(f"  CV accuracy scores: {[f'{score:.5f}' for score in cv_scores]}")
        print(f"  Mean CV accuracy: {cv_scores.mean():.5f} (+/- {cv_scores.std() * 2:.5f})")
        
        return depths, accuracies


def visualize_decision_tree(model, X, y):
    """Visualize decision tree"""
    plt.figure(figsize=(20, 10))
    
    # Plot decision tree
    plot_tree(model, filled=True, feature_names=['Feature 1', 'Feature 2'], 
              class_names=['Class 0', 'Class 1', 'Class 2'], rounded=True)
    plt.title("Decision Tree Visualization")
    
    plt.tight_layout()
    plt.show()


def visualize_data_and_predictions(X, y, model=None):
    """Visualize data and model predictions"""
    plt.figure(figsize=(15, 5))
    
    # Plot original data
    plt.subplot(1, 3, 1)
    scatter = plt.scatter(X[:, 0], X[:, 1], c=y, cmap='viridis', alpha=0.7)
    plt.xlabel('Feature 1')
    plt.ylabel('Feature 2')
    plt.title('Original Data')
    plt.colorbar(scatter)
    
    if model:
        # Plot decision boundaries
        plt.subplot(1, 3, 2)
        h = 0.5
        x_min, x_max = X[:, 0].min() - 1, X[:, 0].max() + 1
        y_min, y_max = X[:, 1].min() - 1, X[:, 1].max() + 1
        xx, yy = np.meshgrid(np.arange(x_min, x_max, h),
                             np.arange(y_min, y_max, h))
        
        Z = model.predict(np.c_[xx.ravel(), yy.ravel()])
        Z = Z.reshape(xx.shape)
        
        plt.contourf(xx, yy, Z, alpha=0.3, cmap='viridis')
        scatter = plt.scatter(X[:, 0], X[:, 1], c=y, cmap='viridis', alpha=0.7)
        plt.xlabel('Feature 1')
        plt.ylabel('Feature 2')
        plt.title('Decision Tree Predictions')
        plt.colorbar(scatter)
        
        # Plot feature importance
        plt.subplot(1, 3, 3)
        features = ['Feature 1', 'Feature 2']
        importances = model.feature_importances_
        plt.bar(features, importances)
        plt.title('Feature Importance')
        plt.ylabel('Importance')
    
    plt.tight_layout()
    plt.show()


def demonstrate_decision_tree():
    """Demonstrate decision tree concepts"""
    # Basic decision tree
    model, X_test, y_test, y_pred = DecisionTreeDemo.basic_decision_tree()
    
    # Random forest
    rf_model = DecisionTreeDemo.random_forest()
    
    # Hyperparameter tuning
    DecisionTreeDemo.hyperparameter_tuning()
    
    # Generate data for visualization
    X, y = DecisionTreeDemo.generate_data(500)
    
    # Visualize data and predictions
    visualize_data_and_predictions(X, y, model)
    
    # Visualize decision tree (uncomment to see the tree structure)
    # visualize_decision_tree(model, X, y)


if __name__ == "__main__":
    demonstrate_decision_tree()