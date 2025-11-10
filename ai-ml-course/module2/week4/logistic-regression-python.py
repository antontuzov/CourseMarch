"""
Logistic Regression Implementation with Scikit-learn
Week 4: Supervised Learning I
"""

import numpy as np
import matplotlib.pyplot as plt
from sklearn.linear_model import LogisticRegression, LogisticRegressionCV
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, roc_curve, auc
from sklearn.preprocessing import StandardScaler
import seaborn as sns


class LogisticRegressionDemo:
    """Logistic regression demonstrations"""
    
    @staticmethod
    def generate_data(n_samples=1000):
        """Generate sample logistic data"""
        np.random.seed(42)
        X = np.random.rand(n_samples, 2) * 10  # Two features
        
        # Create a linear boundary: if 2*x1 + 3*x2 - 15 > 0, then class 1, else class 0
        linear_combination = 2 * X[:, 0] + 3 * X[:, 1] - 15
        probabilities = 1 / (1 + np.exp(-linear_combination))  # Sigmoid transformation
        y = (np.random.rand(n_samples) < probabilities).astype(int)
        
        return X, y
    
    @staticmethod
    def basic_logistic_regression():
        """Basic logistic regression example"""
        print("Basic Logistic Regression Example:")
        print("-" * 35)
        
        # Generate data
        X, y = LogisticRegressionDemo.generate_data(1000)
        
        # Split data
        X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
        
        # Scale features (recommended for logistic regression)
        scaler = StandardScaler()
        X_train_scaled = scaler.fit_transform(X_train)
        X_test_scaled = scaler.transform(X_test)
        
        # Create and train model
        model = LogisticRegression(random_state=42)
        model.fit(X_train_scaled, y_train)
        
        # Make predictions
        y_pred = model.predict(X_test_scaled)
        y_pred_proba = model.predict_proba(X_test_scaled)[:, 1]
        
        # Evaluate model
        accuracy = accuracy_score(y_test, y_pred)
        
        print(f"Training samples: {X_train.shape[0]}")  # type: ignore
        print(f"Test samples: {X_test.shape[0]}")  # type: ignore
        print(f"Accuracy: {accuracy:.5f}")
        print(f"Model coefficients: [{model.coef_[0][0]:.5f}, {model.coef_[0][1]:.5f}]")
        print(f"Model intercept: {model.intercept_[0]:.5f}")  # type: ignore
        
        # Detailed classification report
        print("\nClassification Report:")
        print(classification_report(y_test, y_pred))
        
        return model, scaler, X_test_scaled, y_test, y_pred, y_pred_proba
    
    @staticmethod
    def regularized_logistic_regression():
        """Regularized logistic regression example"""
        print("\n\nRegularized Logistic Regression Example:")
        print("-" * 40)
        
        # Generate data with many features
        np.random.seed(42)
        X = np.random.randn(1000, 10)  # 10 features
        # Only first 3 features are relevant
        linear_combination = 2 * X[:, 0] + 3 * X[:, 1] + 1.5 * X[:, 2]
        probabilities = 1 / (1 + np.exp(-linear_combination))
        y = (np.random.rand(1000) < probabilities).astype(int)
        
        # Split data
        X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
        
        # Scale features
        scaler = StandardScaler()
        X_train_scaled = scaler.fit_transform(X_train)
        X_test_scaled = scaler.transform(X_test)
        
        # Create and train models with different regularization
        # L2 regularization (Ridge)
        model_l2 = LogisticRegression(penalty='l2', C=1.0, random_state=42, max_iter=1000)
        model_l2.fit(X_train_scaled, y_train)
        accuracy_l2 = accuracy_score(y_test, model_l2.predict(X_test_scaled))
        
        # L1 regularization (Lasso)
        model_l1 = LogisticRegression(penalty='l1', solver='liblinear', C=1.0, random_state=42)
        model_l1.fit(X_train_scaled, y_train)
        accuracy_l1 = accuracy_score(y_test, model_l1.predict(X_test_scaled))
        
        # Elastic Net (combination of L1 and L2)
        model_elastic = LogisticRegression(penalty='elasticnet', solver='saga', l1_ratio=0.5, C=1.0, random_state=42, max_iter=1000)
        model_elastic.fit(X_train_scaled, y_train)
        accuracy_elastic = accuracy_score(y_test, model_elastic.predict(X_test_scaled))
        
        print("Regularization Comparison:")
        print(f"  L2 (Ridge) Accuracy: {accuracy_l2:.5f}")
        print(f"  L1 (Lasso) Accuracy: {accuracy_l1:.5f}")
        print(f"  Elastic Net Accuracy: {accuracy_elastic:.5f}")
        
        print("\nCoefficients:")
        print(f"  L2 (Ridge): {[f'{coef:.3f}' for coef in model_l2.coef_[0]]}")
        print(f"  L1 (Lasso): {[f'{coef:.3f}' for coef in model_l1.coef_[0]]}")
        print(f"  Elastic Net: {[f'{coef:.3f}' for coef in model_elastic.coef_[0]]}")
        
        return model_l2, model_l1, model_elastic
    
    @staticmethod
    def cross_validation_example():
        """Cross-validation example"""
        print("\n\nCross-Validation Example:")
        print("-" * 25)
        
        # Generate data
        X, y = LogisticRegressionDemo.generate_data(1000)
        
        # Scale features
        scaler = StandardScaler()
        X_scaled = scaler.fit_transform(X)
        
        # Create model
        model = LogisticRegression(random_state=42)
        
        # Perform cross-validation
        cv_scores = cross_val_score(model, X_scaled, y, cv=5, scoring='accuracy')
        
        print(f"Cross-validation accuracy scores: {[f'{score:.5f}' for score in cv_scores]}")
        print(f"Mean CV accuracy: {cv_scores.mean():.5f} (+/- {cv_scores.std() * 2:.5f})")
        
        return cv_scores


def visualize_results(model, scaler, X_test, y_test, y_pred, y_pred_proba):
    """Visualize logistic regression results"""
    plt.figure(figsize=(15, 5))
    
    # Confusion Matrix
    plt.subplot(1, 3, 1)
    cm = confusion_matrix(y_test, y_pred)
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues')
    plt.title('Confusion Matrix')
    plt.xlabel('Predicted')
    plt.ylabel('Actual')
    
    # ROC Curve
    plt.subplot(1, 3, 2)
    fpr, tpr, _ = roc_curve(y_test, y_pred_proba)
    roc_auc = auc(fpr, tpr)
    plt.plot(fpr, tpr, color='darkorange', lw=2, label=f'ROC curve (AUC = {roc_auc:.2f})')
    plt.plot([0, 1], [0, 1], color='navy', lw=2, linestyle='--')
    plt.xlim([0.0, 1.0])
    plt.ylim([0.0, 1.05])
    plt.xlabel('False Positive Rate')
    plt.ylabel('True Positive Rate')
    plt.title('ROC Curve')
    plt.legend(loc="lower right")
    
    # Feature importance (coefficients)
    plt.subplot(1, 3, 3)
    features = [f'Feature {i+1}' for i in range(len(model.coef_[0]))]
    coefficients = model.coef_[0]
    colors = ['red' if coef < 0 else 'blue' for coef in coefficients]
    plt.bar(features, coefficients, color=colors)
    plt.title('Feature Coefficients')
    plt.xlabel('Features')
    plt.ylabel('Coefficient Value')
    plt.xticks(rotation=45)
    
    plt.tight_layout()
    plt.show()


def demonstrate_logistic_regression():
    """Demonstrate logistic regression concepts"""
    # Basic logistic regression
    model, scaler, X_test, y_test, y_pred, y_pred_proba = LogisticRegressionDemo.basic_logistic_regression()
    visualize_results(model, scaler, X_test, y_test, y_pred, y_pred_proba)
    
    # Regularized logistic regression
    LogisticRegressionDemo.regularized_logistic_regression()
    
    # Cross-validation
    LogisticRegressionDemo.cross_validation_example()


if __name__ == "__main__":
    demonstrate_logistic_regression()