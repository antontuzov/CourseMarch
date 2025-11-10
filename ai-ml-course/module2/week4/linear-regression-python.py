"""
Linear Regression Implementation with Scikit-learn
Week 4: Supervised Learning I
"""

import numpy as np
import matplotlib.pyplot as plt
from sklearn.linear_model import LinearRegression, Ridge, Lasso, ElasticNet
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.preprocessing import PolynomialFeatures
from sklearn.pipeline import Pipeline
from sklearn.metrics import mean_squared_error, r2_score


class LinearRegressionDemo:
    """Linear regression demonstrations"""
    
    @staticmethod
    def generate_data(n_samples=100, noise=0.5):
        """Generate sample linear data"""
        np.random.seed(42)
        X = np.random.rand(n_samples, 2) * 10  # Two features
        # True relationship: y = 2*x1 + 3*x2 + 1 + noise
        y = 2 * X[:, 0] + 3 * X[:, 1] + 1 + np.random.randn(n_samples) * noise
        return X, y
    
    @staticmethod
    def basic_linear_regression():
        """Basic linear regression example"""
        print("Basic Linear Regression Example:")
        print("-" * 35)
        
        # Generate data
        X, y = LinearRegressionDemo.generate_data(100, 0.5)
        
        # Split data
        X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
        
        # Create and train model
        model = LinearRegression()
        model.fit(X_train, y_train)
        
        # Make predictions
        y_pred = model.predict(X_test)
        
        # Evaluate model
        mse = mean_squared_error(y_test, y_pred)
        r2 = r2_score(y_test, y_pred)
        
        print(f"Training samples: {X_train.shape[0]}")  # type: ignore
        print(f"Test samples: {X_test.shape[0]}")  # type: ignore
        print(f"Mean Squared Error: {mse:.5f}")
        print(f"R-squared Score: {r2:.5f}")
        print(f"Model coefficients: [{model.coef_[0]:.5f}, {model.coef_[1]:.5f}]")
        print(f"Model intercept: {model.intercept_:.5f}")  # type: ignore
        print("True parameters: [2.00000, 3.00000], intercept: 1.00000")
        
        return model, X_test, y_test, y_pred
    
    @staticmethod
    def polynomial_regression():
        """Polynomial regression example"""
        print("\n\nPolynomial Regression Example:")
        print("-" * 30)
        
        # Generate non-linear data
        np.random.seed(42)
        X = np.linspace(0, 1, 100).reshape(-1, 1)
        y = 1.5 * X.ravel() + 2 * X.ravel()**2 + np.random.randn(100) * 0.1
        
        # Split data
        X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
        
        # Create polynomial features and model pipeline
        poly_model = Pipeline([
            ('poly', PolynomialFeatures(degree=2)),
            ('linear', LinearRegression())
        ])
        
        # Train model
        poly_model.fit(X_train, y_train)
        
        # Make predictions
        y_pred = poly_model.predict(X_test)
        
        # Evaluate model
        mse = mean_squared_error(y_test, y_pred)
        r2 = r2_score(y_test, y_pred)
        
        print(f"Mean Squared Error: {mse:.5f}")
        print(f"R-squared Score: {r2:.5f}")
        
        return poly_model, X_test, y_test, y_pred
    
    @staticmethod
    def regularized_regression():
        """Regularized regression examples"""
        print("\n\nRegularized Regression Examples:")
        print("-" * 30)
        
        # Generate data with many features (some irrelevant)
        np.random.seed(42)
        X = np.random.randn(100, 10)  # 10 features
        # Only first 3 features are relevant
        y = 2 * X[:, 0] + 3 * X[:, 1] + 1.5 * X[:, 2] + np.random.randn(100) * 0.5
        
        # Split data
        X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
        
        # Ridge regression (L2 regularization)
        ridge = Ridge(alpha=1.0)
        ridge.fit(X_train, y_train)
        ridge_pred = ridge.predict(X_test)
        ridge_r2 = r2_score(y_test, ridge_pred)
        
        print("Ridge Regression (L2):")
        print(f"  R-squared Score: {ridge_r2:.5f}")
        print(f"  Coefficients: {[f'{coef:.3f}' for coef in ridge.coef_]}")
        
        # Lasso regression (L1 regularization)
        lasso = Lasso(alpha=0.1)
        lasso.fit(X_train, y_train)
        lasso_pred = lasso.predict(X_test)
        lasso_r2 = r2_score(y_test, lasso_pred)
        
        print("\nLasso Regression (L1):")
        print(f"  R-squared Score: {lasso_r2:.5f}")
        print(f"  Coefficients: {[f'{coef:.3f}' for coef in lasso.coef_]}")
        
        # Elastic Net (combination of L1 and L2)
        elastic = ElasticNet(alpha=0.1, l1_ratio=0.5)
        elastic.fit(X_train, y_train)
        elastic_pred = elastic.predict(X_test)
        elastic_r2 = r2_score(y_test, elastic_pred)
        
        print("\nElastic Net (L1+L2):")
        print(f"  R-squared Score: {elastic_r2:.5f}")
        print(f"  Coefficients: {[f'{coef:.3f}' for coef in elastic.coef_]}")
        
        return ridge, lasso, elastic


def visualize_results(model, X_test, y_test, y_pred, title):
    """Visualize regression results"""
    plt.figure(figsize=(10, 4))
    
    # Plot predictions vs actual
    plt.subplot(1, 2, 1)
    plt.scatter(y_test, y_pred, alpha=0.7)
    plt.plot([y_test.min(), y_test.max()], [y_test.min(), y_test.max()], 'r--', lw=2)
    plt.xlabel('Actual Values')
    plt.ylabel('Predicted Values')
    plt.title(f'{title} - Predictions vs Actual')
    plt.grid(True, alpha=0.3)
    
    # Plot residuals
    plt.subplot(1, 2, 2)
    residuals = y_test - y_pred
    plt.scatter(y_pred, residuals, alpha=0.7)
    plt.axhline(y=0, color='r', linestyle='--')
    plt.xlabel('Predicted Values')
    plt.ylabel('Residuals')
    plt.title(f'{title} - Residual Plot')
    plt.grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.show()


def cross_validation_example():
    """Cross-validation example"""
    print("\n\nCross-Validation Example:")
    print("-" * 25)
    
    # Generate data
    X, y = LinearRegressionDemo.generate_data(100, 0.5)
    
    # Create model
    model = LinearRegression()
    
    # Perform cross-validation
    cv_scores = cross_val_score(model, X, y, cv=5, scoring='r2')
    
    print(f"Cross-validation R2 scores: {[f'{score:.5f}' for score in cv_scores]}")
    print(f"Mean CV R2 score: {cv_scores.mean():.5f} (+/- {cv_scores.std() * 2:.5f})")


def demonstrate_linear_regression():
    """Demonstrate linear regression concepts"""
    # Basic linear regression
    model, X_test, y_test, y_pred = LinearRegressionDemo.basic_linear_regression()
    visualize_results(model, X_test, y_test, y_pred, "Linear Regression")
    
    # Polynomial regression
    poly_model, X_test2, y_test2, y_pred2 = LinearRegressionDemo.polynomial_regression()
    # visualize_results(poly_model, X_test2, y_test2, y_pred2, "Polynomial Regression")
    
    # Regularized regression
    LinearRegressionDemo.regularized_regression()
    
    # Cross-validation
    cross_validation_example()


if __name__ == "__main__":
    demonstrate_linear_regression()