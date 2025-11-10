"""
Capstone Project 2: ML Pipeline Project
End-to-end machine learning pipeline with data preprocessing, model training, and evaluation
"""

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split, cross_val_score, GridSearchCV
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.linear_model import LogisticRegression, LinearRegression
from sklearn.metrics import accuracy_score, mean_squared_error, classification_report, confusion_matrix
from sklearn.datasets import make_classification, make_regression
import matplotlib.pyplot as plt
import seaborn as sns
import warnings
warnings.filterwarnings('ignore')


class DataPreprocessor:
    """Data preprocessing pipeline"""
    
    def __init__(self):
        self.scaler = StandardScaler()
        self.label_encoders = {}
        self.feature_names = None
        self.is_fitted = False
    
    def fit_transform(self, data, target_column=None, categorical_columns=None):
        """Fit and transform data"""
        # Make a copy to avoid modifying original data
        df = data.copy()
        
        # Store feature names (excluding target if specified)
        if target_column:
            self.feature_names = [col for col in df.columns if col != target_column]
        else:
            self.feature_names = list(df.columns)
        
        # Handle categorical columns
        if categorical_columns is None:
            # Auto-detect categorical columns
            categorical_columns = df.select_dtypes(include=['object']).columns.tolist()
        
        # Encode categorical variables
        for col in categorical_columns:
            if col in df.columns:
                le = LabelEncoder()
                df[col] = le.fit_transform(df[col].astype(str))
                self.label_encoders[col] = le
        
        # Separate features and target if target_column is specified
        if target_column and target_column in df.columns:
            X = df.drop(columns=[target_column])
            y = df[target_column]
        else:
            X = df
            y = None
        
        # Scale features
        X_scaled = pd.DataFrame(
            self.scaler.fit_transform(X),
            columns=X.columns,
            index=X.index
        )
        
        self.is_fitted = True
        
        if y is not None:
            return X_scaled, y
        else:
            return X_scaled
    
    def transform(self, data, target_column=None, categorical_columns=None):
        """Transform new data using fitted preprocessors"""
        if not self.is_fitted:
            raise ValueError("Preprocessor must be fitted before transform")
        
        # Make a copy to avoid modifying original data
        df = data.copy()
        
        # Handle categorical columns
        if categorical_columns is None:
            categorical_columns = list(self.label_encoders.keys())
        
        # Encode categorical variables
        for col in categorical_columns:
            if col in df.columns and col in self.label_encoders:
                le = self.label_encoders[col]
                # Handle unseen labels
                df[col] = df[col].apply(
                    lambda x: x if x in le.classes_ else 'unknown'
                )
                # Add 'unknown' to classes if needed
                if 'unknown' not in le.classes_:
                    le.classes_ = np.append(le.classes_, 'unknown')
                df[col] = le.transform(df[col].astype(str))
        
        # Separate features and target if target_column is specified
        if target_column and target_column in df.columns:
            X = df.drop(columns=[target_column])
            y = df[target_column]
        else:
            X = df
            y = None
        
        # Scale features
        X_scaled = pd.DataFrame(
            self.scaler.transform(X),
            columns=X.columns,
            index=X.index
        )
        
        if y is not None:
            return X_scaled, y
        else:
            return X_scaled


class ModelTrainer:
    """Machine learning model trainer"""
    
    def __init__(self):
        self.models = {}
        self.best_models = {}
        self.is_classification = True
    
    def set_task_type(self, is_classification=True):
        """Set task type (classification or regression)"""
        self.is_classification = is_classification
    
    def add_model(self, name, model):
        """Add a model to the trainer"""
        self.models[name] = model
    
    def train_models(self, X_train, y_train, cv=5):
        """Train all added models"""
        print("Training models...")
        results = {}
        
        for name, model in self.models.items():
            print(f"  Training {name}...")
            try:
                # Cross-validation
                if self.is_classification:
                    scores = cross_val_score(model, X_train, y_train, cv=cv, scoring='accuracy')
                else:
                    scores = cross_val_score(model, X_train, y_train, cv=cv, scoring='neg_mean_squared_error')
                    scores = -scores  # Convert back to positive MSE
                
                # Fit model on full training data
                model.fit(X_train, y_train)
                
                results[name] = {
                    'model': model,
                    'cv_scores': scores,
                    'cv_mean': scores.mean(),
                    'cv_std': scores.std()
                }
                
                print(f"    CV Mean: {scores.mean():.4f} (+/- {scores.std() * 2:.4f})")
                
            except Exception as e:
                print(f"    Error training {name}: {e}")
                results[name] = {'error': str(e)}
        
        return results
    
    def hyperparameter_tuning(self, X_train, y_train, param_grids, cv=5):
        """Perform hyperparameter tuning"""
        print("Performing hyperparameter tuning...")
        tuned_results = {}
        
        for name, param_grid in param_grids.items():
            if name in self.models:
                print(f"  Tuning {name}...")
                try:
                    if self.is_classification:
                        grid_search = GridSearchCV(
                            self.models[name], 
                            param_grid, 
                            cv=cv, 
                            scoring='accuracy',
                            n_jobs=-1
                        )
                    else:
                        grid_search = GridSearchCV(
                            self.models[name], 
                            param_grid, 
                            cv=cv, 
                            scoring='neg_mean_squared_error',
                            n_jobs=-1
                        )
                    
                    grid_search.fit(X_train, y_train)
                    
                    self.best_models[name] = grid_search.best_estimator_
                    tuned_results[name] = {
                        'best_model': grid_search.best_estimator_,
                        'best_params': grid_search.best_params_,
                        'best_score': grid_search.best_score_
                    }
                    
                    print(f"    Best score: {grid_search.best_score_:.4f}")
                    print(f"    Best params: {grid_search.best_params_}")
                    
                except Exception as e:
                    print(f"    Error tuning {name}: {e}")
                    tuned_results[name] = {'error': str(e)}
        
        return tuned_results


class ModelEvaluator:
    """Model evaluation and visualization"""
    
    def __init__(self):
        pass
    
    def evaluate_classification(self, model, X_test, y_test, model_name="Model"):
        """Evaluate classification model"""
        y_pred = model.predict(X_test)
        accuracy = accuracy_score(y_test, y_pred)
        
        print(f"\n{model_name} Evaluation:")
        print(f"Accuracy: {accuracy:.4f}")
        print("\nClassification Report:")
        print(classification_report(y_test, y_pred))
        
        # Confusion matrix
        cm = confusion_matrix(y_test, y_pred)
        plt.figure(figsize=(8, 6))
        sns.heatmap(cm, annot=True, fmt='d', cmap='Blues')
        plt.title(f'Confusion Matrix - {model_name}')
        plt.ylabel('True Label')
        plt.xlabel('Predicted Label')
        plt.show()
        
        return {
            'accuracy': accuracy,
            'predictions': y_pred,
            'classification_report': classification_report(y_test, y_pred, output_dict=True)
        }
    
    def evaluate_regression(self, model, X_test, y_test, model_name="Model"):
        """Evaluate regression model"""
        y_pred = model.predict(X_test)
        mse = mean_squared_error(y_test, y_pred)
        rmse = np.sqrt(mse)
        
        print(f"\n{model_name} Evaluation:")
        print(f"MSE: {mse:.4f}")
        print(f"RMSE: {rmse:.4f}")
        
        # Plot predictions vs actual
        plt.figure(figsize=(8, 6))
        plt.scatter(y_test, y_pred, alpha=0.7)
        plt.plot([y_test.min(), y_test.max()], [y_test.min(), y_test.max()], 'r--', lw=2)
        plt.xlabel('Actual')
        plt.ylabel('Predicted')
        plt.title(f'Predictions vs Actual - {model_name}')
        plt.show()
        
        return {
            'mse': mse,
            'rmse': rmse,
            'predictions': y_pred
        }


class MLPipeline:
    """Complete ML pipeline"""
    
    def __init__(self):
        self.preprocessor = DataPreprocessor()
        self.trainer = ModelTrainer()
        self.evaluator = ModelEvaluator()
        self.is_fitted = False
    
    def create_sample_data(self, task_type="classification", n_samples=1000):
        """Create sample data for demonstration"""
        if task_type == "classification":
            data = make_classification(
                n_samples=n_samples,
                n_features=10,
                n_informative=5,
                n_redundant=2,
                n_classes=3,
                random_state=42
            )
            X, y = data[0], data[1]
            feature_names = np.array([f'feature_{i}' for i in range(X.shape[1])])  # type: ignore
            df = pd.DataFrame(X, columns=feature_names)
            df['target'] = y
            
            # Add some categorical features
            df['category_A'] = np.random.choice(['A', 'B', 'C'], size=n_samples)
            df['category_B'] = np.random.choice(['X', 'Y'], size=n_samples)
            
        else:  # regression
            data = make_regression(
                n_samples=n_samples,
                n_features=10,
                noise=0.1,
                random_state=42
            )
            X, y = data[0], data[1]
            feature_names = np.array([f'feature_{i}' for i in range(X.shape[1])])  # type: ignore
            df = pd.DataFrame(X, columns=feature_names)
            df['target'] = y
            
            # Add some categorical features
            df['category_A'] = np.random.choice(['A', 'B', 'C'], size=n_samples)
            df['category_B'] = np.random.choice(['X', 'Y'], size=n_samples)
        
        return df
    
    def run_pipeline(self, data, target_column, task_type="classification", test_size=0.2):
        """Run complete ML pipeline"""
        print("Running ML Pipeline...")
        print("=" * 50)
        
        # Set task type
        self.trainer.set_task_type(task_type == "classification")
        
        # Preprocess data
        print("\n1. Preprocessing data...")
        X, y = self.preprocessor.fit_transform(data, target_column=target_column)
        print(f"Preprocessed data shape: {X.shape}")  # type: ignore
        
        # Split data
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=test_size, random_state=42
        )
        print(f"Training set size: {X_train.shape[0]}")  # type: ignore
        print(f"Test set size: {X_test.shape[0]}")  # type: ignore
        
        # Add models
        print("\n2. Setting up models...")
        if task_type == "classification":
            self.trainer.add_model("Random Forest", RandomForestClassifier(n_estimators=100, random_state=42))
            self.trainer.add_model("Logistic Regression", LogisticRegression(random_state=42, max_iter=1000))
        else:
            self.trainer.add_model("Random Forest", RandomForestRegressor(n_estimators=100, random_state=42))
            self.trainer.add_model("Linear Regression", LinearRegression())
        
        # Train models
        print("\n3. Training models...")
        results = self.trainer.train_models(X_train, y_train)
        
        # Evaluate models
        print("\n4. Evaluating models...")
        evaluations = {}
        for name, result in results.items():
            if 'model' in result:
                if task_type == "classification":
                    evaluations[name] = self.evaluator.evaluate_classification(
                        result['model'], X_test, y_test, name
                    )
                else:
                    evaluations[name] = self.evaluator.evaluate_regression(
                        result['model'], X_test, y_test, name
                    )
        
        # Hyperparameter tuning (simplified)
        print("\n5. Hyperparameter tuning...")
        if task_type == "classification":
            param_grids = {
                "Random Forest": {
                    'n_estimators': [50, 100],
                    'max_depth': [None, 10, 20]
                }
            }
        else:
            param_grids = {
                "Random Forest": {
                    'n_estimators': [50, 100],
                    'max_depth': [None, 10, 20]
                }
            }
        
        tuned_results = self.trainer.hyperparameter_tuning(X_train, y_train, param_grids)
        
        self.is_fitted = True
        
        return {
            'preprocessor': self.preprocessor,
            'results': results,
            'evaluations': evaluations,
            'tuned_results': tuned_results,
            'X_test': X_test,
            'y_test': y_test
        }
    
    def predict(self, new_data):
        """Make predictions on new data"""
        if not self.is_fitted:
            raise ValueError("Pipeline must be fitted before making predictions")
        
        # Preprocess new data
        X_processed = self.preprocessor.transform(new_data)
        
        # Make predictions with all models
        predictions = {}
        for name, model in self.trainer.models.items():
            predictions[name] = model.predict(X_processed)
        
        return predictions


def demonstrate_ml_pipeline():
    """Demonstrate the ML pipeline"""
    print("ML Pipeline Project - Capstone Project 2")
    print("=====================================")
    
    # Create pipeline
    pipeline = MLPipeline()
    
    # Classification example
    print("\nPART 1: Classification Example")
    print("-" * 30)
    
    # Create sample classification data
    clf_data = pipeline.create_sample_data("classification", 1000)
    print(f"Classification data shape: {clf_data.shape}")  # type: ignore
    print("First few rows:")
    print(clf_data.head())
    
    # Run classification pipeline
    clf_results = pipeline.run_pipeline(clf_data, 'target', 'classification')
    
    # Regression example
    print("\n\nPART 2: Regression Example")
    print("-" * 25)
    
    # Create sample regression data
    reg_data = pipeline.create_sample_data("regression", 1000)
    print(f"Regression data shape: {reg_data.shape}")  # type: ignore
    print("First few rows:")
    print(reg_data.head())
    
    # Run regression pipeline
    reg_results = pipeline.run_pipeline(reg_data, 'target', 'regression')
    
    # Summary
    print("\n\nSUMMARY")
    print("=" * 50)
    print("The ML Pipeline Project demonstrates a complete end-to-end machine learning workflow:")
    print("1. Data preprocessing with automatic categorical encoding and feature scaling")
    print("2. Model training with multiple algorithms")
    print("3. Cross-validation for model selection")
    print("4. Model evaluation with appropriate metrics")
    print("5. Hyperparameter tuning")
    print("6. Visualization of results")
    
    print("\nThe pipeline supports both classification and regression tasks and can be easily")
    print("extended with additional models and preprocessing steps.")


if __name__ == "__main__":
    demonstrate_ml_pipeline()