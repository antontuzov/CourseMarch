"""
MLOps Concepts and Best Practices with Python
Week 12: Deployment & MLOps
"""

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, mean_squared_error
from sklearn.datasets import make_classification, make_regression
import json
import hashlib
import datetime
import os
import matplotlib.pyplot as plt
import seaborn as sns


class ModelVersioning:
    """Model versioning and tracking"""
    
    def __init__(self):
        self.models = {}
        self.model_history = {}
    
    def register_model(self, name, model, version=None, metadata=None):
        """Register a model with versioning"""
        if version is None:
            version = self._generate_version()
        
        model_id = f"{name}_v{version}"
        self.models[model_id] = {
            'model': model,
            'name': name,
            'version': version,
            'metadata': metadata or {},
            'timestamp': datetime.datetime.now().isoformat()
        }
        
        # Track in history
        if name not in self.model_history:
            self.model_history[name] = []
        self.model_history[name].append(model_id)
        
        print(f"Model '{name}' registered with version {version}")
        return model_id
    
    def _generate_version(self):
        """Generate a simple version number"""
        return len(self.models) + 1
    
    def get_model(self, model_id):
        """Get model by ID"""
        return self.models.get(model_id, {}).get('model')
    
    def get_model_info(self, model_id):
        """Get model information"""
        return self.models.get(model_id, {})
    
    def list_models(self):
        """List all registered models"""
        return list(self.models.keys())
    
    def get_latest_version(self, name):
        """Get the latest version of a model"""
        if name in self.model_history and self.model_history[name]:
            return self.model_history[name][-1]
        return None


class ModelMonitoring:
    """Model monitoring and performance tracking"""
    
    def __init__(self):
        self.performance_history = {}
        self.prediction_logs = {}
    
    def log_prediction(self, model_id, input_data, prediction, actual=None):
        """Log a prediction for monitoring"""
        if model_id not in self.prediction_logs:
            self.prediction_logs[model_id] = []
        
        log_entry = {
            'timestamp': datetime.datetime.now().isoformat(),
            'input': input_data,
            'prediction': prediction,
            'actual': actual
        }
        
        self.prediction_logs[model_id].append(log_entry)
    
    def log_performance(self, model_id, metric_name, metric_value):
        """Log model performance metric"""
        if model_id not in self.performance_history:
            self.performance_history[model_id] = {}
        
        if metric_name not in self.performance_history[model_id]:
            self.performance_history[model_id][metric_name] = []
        
        self.performance_history[model_id][metric_name].append({
            'timestamp': datetime.datetime.now().isoformat(),
            'value': metric_value
        })
    
    def get_performance_history(self, model_id, metric_name=None):
        """Get performance history"""
        if metric_name:
            return self.performance_history.get(model_id, {}).get(metric_name, [])
        return self.performance_history.get(model_id, {})
    
    def check_model_drift(self, model_id, threshold=0.1):
        """Check for model performance drift"""
        accuracy_history = self.get_performance_history(model_id, 'accuracy')
        if len(accuracy_history) < 2:
            return False
        
        recent_accuracy = accuracy_history[-1]['value']
        previous_accuracy = accuracy_history[-2]['value']
        
        drift = abs(recent_accuracy - previous_accuracy)
        return drift > threshold


class ExperimentTracker:
    """Experiment tracking for ML workflows"""
    
    def __init__(self):
        self.experiments = {}
    
    def start_experiment(self, name, parameters=None):
        """Start a new experiment"""
        experiment_id = hashlib.md5(f"{name}_{datetime.datetime.now()}".encode()).hexdigest()[:8]
        
        self.experiments[experiment_id] = {
            'id': experiment_id,
            'name': name,
            'parameters': parameters or {},
            'start_time': datetime.datetime.now().isoformat(),
            'metrics': {},
            'artifacts': []
        }
        
        print(f"Started experiment '{name}' with ID: {experiment_id}")
        return experiment_id
    
    def log_metric(self, experiment_id, metric_name, metric_value):
        """Log a metric for an experiment"""
        if experiment_id in self.experiments:
            self.experiments[experiment_id]['metrics'][metric_name] = metric_value
            print(f"Logged metric {metric_name}: {metric_value} for experiment {experiment_id}")
    
    def log_artifact(self, experiment_id, artifact_path, artifact_type="model"):
        """Log an artifact for an experiment"""
        if experiment_id in self.experiments:
            self.experiments[experiment_id]['artifacts'].append({
                'path': artifact_path,
                'type': artifact_type,
                'timestamp': datetime.datetime.now().isoformat()
            })
    
    def end_experiment(self, experiment_id):
        """End an experiment"""
        if experiment_id in self.experiments:
            self.experiments[experiment_id]['end_time'] = datetime.datetime.now().isoformat()
            duration = datetime.datetime.fromisoformat(self.experiments[experiment_id]['end_time']) - \
                      datetime.datetime.fromisoformat(self.experiments[experiment_id]['start_time'])
            self.experiments[experiment_id]['duration'] = str(duration)
            print(f"Ended experiment {experiment_id}")
    
    def get_experiment(self, experiment_id):
        """Get experiment details"""
        return self.experiments.get(experiment_id, {})
    
    def compare_experiments(self, experiment_ids):
        """Compare multiple experiments"""
        comparison = {}
        for exp_id in experiment_ids:
            if exp_id in self.experiments:
                exp = self.experiments[exp_id]
                comparison[exp_id] = {
                    'name': exp['name'],
                    'metrics': exp['metrics'],
                    'duration': exp.get('duration', 'N/A')
                }
        return comparison


class ModelPipeline:
    """Complete ML pipeline with MLOps practices"""
    
    def __init__(self):
        self.versioning = ModelVersioning()
        self.monitoring = ModelMonitoring()
        self.experiment_tracker = ExperimentTracker()
    
    def train_model(self, model_type="regression", experiment_name=None):
        """Train a model with experiment tracking"""
        # Start experiment
        if experiment_name is None:
            experiment_name = f"{model_type}_experiment"
        
        exp_id = self.experiment_tracker.start_experiment(
            experiment_name, 
            {'model_type': model_type, 'timestamp': datetime.datetime.now().isoformat()}
        )
        
        try:
            # Generate sample data
            if model_type == "regression":
                X, y = make_regression(n_samples=1000, n_features=10, noise=0.1, random_state=42)
                model = LinearRegression()
            else:
                X, y = make_classification(n_samples=1000, n_features=10, n_classes=3, 
                                         n_informative=5, random_state=42)
                model = RandomForestClassifier(n_estimators=50, random_state=42)
            
            # Split data
            X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
            
            # Log data shape
            self.experiment_tracker.log_metric(exp_id, 'train_samples', X_train.shape[0])  # type: ignore
            self.experiment_tracker.log_metric(exp_id, 'test_samples', X_test.shape[0])   # type: ignore
            self.experiment_tracker.log_metric(exp_id, 'features', X_train.shape[1])      # type: ignore
            
            # Train model
            model.fit(X_train, y_train)
            
            # Evaluate model
            if model_type == "regression":
                y_pred = model.predict(X_test)
                mse = mean_squared_error(y_test, y_pred)
                self.experiment_tracker.log_metric(exp_id, 'mse', mse)
                self.experiment_tracker.log_metric(exp_id, 'rmse', np.sqrt(mse))
                print(f"Regression model trained. RMSE: {np.sqrt(mse):.4f}")
            else:
                y_pred = model.predict(X_test)
                accuracy = accuracy_score(y_test, y_pred)
                self.experiment_tracker.log_metric(exp_id, 'accuracy', accuracy)
                print(f"Classification model trained. Accuracy: {accuracy:.4f}")
            
            # Register model
            model_id = self.versioning.register_model(
                model_type, 
                model, 
                metadata={
                    'train_samples': X_train.shape[0],  # type: ignore
                    'features': X_train.shape[1],        # type: ignore
                    'test_samples': X_test.shape[0]      # type: ignore
                }
            )
            
            # Log artifact
            self.experiment_tracker.log_artifact(exp_id, f"models/{model_id}.pkl", "model")
            
            # End experiment
            self.experiment_tracker.end_experiment(exp_id)
            
            return model_id, model
        
        except Exception as e:
            print(f"Error in training: {e}")
            self.experiment_tracker.end_experiment(exp_id)
            raise
    
    def serve_model(self, model_id, input_data):
        """Serve a model with monitoring"""
        model_info = self.versioning.get_model_info(model_id)
        if not model_info:
            raise ValueError(f"Model {model_id} not found")
        
        model = model_info['model']
        prediction = model.predict([input_data])[0]
        
        # Log prediction
        self.monitoring.log_prediction(model_id, input_data, prediction)
        
        return prediction
    
    def evaluate_model_performance(self, model_id, X_test, y_test):
        """Evaluate model performance and log metrics"""
        model_info = self.versioning.get_model_info(model_id)
        if not model_info:
            raise ValueError(f"Model {model_id} not found")
        
        model = model_info['model']
        y_pred = model.predict(X_test)
        
        # Calculate metrics
        if hasattr(model, 'predict_proba'):
            # Classification model
            accuracy = accuracy_score(y_test, y_pred)
            self.monitoring.log_performance(model_id, 'accuracy', accuracy)
            print(f"Model {model_id} accuracy: {accuracy:.4f}")
            return accuracy
        else:
            # Regression model
            mse = mean_squared_error(y_test, y_pred)
            rmse = np.sqrt(mse)
            self.monitoring.log_performance(model_id, 'rmse', rmse)
            print(f"Model {model_id} RMSE: {rmse:.4f}")
            return rmse


def demonstrate_mlops():
    """Demonstrate MLOps concepts"""
    print("MLOps Concepts and Best Practices")
    print("================================")
    
    # Create pipeline
    pipeline = ModelPipeline()
    
    # Train regression model
    print("\n1. Training Regression Model:")
    reg_model_id, reg_model = pipeline.train_model("regression", "regression_experiment_1")
    
    # Train classification model
    print("\n2. Training Classification Model:")
    clf_model_id, clf_model = pipeline.train_model("classification", "classification_experiment_1")
    
    # Model versioning
    print("\n3. Model Versioning:")
    print("Registered models:", pipeline.versioning.list_models())
    
    reg_info = pipeline.versioning.get_model_info(reg_model_id)
    print(f"Regression model info: {reg_info['name']} v{reg_info['version']}")
    
    clf_info = pipeline.versioning.get_model_info(clf_model_id)
    print(f"Classification model info: {clf_info['name']} v{clf_info['version']}")
    
    # Model serving with monitoring
    print("\n4. Model Serving with Monitoring:")
    
    # Serve regression model
    reg_input = [1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0, 10.0]
    reg_prediction = pipeline.serve_model(reg_model_id, reg_input)
    print(f"Regression prediction for {reg_input}: {reg_prediction}")
    
    # Serve classification model
    clf_input = [0.5, 1.2, -0.3, 2.1, 0.8, -1.0, 1.5, 0.2, -0.7, 1.8]
    clf_prediction = pipeline.serve_model(clf_model_id, clf_input)
    print(f"Classification prediction for {clf_input}: {clf_prediction}")
    
    # Model performance evaluation
    print("\n5. Model Performance Evaluation:")
    
    # Generate test data for evaluation
    X_reg_test, y_reg_test = make_regression(n_samples=200, n_features=10, noise=0.1, random_state=24)
    X_clf_test, y_clf_test = make_classification(n_samples=200, n_features=10, n_classes=3, 
                                               n_informative=5, random_state=24)
    
    # Evaluate models
    pipeline.evaluate_model_performance(reg_model_id, X_reg_test, y_reg_test)
    pipeline.evaluate_model_performance(clf_model_id, X_clf_test, y_clf_test)
    
    # Multiple predictions for monitoring
    print("\n6. Multiple Predictions for Monitoring:")
    for i in range(5):
        # Regression predictions
        reg_input = np.random.randn(10).tolist()
        pipeline.serve_model(reg_model_id, reg_input)
        
        # Classification predictions
        clf_input = np.random.randn(10).tolist()
        pipeline.serve_model(clf_model_id, clf_input)
    
    # Check model drift
    print("\n7. Model Drift Detection:")
    drift_detected = pipeline.monitoring.check_model_drift(clf_model_id)
    print(f"Model drift detected: {drift_detected}")
    
    # Performance history
    print("\n8. Performance History:")
    reg_rmse_history = pipeline.monitoring.get_performance_history(reg_model_id, 'rmse')
    clf_accuracy_history = pipeline.monitoring.get_performance_history(clf_model_id, 'accuracy')
    
    print(f"Regression RMSE history: {len(reg_rmse_history)} entries")
    print(f"Classification accuracy history: {len(clf_accuracy_history)} entries")
    
    # Experiment tracking
    print("\n9. Experiment Tracking:")
    
    # Compare experiments
    experiments = list(pipeline.experiment_tracker.experiments.keys())
    if len(experiments) >= 2:
        comparison = pipeline.experiment_tracker.compare_experiments(experiments[:2])
        print("Experiment comparison:")
        for exp_id, exp_data in comparison.items():
            print(f"  {exp_data['name']} ({exp_id}):")
            for metric, value in exp_data['metrics'].items():
                print(f"    {metric}: {value}")
    
    # Show experiment details
    if experiments:
        latest_exp = pipeline.experiment_tracker.get_experiment(experiments[0])
        print(f"\nLatest experiment details:")
        print(f"  Name: {latest_exp['name']}")
        print(f"  Parameters: {latest_exp['parameters']}")
        print(f"  Metrics: {latest_exp['metrics']}")
        print(f"  Duration: {latest_exp.get('duration', 'N/A')}")


class CICDPipeline:
    """CI/CD pipeline for ML models"""
    
    @staticmethod
    def generate_ci_config(platform="github"):
        """Generate CI configuration"""
        if platform == "github":
            config = """# .github/workflows/ml-pipeline.yml
name: ML Pipeline

on:
  push:
    branches: [ main ]
  pull_request:
    branches: [ main ]

jobs:
  test:
    runs-on: ubuntu-latest
    steps:
    - uses: actions/checkout@v2
    
    - name: Set up Python
      uses: actions/setup-python@v2
      with:
        python-version: 3.9
    
    - name: Install dependencies
      run: |
        python -m pip install --upgrade pip
        pip install -r requirements.txt
    
    - name: Run tests
      run: |
        python -m pytest tests/
    
    - name: Train and evaluate model
      run: |
        python train.py
    
    - name: Validate model performance
      run: |
        python validate.py
"""
        else:
            config = "# CI configuration for other platforms"
        
        return config
    
    @staticmethod
    def generate_cd_config(platform="github"):
        """Generate CD configuration"""
        config = """# .github/workflows/deploy.yml
name: Deploy Model

on:
  release:
    types: [created]

jobs:
  deploy:
    runs-on: ubuntu-latest
    steps:
    - uses: actions/checkout@v2
    
    - name: Set up Python
      uses: actions/setup-python@v2
      with:
        python-version: 3.9
    
    - name: Install dependencies
      run: |
        python -m pip install --upgrade pip
        pip install -r requirements.txt
    
    - name: Deploy to staging
      run: |
        python deploy.py --environment staging
    
    - name: Run integration tests
      run: |
        python integration_tests.py --environment staging
    
    - name: Deploy to production
      run: |
        python deploy.py --environment production
      if: success()
"""
        return config


def demonstrate_cicd():
    """Demonstrate CI/CD for ML"""
    print("\n10. CI/CD for Machine Learning:")
    
    cicd = CICDPipeline()
    
    # Generate CI config
    ci_config = cicd.generate_ci_config("github")
    print("Generated CI configuration:")
    print(ci_config[:300] + "..." if len(ci_config) > 300 else ci_config)
    
    # Generate CD config
    cd_config = cicd.generate_cd_config()
    print("\nGenerated CD configuration:")
    print(cd_config[:300] + "..." if len(cd_config) > 300 else cd_config)


if __name__ == "__main__":
    demonstrate_mlops()
    demonstrate_cicd()