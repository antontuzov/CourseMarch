"""
Neural Network Implementation with PyTorch
Week 7: Neural Networks Fundamentals
"""

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
import matplotlib.pyplot as plt
from sklearn.datasets import make_classification, make_regression
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler


class PyTorchNeuralNetwork(nn.Module):
    """Neural network implementation with PyTorch"""
    
    def __init__(self, input_size, hidden_sizes, output_size, activation='relu'):
        super(PyTorchNeuralNetwork, self).__init__()
        
        # Store layer sizes
        self.layer_sizes = [input_size] + hidden_sizes + [output_size]
        
        # Create layers
        layers = []
        for i in range(len(self.layer_sizes) - 1):
            layers.append(nn.Linear(self.layer_sizes[i], self.layer_sizes[i + 1]))
            
            # Add activation function (except for output layer)
            if i < len(self.layer_sizes) - 2:  # Not the output layer
                if activation == 'relu':
                    layers.append(nn.ReLU())
                elif activation == 'tanh':
                    layers.append(nn.Tanh())
                elif activation == 'sigmoid':
                    layers.append(nn.Sigmoid())
        
        self.network = nn.Sequential(*layers)
    
    def forward(self, x):
        return self.network(x)


class NeuralNetworkDemo:
    """Neural network demonstrations"""
    
    @staticmethod
    def generate_classification_data(n_samples=1000, n_features=20, n_classes=3):
        """Generate sample classification data"""
        X, y = make_classification(n_samples=n_samples, n_features=n_features, 
                                 n_classes=n_classes, n_informative=n_features//2,
                                 n_redundant=n_features//4, n_clusters_per_class=1,
                                 random_state=42)
        return X, y
    
    @staticmethod
    def generate_regression_data(n_samples=1000, n_features=20):
        """Generate sample regression data"""
        data = make_regression(n_samples=n_samples, n_features=n_features, 
                             noise=0.1, random_state=42)
        X, y = data[0], data[1]
        return X, y
    
    @staticmethod
    def basic_classification():
        """Basic classification example"""
        print("Basic Classification Example:")
        print("-" * 30)
        
        # Generate data
        X, y = NeuralNetworkDemo.generate_classification_data(1000, 20, 3)
        
        # Split data
        X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
        
        # Scale features
        scaler = StandardScaler()
        X_train_scaled = scaler.fit_transform(X_train)
        X_test_scaled = scaler.transform(X_test)
        
        # Convert to PyTorch tensors
        X_train_tensor = torch.FloatTensor(X_train_scaled)
        y_train_tensor = torch.LongTensor(y_train)
        X_test_tensor = torch.FloatTensor(X_test_scaled)
        y_test_tensor = torch.LongTensor(y_test)
        
        # Create model: 20 input -> 64 hidden -> 32 hidden -> 3 output
        model = PyTorchNeuralNetwork(input_size=20, hidden_sizes=[64, 32], 
                                   output_size=3, activation='relu')
        
        # Define loss function and optimizer
        criterion = nn.CrossEntropyLoss()
        optimizer = optim.Adam(model.parameters(), lr=0.001)
        
        # Training loop
        n_epochs = 100
        train_losses = []
        
        print("Training neural network...")
        for epoch in range(n_epochs):
            # Forward pass
            outputs = model(X_train_tensor)
            loss = criterion(outputs, y_train_tensor)
            
            # Backward pass and optimization
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            
            train_losses.append(loss.item())
            
            # Print progress
            if (epoch + 1) % 20 == 0:
                print(f'Epoch [{epoch+1}/{n_epochs}], Loss: {loss.item():.4f}')
        
        # Evaluate model
        model.eval()
        with torch.no_grad():
            # Training accuracy
            train_outputs = model(X_train_tensor)
            _, train_predicted = torch.max(train_outputs.data, 1)
            train_accuracy = (train_predicted == y_train_tensor).sum().item() / len(y_train_tensor)
            
            # Test accuracy
            test_outputs = model(X_test_tensor)
            _, test_predicted = torch.max(test_outputs.data, 1)
            test_accuracy = (test_predicted == y_test_tensor).sum().item() / len(y_test_tensor)
        
        print(f"\nClassification Results:")
        print(f"  Final training loss: {train_losses[-1]:.4f}")
        print(f"  Training accuracy: {train_accuracy:.4f} ({train_accuracy*100:.2f}%)")
        print(f"  Test accuracy: {test_accuracy:.4f} ({test_accuracy*100:.2f}%)")
        
        # Plot training loss
        plt.figure(figsize=(10, 4))
        plt.subplot(1, 2, 1)
        plt.plot(train_losses)
        plt.xlabel('Epoch')
        plt.ylabel('Loss')
        plt.title('Training Loss')
        plt.grid(True, alpha=0.3)
        
        return model, train_losses
    
    @staticmethod
    def basic_regression():
        """Basic regression example"""
        print("\n\nBasic Regression Example:")
        print("-" * 25)
        
        # Generate data
        X, y = NeuralNetworkDemo.generate_regression_data(1000, 20)
        
        # Split data
        X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
        
        # Scale features and targets
        scaler_X = StandardScaler()
        scaler_y = StandardScaler()
        X_train_scaled = scaler_X.fit_transform(X_train)
        X_test_scaled = scaler_X.transform(X_test)
        y_train_scaled = scaler_y.fit_transform(y_train.reshape(-1, 1)).flatten()  # type: ignore
        y_test_scaled = scaler_y.transform(y_test.reshape(-1, 1)).flatten()  # type: ignore
        
        # Convert to PyTorch tensors
        X_train_tensor = torch.FloatTensor(X_train_scaled)
        y_train_tensor = torch.FloatTensor(y_train_scaled)
        X_test_tensor = torch.FloatTensor(X_test_scaled)
        y_test_tensor = torch.FloatTensor(y_test_scaled)
        
        # Create model: 20 input -> 32 hidden -> 16 hidden -> 1 output
        model = PyTorchNeuralNetwork(input_size=20, hidden_sizes=[32, 16], 
                                   output_size=1, activation='relu')
        
        # Define loss function and optimizer
        criterion = nn.MSELoss()
        optimizer = optim.Adam(model.parameters(), lr=0.001)
        
        # Training loop
        n_epochs = 100
        train_losses = []
        
        print("Training neural network...")
        for epoch in range(n_epochs):
            # Forward pass
            outputs = model(X_train_tensor)
            loss = criterion(outputs.squeeze(), y_train_tensor)
            
            # Backward pass and optimization
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            
            train_losses.append(loss.item())
            
            # Print progress
            if (epoch + 1) % 20 == 0:
                print(f'Epoch [{epoch+1}/{n_epochs}], Loss: {loss.item():.4f}')
        
        # Evaluate model
        model.eval()
        with torch.no_grad():
            # Training MSE
            train_outputs = model(X_train_tensor)
            train_mse = criterion(train_outputs.squeeze(), y_train_tensor).item()
            
            # Test MSE
            test_outputs = model(X_test_tensor)
            test_mse = criterion(test_outputs.squeeze(), y_test_tensor).item()
        
        print(f"\nRegression Results:")
        print(f"  Final training loss: {train_losses[-1]:.4f}")
        print(f"  Training MSE: {train_mse:.4f}")
        print(f"  Test MSE: {test_mse:.4f}")
        
        # Plot training loss
        plt.subplot(1, 2, 2)
        plt.plot(train_losses)
        plt.xlabel('Epoch')
        plt.ylabel('Loss')
        plt.title('Training Loss')
        plt.grid(True, alpha=0.3)
        
        plt.tight_layout()
        plt.show()
        
        return model, train_losses
    
    @staticmethod
    def compare_activations():
        """Compare different activation functions"""
        print("\n\nComparing Activation Functions:")
        print("-" * 30)
        
        # Generate data
        X, y = NeuralNetworkDemo.generate_classification_data(500, 10, 2)
        
        # Split data
        X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
        
        # Scale features
        scaler = StandardScaler()
        X_train_scaled = scaler.fit_transform(X_train)
        X_test_scaled = scaler.transform(X_test)
        
        # Convert to PyTorch tensors
        X_train_tensor = torch.FloatTensor(X_train_scaled)
        y_train_tensor = torch.LongTensor(y_train)
        X_test_tensor = torch.FloatTensor(X_test_scaled)
        y_test_tensor = torch.LongTensor(y_test)
        
        # Test different activation functions
        activations = ['relu', 'tanh', 'sigmoid']
        results = []
        
        for activation in activations:
            print(f"\nTraining with {activation} activation...")
            
            # Create model
            model = PyTorchNeuralNetwork(input_size=10, hidden_sizes=[32, 16], 
                                       output_size=2, activation=activation)
            
            # Define loss function and optimizer
            criterion = nn.CrossEntropyLoss()
            optimizer = optim.Adam(model.parameters(), lr=0.001)
            
            # Training loop
            n_epochs = 50
            for epoch in range(n_epochs):
                # Forward pass
                outputs = model(X_train_tensor)
                loss = criterion(outputs, y_train_tensor)
                
                # Backward pass and optimization
                optimizer.zero_grad()
                loss.backward()
                optimizer.step()
            
            # Evaluate model
            model.eval()
            with torch.no_grad():
                test_outputs = model(X_test_tensor)
                _, test_predicted = torch.max(test_outputs.data, 1)
                test_accuracy = (test_predicted == y_test_tensor).sum().item() / len(y_test_tensor)
            
            print(f"  {activation}: Test accuracy = {test_accuracy:.4f} ({test_accuracy*100:.2f}%)")
            results.append({'activation': activation, 'accuracy': test_accuracy})
        
        # Sort results
        results.sort(key=lambda x: x['accuracy'], reverse=True)
        print(f"\nActivation Function Comparison:")
        for result in results:
            print(f"  {result['activation']}: {result['accuracy']:.4f} ({result['accuracy']*100:.2f}%)")
        
        return results


def demonstrate_neural_network():
    """Demonstrate neural network concepts"""
    # Basic classification
    NeuralNetworkDemo.basic_classification()
    
    # Basic regression
    NeuralNetworkDemo.basic_regression()
    
    # Compare activations
    NeuralNetworkDemo.compare_activations()


if __name__ == "__main__":
    demonstrate_neural_network()