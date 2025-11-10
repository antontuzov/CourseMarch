"""
Capstone Project 3: Deep Learning Project
Implementation of neural networks from scratch and using popular frameworks
"""

import numpy as np
import matplotlib.pyplot as plt
from sklearn.datasets import make_classification, make_regression
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
import warnings
warnings.filterwarnings('ignore')


# Neural Network from Scratch
class NeuralNetwork:
    """Neural network implementation from scratch"""
    
    def __init__(self, layers, learning_rate=0.01, activation='relu'):
        """
        Initialize neural network
        
        Args:
            layers: List of integers representing number of neurons in each layer
            learning_rate: Learning rate for gradient descent
            activation: Activation function ('relu', 'sigmoid', 'tanh')
        """
        self.layers = layers
        self.learning_rate = learning_rate
        self.activation = activation
        self.weights = []
        self.biases = []
        self.activations = []
        self.initialize_parameters()
    
    def initialize_parameters(self):
        """Initialize weights and biases"""
        for i in range(len(self.layers) - 1):
            # Xavier initialization
            w = np.random.randn(self.layers[i], self.layers[i+1]) * np.sqrt(2.0 / self.layers[i])
            b = np.zeros((1, self.layers[i+1]))
            self.weights.append(w)
            self.biases.append(b)
    
    def activate(self, z, activation_type):
        """Apply activation function"""
        if activation_type == 'relu':
            return np.maximum(0, z)
        elif activation_type == 'sigmoid':
            # Clip z to prevent overflow
            z = np.clip(z, -500, 500)
            return 1 / (1 + np.exp(-z))
        elif activation_type == 'tanh':
            return np.tanh(z)
        elif activation_type == 'softmax':
            # For numerical stability
            exp_z = np.exp(z - np.max(z, axis=1, keepdims=True))
            return exp_z / np.sum(exp_z, axis=1, keepdims=True)
        else:
            return z  # Linear activation
    
    def activate_derivative(self, z, activation_type):
        """Compute derivative of activation function"""
        if activation_type == 'relu':
            return (z > 0).astype(float)
        elif activation_type == 'sigmoid':
            s = self.activate(z, 'sigmoid')
            return s * (1 - s)
        elif activation_type == 'tanh':
            return 1 - np.tanh(z)**2
        else:
            return np.ones_like(z)  # Derivative of linear is 1
    
    def forward_propagation(self, X):
        """Forward propagation through the network"""
        self.activations = [X]
        A = X
        
        for i in range(len(self.weights)):
            Z = np.dot(A, self.weights[i]) + self.biases[i]
            
            # Use softmax for output layer in classification
            if i == len(self.weights) - 1 and self.layers[-1] > 1:
                A = self.activate(Z, 'softmax')
            else:
                A = self.activate(Z, self.activation)
            
            self.activations.append(A)
        
        return self.activations[-1]
    
    def compute_cost(self, y_true, y_pred):
        """Compute cost function"""
        m = y_true.shape[0]
        
        if y_true.ndim == 1 or y_true.shape[1] == 1:
            # Binary classification
            # Clip predictions to prevent log(0)
            y_pred = np.clip(y_pred, 1e-15, 1 - 1e-15)
            cost = -np.sum(y_true * np.log(y_pred) + (1 - y_true) * np.log(1 - y_pred)) / m
        else:
            # Multi-class classification
            # Clip predictions to prevent log(0)
            y_pred = np.clip(y_pred, 1e-15, 1 - 1e-15)
            cost = -np.sum(y_true * np.log(y_pred)) / m
        
        return cost
    
    def backward_propagation(self, y_true):
        """Backward propagation to compute gradients"""
        m = y_true.shape[0]
        grads = {}
        
        # Initialize gradients
        dA = self.activations[-1] - y_true  # For softmax + cross-entropy or sigmoid + cross-entropy
        
        # Backpropagate through layers
        for i in reversed(range(len(self.weights))):
            # Compute gradients
            dZ = dA * self.activate_derivative(
                np.dot(self.activations[i], self.weights[i]) + self.biases[i],
                'softmax' if (i == len(self.weights) - 1 and self.layers[-1] > 1) else self.activation
            )
            
            dW = np.dot(self.activations[i].T, dZ) / m
            db = np.sum(dZ, axis=0, keepdims=True) / m
            dA = np.dot(dZ, self.weights[i].T)
            
            # Store gradients
            grads[f'dW{i+1}'] = dW
            grads[f'db{i+1}'] = db
        
        return grads
    
    def update_parameters(self, grads):
        """Update weights and biases using gradient descent"""
        for i in range(len(self.weights)):
            self.weights[i] -= self.learning_rate * grads[f'dW{i+1}']
            self.biases[i] -= self.learning_rate * grads[f'db{i+1}']
    
    def fit(self, X, y, epochs=1000, verbose=True):
        """Train the neural network"""
        costs = []
        
        for i in range(epochs):
            # Forward propagation
            y_pred = self.forward_propagation(X)
            
            # Compute cost
            cost = self.compute_cost(y, y_pred)
            costs.append(cost)
            
            # Backward propagation
            grads = self.backward_propagation(y)
            
            # Update parameters
            self.update_parameters(grads)
            
            # Print cost every 100 epochs
            if verbose and i % 100 == 0:
                print(f"Cost after epoch {i}: {cost:.4f}")
        
        return costs
    
    def predict(self, X):
        """Make predictions"""
        y_pred = self.forward_propagation(X)
        
        if y_pred.shape[1] == 1:
            # Binary classification
            return (y_pred > 0.5).astype(int)
        else:
            # Multi-class classification
            return np.argmax(y_pred, axis=1)
    
    def predict_proba(self, X):
        """Predict class probabilities"""
        return self.forward_propagation(X)


# Convolutional Neural Network Layer
class ConvLayer:
    """Simple convolutional layer implementation"""
    
    def __init__(self, num_filters=8, filter_size=3):
        self.num_filters = num_filters
        self.filter_size = filter_size
        # Initialize filters with random values
        self.filters = np.random.randn(num_filters, filter_size, filter_size) / (filter_size * filter_size)
    
    def iterate_regions(self, image):
        """Generate all possible 3x3 image regions using valid padding"""
        h, w = image.shape
        for i in range(h - self.filter_size + 1):
            for j in range(w - self.filter_size + 1):
                im_region = image[i:(i + self.filter_size), j:(j + self.filter_size)]
                yield im_region, i, j
    
    def forward(self, input):
        """Forward pass of convolutional layer"""
        self.last_input = input
        h, w = input.shape
        output = np.zeros((h - self.filter_size + 1, w - self.filter_size + 1, self.num_filters))
        
        for im_region, i, j in self.iterate_regions(input):
            output[i, j] = np.sum(im_region * self.filters, axis=(1, 2))
        
        return output


class MaxPoolLayer:
    """Simple max pooling layer implementation"""
    
    def __init__(self, pool_size=2):
        self.pool_size = pool_size
    
    def iterate_regions(self, image):
        """Generate non-overlapping 2x2 image regions to pool over"""
        h, w, _ = image.shape
        new_h = h // self.pool_size
        new_w = w // self.pool_size
        
        for i in range(new_h):
            for j in range(new_w):
                im_region = image[(i * self.pool_size):(i * self.pool_size + self.pool_size),
                                  (j * self.pool_size):(j * self.pool_size + self.pool_size)]
                yield im_region, i, j
    
    def forward(self, input):
        """Forward pass of max pooling layer"""
        self.last_input = input
        h, w, num_filters = input.shape
        output = np.zeros((h // self.pool_size, w // self.pool_size, num_filters))
        
        for im_region, i, j in self.iterate_regions(input):
            output[i, j] = np.amax(im_region, axis=(0, 1))
        
        return output


class SoftmaxLayer:
    """Simple softmax layer implementation"""
    
    def __init__(self, input_len, nodes):
        # Initialize weights and biases with random values
        self.weights = np.random.randn(input_len, nodes) / input_len
        self.biases = np.zeros(nodes)
    
    def forward(self, input):
        """Forward pass of softmax layer"""
        self.last_input_shape = input.shape
        input = input.flatten()
        self.last_input = input
        
        input_len, nodes = self.weights.shape
        totals = np.dot(input, self.weights) + self.biases
        exp_totals = np.exp(totals)
        probabilities = exp_totals / np.sum(exp_totals, axis=0)
        
        return probabilities


# Simple CNN Implementation
class SimpleCNN:
    """Simple CNN implementation combining convolutional, pooling, and softmax layers"""
    
    def __init__(self, input_shape=(28, 28), num_classes=10):
        self.conv = ConvLayer(8, 3)
        self.pool = MaxPoolLayer(2)
        self.softmax = SoftmaxLayer(13 * 13 * 8, num_classes)
    
    def forward(self, image, label=None):
        """Forward pass through the CNN"""
        # Normalize input
        output = self.conv.forward((image / 255) - 0.5)
        output = self.pool.forward(output)
        output = self.softmax.forward(output)
        
        # Return prediction and loss if label is provided
        if label is not None:
            loss = -np.log(output[label])
            acc = 1 if np.argmax(output) == label else 0
            return output, loss, acc
        
        return output


# Data Generator for demonstration
class DataGenerator:
    """Generate sample data for training"""
    
    @staticmethod
    def generate_classification_data(n_samples=1000, n_features=20, n_classes=3):
        """Generate classification data"""
        data = make_classification(
            n_samples=n_samples,
            n_features=n_features,
            n_classes=n_classes,
            n_informative=n_features//2,
            n_redundant=n_features//4,
            random_state=42
        )
        X, y = data[0], data[1]
        
        # One-hot encode labels for multi-class
        if n_classes > 2:
            y_encoded = np.eye(n_classes)[y]
        else:
            y_encoded = y.reshape(-1, 1)
        
        return X, y, y_encoded
    
    @staticmethod
    def generate_regression_data(n_samples=1000, n_features=20):
        """Generate regression data"""
        data = make_regression(
            n_samples=n_samples,
            n_features=n_features,
            noise=0.1,
            random_state=42
        )
        X, y = data[0], data[1]
        
        return X, y


# Training and Evaluation Utilities
class ModelTrainer:
    """Utilities for training and evaluating models"""
    
    @staticmethod
    def train_neural_network(X_train, y_train, X_test, y_test, layers, epochs=1000):
        """Train neural network and evaluate"""
        # Scale features
        scaler = StandardScaler()
        X_train_scaled = scaler.fit_transform(X_train)
        X_test_scaled = scaler.transform(X_test)
        
        # Initialize and train network
        nn = NeuralNetwork(layers, learning_rate=0.01, activation='relu')
        costs = nn.fit(X_train_scaled, y_train, epochs=epochs)
        
        # Make predictions
        train_pred = nn.predict(X_train_scaled)
        test_pred = nn.predict(X_test_scaled)
        
        # Calculate accuracies
        if y_train.ndim == 1:
            train_acc = np.mean(train_pred.flatten() == y_train)
            test_acc = np.mean(test_pred.flatten() == y_test)
        else:
            train_acc = np.mean(train_pred == np.argmax(y_train, axis=1))
            test_acc = np.mean(test_pred == np.argmax(y_test, axis=1))
        
        return nn, costs, train_acc, test_acc
    
    @staticmethod
    def plot_training_history(costs):
        """Plot training cost over epochs"""
        plt.figure(figsize=(10, 6))
        plt.plot(costs)
        plt.title('Training Cost Over Time')
        plt.xlabel('Epoch')
        plt.ylabel('Cost')
        plt.grid(True)
        plt.show()


def demonstrate_deep_learning():
    """Demonstrate deep learning concepts"""
    print("Deep Learning Project - Capstone Project 3")
    print("========================================")
    
    # Part 1: Neural Network from Scratch
    print("\nPART 1: Neural Network from Scratch")
    print("-" * 40)
    
    # Generate sample data
    print("Generating sample classification data...")
    X, y, y_encoded = DataGenerator.generate_classification_data(1000, 20, 3)
    
    # Split data
    X_train, X_test, y_train, y_test = train_test_split(X, y_encoded, test_size=0.2, random_state=42)
    y_train_orig, y_test_orig = train_test_split(y, test_size=0.2, random_state=42)
    
    print(f"Training set size: {X_train.shape[0]}")  # type: ignore
    print(f"Test set size: {X_test.shape[0]}")  # type: ignore
    print(f"Number of features: {X_train.shape[1]}")  # type: ignore
    print(f"Number of classes: {y_encoded.shape[1]}")  # type: ignore
    
    # Train neural network
    print("\nTraining neural network...")
    layers = [20, 16, 8, 3]  # Input -> Hidden -> Hidden -> Output
    nn, costs, train_acc, test_acc = ModelTrainer.train_neural_network(
        X_train, y_train, X_test, y_test, layers, epochs=1000
    )
    
    print(f"Training accuracy: {train_acc:.4f}")
    print(f"Test accuracy: {test_acc:.4f}")
    
    # Plot training history
    print("\nPlotting training history...")
    ModelTrainer.plot_training_history(costs)
    
    # Part 2: CNN Concepts
    print("\n\nPART 2: Convolutional Neural Network Concepts")
    print("-" * 45)
    
    # Demonstrate CNN layers with sample data
    # Create a simple 5x5 image for demonstration
    sample_image = np.array([
        [1, 2, 3, 4, 5],
        [6, 7, 8, 9, 10],
        [11, 12, 13, 14, 15],
        [16, 17, 18, 19, 20],
        [21, 22, 23, 24, 25]
    ])
    
    print("Sample 5x5 image:")
    print(sample_image)
    
    # Convolutional layer
    conv_layer = ConvLayer(2, 3)  # 2 filters of size 3x3
    conv_output = conv_layer.forward(sample_image)
    print(f"\nConvolutional layer output shape: {conv_output.shape}")  # type: ignore
    print("First filter output (3x3):")
    print(conv_output[:, :, 0])
    
    # Max pooling layer
    pool_layer = MaxPoolLayer(2)
    pool_output = pool_layer.forward(conv_output)
    print(f"\nMax pooling output shape: {pool_output.shape}")  # type: ignore
    print("Pooled output:")
    print(pool_output[:, :, 0])
    
    # Part 3: Regression with Neural Networks
    print("\n\nPART 3: Regression with Neural Networks")
    print("-" * 40)
    
    # Generate regression data
    print("Generating sample regression data...")
    X_reg, y_reg = DataGenerator.generate_regression_data(1000, 10)
    
    # Split data
    X_train_reg, X_test_reg, y_train_reg, y_test_reg = train_test_split(
        X_reg, y_reg, test_size=0.2, random_state=42
    )
    
    # Scale features and targets
    scaler_X = StandardScaler()
    scaler_y = StandardScaler()
    X_train_reg_scaled = scaler_X.fit_transform(X_train_reg)
    X_test_reg_scaled = scaler_X.transform(X_test_reg)
    y_train_reg_scaled = scaler_y.fit_transform(y_train_reg.reshape(-1, 1)).flatten()
    y_test_reg_scaled = scaler_y.transform(y_test_reg.reshape(-1, 1)).flatten()
    
    # Reshape for neural network
    y_train_reg_nn = y_train_reg_scaled.reshape(-1, 1)
    y_test_reg_nn = y_test_reg_scaled.reshape(-1, 1)
    
    print(f"Training set size: {X_train_reg.shape[0]}")  # type: ignore
    print(f"Test set size: {X_test_reg.shape[0]}")  # type: ignore
    print(f"Number of features: {X_train_reg.shape[1]}")  # type: ignore
    
    # Train regression neural network
    print("\nTraining regression neural network...")
    reg_layers = [10, 8, 4, 1]  # Input -> Hidden -> Hidden -> Output
    reg_nn, reg_costs, _, _ = ModelTrainer.train_neural_network(
        X_train_reg_scaled, y_train_reg_nn, X_test_reg_scaled, y_test_reg_nn, reg_layers, epochs=1000
    )
    
    # Make predictions
    y_train_pred = reg_nn.predict(X_train_reg_scaled)
    y_test_pred = reg_nn.predict(X_test_reg_scaled)
    
    # Calculate MSE
    train_mse = np.mean((y_train_pred.flatten() - y_train_reg_scaled) ** 2)
    test_mse = np.mean((y_test_pred.flatten() - y_test_reg_scaled) ** 2)
    
    print(f"Training MSE: {train_mse:.4f}")
    print(f"Test MSE: {test_mse:.4f}")
    
    # Plot regression results
    plt.figure(figsize=(12, 5))
    
    plt.subplot(1, 2, 1)
    plt.plot(reg_costs)
    plt.title('Regression Training Cost Over Time')
    plt.xlabel('Epoch')
    plt.ylabel('Cost')
    plt.grid(True)
    
    plt.subplot(1, 2, 2)
    plt.scatter(y_test_reg_scaled, y_test_pred.flatten(), alpha=0.5)
    plt.plot([y_test_reg_scaled.min(), y_test_reg_scaled.max()], 
             [y_test_reg_scaled.min(), y_test_reg_scaled.max()], 'r--', lw=2)
    plt.xlabel('Actual')
    plt.ylabel('Predicted')
    plt.title('Regression: Predicted vs Actual')
    plt.grid(True)
    
    plt.tight_layout()
    plt.show()
    
    # Summary
    print("\n\nSUMMARY")
    print("=" * 50)
    print("The Deep Learning Project demonstrates key concepts in neural networks:")
    print("1. Neural network implementation from scratch with backpropagation")
    print("2. Different activation functions (ReLU, Sigmoid, Softmax)")
    print("3. Forward and backward propagation algorithms")
    print("4. Convolutional neural network concepts (convolution, pooling)")
    print("5. Application to both classification and regression tasks")
    print("6. Training visualization and performance evaluation")
    
    print("\nThe implementation shows how deep learning models work under the hood,")
    print("providing insights into the mathematics and algorithms that power modern AI systems.")


if __name__ == "__main__":
    demonstrate_deep_learning()