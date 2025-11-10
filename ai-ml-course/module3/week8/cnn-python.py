"""
Convolutional Neural Network (CNN) Implementation with PyTorch
Week 8: Advanced Neural Architectures
"""

import torch
import torch.nn as nn
import torch.optim as optim
import torch.nn.functional as F
import matplotlib.pyplot as plt
import numpy as np
from sklearn.datasets import make_classification
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

# Initialize variables for optional torchviz import
make_dot = None
TORCHVIZ_AVAILABLE = False

# Try to import torchviz - we'll handle the linter warning with a type ignore comment
try:
    from torchviz import make_dot as _make_dot  # type: ignore
    make_dot = _make_dot
    TORCHVIZ_AVAILABLE = True
except ImportError:
    pass

if not TORCHVIZ_AVAILABLE:
    print("Warning: torchviz not installed. Visualization features will be disabled.")
    print("To install torchviz: pip install torchviz")


class SimpleCNN(nn.Module):
    """Simple CNN implementation"""
    
    def __init__(self, num_classes=10):
        super(SimpleCNN, self).__init__()
        
        # Convolutional layers
        self.conv1 = nn.Conv2d(1, 32, kernel_size=3, padding=1)
        self.conv2 = nn.Conv2d(32, 64, kernel_size=3, padding=1)
        
        # Pooling layer
        self.pool = nn.MaxPool2d(2, 2)
        
        # Fully connected layers
        self.fc1 = nn.Linear(64 * 7 * 7, 128)
        self.fc2 = nn.Linear(128, num_classes)
        
        # Dropout for regularization
        self.dropout = nn.Dropout(0.5)
    
    def forward(self, x):
        # First convolutional block
        x = self.pool(F.relu(self.conv1(x)))
        
        # Second convolutional block
        x = self.pool(F.relu(self.conv2(x)))
        
        # Flatten for fully connected layers
        x = x.view(-1, 64 * 7 * 7)
        
        # Fully connected layers
        x = F.relu(self.fc1(x))
        x = self.dropout(x)
        x = self.fc2(x)
        
        return x


class AdvancedCNN(nn.Module):
    """Advanced CNN with batch normalization"""
    
    def __init__(self, num_classes=10):
        super(AdvancedCNN, self).__init__()
        
        # Convolutional blocks with batch normalization
        self.conv1 = nn.Conv2d(1, 32, kernel_size=3, padding=1)
        self.bn1 = nn.BatchNorm2d(32)
        
        self.conv2 = nn.Conv2d(32, 64, kernel_size=3, padding=1)
        self.bn2 = nn.BatchNorm2d(64)
        
        self.conv3 = nn.Conv2d(64, 128, kernel_size=3, padding=1)
        self.bn3 = nn.BatchNorm2d(128)
        
        # Pooling layer
        self.pool = nn.MaxPool2d(2, 2)
        
        # Fully connected layers
        self.fc1 = nn.Linear(128 * 3 * 3, 256)
        self.fc2 = nn.Linear(256, 128)
        self.fc3 = nn.Linear(128, num_classes)
        
        # Dropout for regularization
        self.dropout = nn.Dropout(0.5)
    
    def forward(self, x):
        # First convolutional block
        x = self.pool(F.relu(self.bn1(self.conv1(x))))
        
        # Second convolutional block
        x = self.pool(F.relu(self.bn2(self.conv2(x))))
        
        # Third convolutional block
        x = self.pool(F.relu(self.bn3(self.conv3(x))))
        
        # Flatten for fully connected layers
        x = x.view(-1, 128 * 3 * 3)
        
        # Fully connected layers
        x = F.relu(self.fc1(x))
        x = self.dropout(x)
        x = F.relu(self.fc2(x))
        x = self.dropout(x)
        x = self.fc3(x)
        
        return x


class CNNDemo:
    """CNN demonstrations"""
    
    @staticmethod
    def generate_image_data(n_samples=1000, height=28, width=28):
        """Generate sample image-like data"""
        # Generate flattened image data
        X, y = make_classification(n_samples=n_samples, n_features=height*width, 
                                 n_classes=10, n_informative=50, n_redundant=20,
                                 n_clusters_per_class=1, random_state=42)
        
        # Reshape to image format (add channel dimension)
        X = X.reshape(n_samples, 1, height, width)  # type: ignore
        
        return X, y
    
    @staticmethod
    def basic_cnn():
        """Basic CNN example"""
        print("Basic CNN Example:")
        print("-" * 15)
        
        # Generate data
        X, y = CNNDemo.generate_image_data(1000, 28, 28)
        
        # Split data
        X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
        
        # Convert to PyTorch tensors
        X_train_tensor = torch.FloatTensor(X_train)
        y_train_tensor = torch.LongTensor(y_train)
        X_test_tensor = torch.FloatTensor(X_test)
        y_test_tensor = torch.LongTensor(y_test)
        
        # Create model
        model = SimpleCNN(num_classes=10)
        
        # Define loss function and optimizer
        criterion = nn.CrossEntropyLoss()
        optimizer = optim.Adam(model.parameters(), lr=0.001)
        
        # Print model architecture
        print("Model architecture:")
        print(model)
        
        # Test forward pass
        print("\nTesting forward pass...")
        with torch.no_grad():
            sample_output = model(X_train_tensor[:1])
            print(f"Input shape: {X_train_tensor[:1].shape}")
            print(f"Output shape: {sample_output.shape}")
        
        # Training loop
        n_epochs = 20
        train_losses = []
        train_accuracies = []
        
        print("\nTraining CNN...")
        for epoch in range(n_epochs):
            model.train()
            optimizer.zero_grad()
            
            # Forward pass
            outputs = model(X_train_tensor)
            loss = criterion(outputs, y_train_tensor)
            
            # Backward pass and optimization
            loss.backward()
            optimizer.step()
            
            train_losses.append(loss.item())
            
            # Calculate training accuracy
            model.eval()
            with torch.no_grad():
                train_outputs = model(X_train_tensor)
                _, train_predicted = torch.max(train_outputs.data, 1)
                train_accuracy = (train_predicted == y_train_tensor).sum().item() / len(y_train_tensor)
                train_accuracies.append(train_accuracy)
            
            # Print progress
            if (epoch + 1) % 5 == 0:
                print(f'Epoch [{epoch+1}/{n_epochs}], Loss: {loss.item():.4f}, Accuracy: {train_accuracy:.4f}')
        
        # Evaluate model
        model.eval()
        with torch.no_grad():
            test_outputs = model(X_test_tensor)
            _, test_predicted = torch.max(test_outputs.data, 1)
            test_accuracy = (test_predicted == y_test_tensor).sum().item() / len(y_test_tensor)
        
        print(f"\nCNN Results:")
        print(f"  Final training loss: {train_losses[-1]:.4f}")
        print(f"  Final training accuracy: {train_accuracies[-1]:.4f} ({train_accuracies[-1]*100:.2f}%)")
        print(f"  Test accuracy: {test_accuracy:.4f} ({test_accuracy*100:.2f}%)")
        
        # Plot training progress
        plt.figure(figsize=(12, 4))
        
        plt.subplot(1, 2, 1)
        plt.plot(train_losses)
        plt.xlabel('Epoch')
        plt.ylabel('Loss')
        plt.title('Training Loss')
        plt.grid(True, alpha=0.3)
        
        plt.subplot(1, 2, 2)
        plt.plot(train_accuracies)
        plt.xlabel('Epoch')
        plt.ylabel('Accuracy')
        plt.title('Training Accuracy')
        plt.grid(True, alpha=0.3)
        
        plt.tight_layout()
        plt.show()
        
        return model, train_losses, train_accuracies
    
    @staticmethod
    def visualize_cnn_layers():
        """Visualize CNN layer outputs"""
        print("\n\nVisualizing CNN Layers:")
        print("-" * 20)
        
        # Generate sample data
        X, _ = CNNDemo.generate_image_data(1, 28, 28)
        X_tensor = torch.FloatTensor(X)
        
        # Create model
        model = SimpleCNN(num_classes=10)
        
        # Extract intermediate layer outputs
        with torch.no_grad():
            # First conv layer
            conv1_out = F.relu(model.conv1(X_tensor))
            print(f"Input shape: {X_tensor.shape}")
            print(f"After conv1: {conv1_out.shape}")
            
            # After first pooling
            pool1_out = model.pool(conv1_out)
            print(f"After pool1: {pool1_out.shape}")
            
            # Second conv layer
            conv2_out = F.relu(model.conv2(pool1_out))
            print(f"After conv2: {conv2_out.shape}")
            
            # After second pooling
            pool2_out = model.pool(conv2_out)
            print(f"After pool2: {pool2_out.shape}")
            
            # Flattened for FC layers
            flattened = pool2_out.view(-1, 64 * 7 * 7)
            print(f"Flattened: {flattened.shape}")
        
        return model
    
    @staticmethod
    def compare_cnn_architectures():
        """Compare different CNN architectures"""
        print("\n\nComparing CNN Architectures:")
        print("-" * 30)
        
        # Generate data
        X, y = CNNDemo.generate_image_data(1000, 28, 28)
        
        # Split data
        X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
        
        # Convert to PyTorch tensors
        X_train_tensor = torch.FloatTensor(X_train)
        y_train_tensor = torch.LongTensor(y_train)
        X_test_tensor = torch.FloatTensor(X_test)
        y_test_tensor = torch.LongTensor(y_test)
        
        # Test different architectures
        architectures = {
            'Simple CNN': SimpleCNN(num_classes=10),
            'Advanced CNN': AdvancedCNN(num_classes=10)
        }
        
        results = {}
        
        for name, model in architectures.items():
            print(f"\nTraining {name}...")
            
            # Define loss function and optimizer
            criterion = nn.CrossEntropyLoss()
            optimizer = optim.Adam(model.parameters(), lr=0.001)
            
            # Training loop (5 epochs for comparison)
            n_epochs = 5
            for epoch in range(n_epochs):
                model.train()
                optimizer.zero_grad()
                
                # Forward pass
                outputs = model(X_train_tensor)
                loss = criterion(outputs, y_train_tensor)
                
                # Backward pass and optimization
                loss.backward()
                optimizer.step()
            
            # Evaluate model
            model.eval()
            with torch.no_grad():
                test_outputs = model(X_test_tensor)
                _, test_predicted = torch.max(test_outputs.data, 1)
                test_accuracy = (test_predicted == y_test_tensor).sum().item() / len(y_test_tensor)
            
            print(f"  {name} test accuracy: {test_accuracy:.4f} ({test_accuracy*100:.2f}%)")
            results[name] = test_accuracy
        
        # Sort results
        sorted_results = sorted(results.items(), key=lambda x: x[1], reverse=True)
        print(f"\nArchitecture Comparison:")
        for name, accuracy in sorted_results:
            print(f"  {name}: {accuracy:.4f} ({accuracy*100:.2f}%)")
        
        return results


def demonstrate_cnn():
    """Demonstrate CNN concepts"""
    # Basic CNN
    CNNDemo.basic_cnn()
    
    # Visualize CNN layers
    CNNDemo.visualize_cnn_layers()
    
    # Compare architectures
    CNNDemo.compare_cnn_architectures()


if __name__ == "__main__":
    demonstrate_cnn()