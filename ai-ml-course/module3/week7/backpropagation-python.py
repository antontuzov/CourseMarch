"""
Backpropagation Visualization with PyTorch
Week 7: Neural Networks Fundamentals
"""

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
import matplotlib.pyplot as plt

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

from sklearn.datasets import make_classification
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler


class SimpleNeuralNetwork(nn.Module):
    """Simple neural network for visualization"""
    
    def __init__(self, input_size, hidden_size, output_size):
        super(SimpleNeuralNetwork, self).__init__()
        self.hidden = nn.Linear(input_size, hidden_size)
        self.output = nn.Linear(hidden_size, output_size)
        self.relu = nn.ReLU()
        self.sigmoid = nn.Sigmoid()
    
    def forward(self, x):
        hidden_out = self.relu(self.hidden(x))
        output = self.sigmoid(self.output(hidden_out))
        return output


class BackpropagationDemo:
    """Backpropagation demonstrations"""
    
    @staticmethod
    def generate_data(n_samples=1000):
        """Generate sample binary classification data"""
        X, y = make_classification(n_samples=n_samples, n_features=2, 
                                 n_classes=2, n_redundant=0, n_informative=2,
                                 n_clusters_per_class=1, random_state=42)
        return X, y
    
    @staticmethod
    def visualize_computation_graph():
        """Visualize computation graph"""
        print("Visualizing Computation Graph:")
        print("-" * 30)
        
        # Create a simple model
        model = SimpleNeuralNetwork(2, 4, 1)
        
        # Create a sample input
        x = torch.randn(1, 2, requires_grad=True)
        
        # Forward pass
        y = model(x)
        
        # Create computation graph
        if TORCHVIZ_AVAILABLE and make_dot is not None:
            try:
                dot = make_dot(y, params=dict(model.named_parameters()))
                print("Computation graph created successfully!")
                print("The graph shows the forward pass computation and parameter dependencies.")
                return dot
            except Exception as e:
                print(f"Error creating computation graph: {e}")
                print("Make sure torchviz is installed: pip install torchviz")
                return None
        else:
            print("Computation graph visualization is disabled because torchviz is not installed.")
            return None
    
    @staticmethod
    def detailed_backpropagation():
        """Demonstrate detailed backpropagation steps"""
        print("\n\nDetailed Backpropagation Example:")
        print("-" * 35)
        
        # Generate data
        X, y = BackpropagationDemo.generate_data(1000)
        
        # Split data
        X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
        
        # Scale features
        scaler = StandardScaler()
        X_train_scaled = scaler.fit_transform(X_train)
        X_test_scaled = scaler.transform(X_test)
        
        # Convert to PyTorch tensors
        X_train_tensor = torch.FloatTensor(X_train_scaled)
        y_train_tensor = torch.FloatTensor(y_train).unsqueeze(1)
        X_test_tensor = torch.FloatTensor(X_test_scaled)
        y_test_tensor = torch.FloatTensor(y_test).unsqueeze(1)
        
        # Create model
        model = SimpleNeuralNetwork(2, 4, 1)
        
        # Print initial parameters
        print("Initial Parameters:")
        for name, param in model.named_parameters():
            print(f"  {name}: shape {param.shape}")
        
        # Define loss function and optimizer
        criterion = nn.BCELoss()
        optimizer = optim.SGD(model.parameters(), lr=0.1)
        
        # Training with detailed steps
        print("\nTraining with detailed backpropagation steps...")
        
        # Forward pass
        print("1. Forward Pass:")
        outputs = model(X_train_tensor[:5])  # First 5 samples
        print(f"   Input shape: {X_train_tensor[:5].shape}")
        print(f"   Output shape: {outputs.shape}")
        print(f"   First 3 outputs: {outputs[:3].detach().numpy().flatten()}")
        
        # Calculate loss
        print("\n2. Loss Calculation:")
        loss = criterion(outputs, y_train_tensor[:5])
        print(f"   Loss: {loss.item():.6f}")
        
        # Backward pass
        print("\n3. Backward Pass:")
        optimizer.zero_grad()  # Clear gradients
        loss.backward()  # Compute gradients
        
        # Show gradients
        print("   Gradients:")
        for name, param in model.named_parameters():
            if param.grad is not None:
                print(f"     {name}: grad shape {param.grad.shape}, mean grad {param.grad.mean().item():.6f}")
        
        # Update parameters
        print("\n4. Parameter Update:")
        optimizer.step()  # Update parameters
        
        print("   Updated parameters:")
        for name, param in model.named_parameters():
            print(f"     {name}: mean value {param.mean().item():.6f}")
        
        # Full training loop
        print("\n5. Full Training Loop:")
        n_epochs = 100
        train_losses = []
        
        for epoch in range(n_epochs):
            # Forward pass
            outputs = model(X_train_tensor)
            loss = criterion(outputs, y_train_tensor)
            
            # Backward pass
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            
            train_losses.append(loss.item())
            
            if (epoch + 1) % 20 == 0:
                print(f'   Epoch [{epoch+1}/{n_epochs}], Loss: {loss.item():.4f}')
        
        # Evaluate model
        model.eval()
        with torch.no_grad():
            test_outputs = model(X_test_tensor)
            predicted = (test_outputs > 0.5).float()
            accuracy = (predicted == y_test_tensor).float().mean()
        
        print(f"\nFinal Results:")
        print(f"  Final training loss: {train_losses[-1]:.4f}")
        print(f"  Test accuracy: {accuracy.item():.4f} ({accuracy.item()*100:.2f}%)")
        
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
    def gradient_flow_analysis():
        """Analyze gradient flow during training"""
        print("\n\nGradient Flow Analysis:")
        print("-" * 25)
        
        # Generate data
        X, y = BackpropagationDemo.generate_data(1000)
        
        # Split data
        X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
        
        # Scale features
        scaler = StandardScaler()
        X_train_scaled = scaler.fit_transform(X_train)
        X_test_scaled = scaler.transform(X_test)
        
        # Convert to PyTorch tensors
        X_train_tensor = torch.FloatTensor(X_train_scaled)
        y_train_tensor = torch.FloatTensor(y_train).unsqueeze(1)
        X_test_tensor = torch.FloatTensor(X_test_scaled)
        y_test_tensor = torch.FloatTensor(y_test).unsqueeze(1)
        
        # Create model
        model = SimpleNeuralNetwork(2, 4, 1)
        
        # Define loss function and optimizer
        criterion = nn.BCELoss()
        optimizer = optim.SGD(model.parameters(), lr=0.1)
        
        # Track gradients over time
        gradient_history = {
            'hidden.weight': [],
            'hidden.bias': [],
            'output.weight': [],
            'output.bias': []
        }
        
        print("Tracking gradient magnitudes over training...")
        n_epochs = 50
        
        for epoch in range(n_epochs):
            # Forward pass
            outputs = model(X_train_tensor)
            loss = criterion(outputs, y_train_tensor)
            
            # Backward pass
            optimizer.zero_grad()
            loss.backward()
            
            # Record gradient magnitudes
            for name, param in model.named_parameters():
                if param.grad is not None:
                    grad_norm = param.grad.norm().item()
                    gradient_history[name].append(grad_norm)
            
            # Update parameters
            optimizer.step()
        
        # Plot gradient flow
        plt.subplot(1, 2, 2)
        for name, gradients in gradient_history.items():
            plt.plot(gradients, label=name)
        plt.xlabel('Epoch')
        plt.ylabel('Gradient Magnitude')
        plt.title('Gradient Flow Analysis')
        plt.legend()
        plt.grid(True, alpha=0.3)
        
        plt.tight_layout()
        plt.show()
        
        # Analyze gradient statistics
        print("\nGradient Magnitude Statistics:")
        for name, gradients in gradient_history.items():
            mean_grad = np.mean(gradients)
            std_grad = np.std(gradients)
            print(f"  {name}: mean={mean_grad:.6f}, std={std_grad:.6f}")
        
        return gradient_history


def demonstrate_backpropagation():
    """Demonstrate backpropagation concepts"""
    # Visualize computation graph
    BackpropagationDemo.visualize_computation_graph()
    
    # Detailed backpropagation
    BackpropagationDemo.detailed_backpropagation()
    
    # Gradient flow analysis
    BackpropagationDemo.gradient_flow_analysis()


if __name__ == "__main__":
    demonstrate_backpropagation()