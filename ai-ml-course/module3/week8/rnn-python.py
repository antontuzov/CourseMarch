"""
Recurrent Neural Network (RNN) Implementation with PyTorch
Week 8: Advanced Neural Architectures
"""

import torch
import torch.nn as nn
import torch.optim as optim
import numpy as np
import matplotlib.pyplot as plt
from sklearn.datasets import make_classification
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler


class SimpleRNN(nn.Module):
    """Simple RNN implementation"""
    
    def __init__(self, input_size, hidden_size, output_size, num_layers=1):
        super(SimpleRNN, self).__init__()
        self.hidden_size = hidden_size
        self.num_layers = num_layers
        
        # RNN layer
        self.rnn = nn.RNN(input_size, hidden_size, num_layers, batch_first=True)
        
        # Fully connected layer
        self.fc = nn.Linear(hidden_size, output_size)
    
    def forward(self, x):
        # Initialize hidden state
        h0 = torch.zeros(self.num_layers, x.size(0), self.hidden_size)
        
        # Forward propagate RNN
        out, _ = self.rnn(x, h0)
        
        # Pass through fully connected layer
        out = self.fc(out[:, -1, :])  # Take output from last time step
        return out


class LSTMModel(nn.Module):
    """LSTM implementation"""
    
    def __init__(self, input_size, hidden_size, output_size, num_layers=1):
        super(LSTMModel, self).__init__()
        self.hidden_size = hidden_size
        self.num_layers = num_layers
        
        # LSTM layer
        self.lstm = nn.LSTM(input_size, hidden_size, num_layers, batch_first=True)
        
        # Fully connected layer
        self.fc = nn.Linear(hidden_size, output_size)
    
    def forward(self, x):
        # Initialize hidden state and cell state
        h0 = torch.zeros(self.num_layers, x.size(0), self.hidden_size)
        c0 = torch.zeros(self.num_layers, x.size(0), self.hidden_size)
        
        # Forward propagate LSTM
        out, _ = self.lstm(x, (h0, c0))
        
        # Pass through fully connected layer
        out = self.fc(out[:, -1, :])  # Take output from last time step
        return out


class GRUModel(nn.Module):
    """GRU implementation"""
    
    def __init__(self, input_size, hidden_size, output_size, num_layers=1):
        super(GRUModel, self).__init__()
        self.hidden_size = hidden_size
        self.num_layers = num_layers
        
        # GRU layer
        self.gru = nn.GRU(input_size, hidden_size, num_layers, batch_first=True)
        
        # Fully connected layer
        self.fc = nn.Linear(hidden_size, output_size)
    
    def forward(self, x):
        # Initialize hidden state
        h0 = torch.zeros(self.num_layers, x.size(0), self.hidden_size)
        
        # Forward propagate GRU
        out, _ = self.gru(x, h0)
        
        # Pass through fully connected layer
        out = self.fc(out[:, -1, :])  # Take output from last time step
        return out


class RNNDemo:
    """RNN demonstrations"""
    
    @staticmethod
    def generate_time_series_data(n_samples=1000, sequence_length=50):
        """Generate sample time series data for regression"""
        X = []
        y = []
        
        for i in range(n_samples):
            # Generate a sine wave with some noise
            phase = np.random.uniform(0, 2 * np.pi)
            frequency = np.random.uniform(0.01, 0.1)
            
            sequence = []
            for j in range(sequence_length):
                value = np.sin(phase + j * frequency) + np.random.normal(0, 0.1)
                sequence.append([value])
            
            X.append(sequence)
            
            # Target is the next value in the sequence
            target = np.sin(phase + sequence_length * frequency) + np.random.normal(0, 0.1)
            y.append([target])
        
        return np.array(X, dtype=np.float32), np.array(y, dtype=np.float32)
    
    @staticmethod
    def generate_sequence_classification_data(n_samples=1000, sequence_length=50, n_classes=3):
        """Generate sample sequence data for classification"""
        X = []
        y = []
        
        for i in range(n_samples):
            class_label = i % n_classes
            sequence = []
            
            # Generate different patterns for each class
            for j in range(sequence_length):
                if class_label == 0:  # Increasing pattern
                    value = j / sequence_length + np.random.normal(0, 0.1)
                elif class_label == 1:  # Decreasing pattern
                    value = 1 - j / sequence_length + np.random.normal(0, 0.1)
                else:  # Sine wave pattern
                    value = np.sin(j * 0.2) + np.random.normal(0, 0.1)
                
                sequence.append([value])
            
            X.append(sequence)
            y.append(class_label)
        
        return np.array(X, dtype=np.float32), np.array(y, dtype=np.int64)
    
    @staticmethod
    def time_series_prediction():
        """Time series prediction example"""
        print("Time Series Prediction with RNN:")
        print("-" * 30)
        
        # Generate data
        X, y = RNNDemo.generate_time_series_data(1000, 50)
        
        # Split data
        X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
        
        # Convert to PyTorch tensors
        X_train_tensor = torch.FloatTensor(X_train)
        y_train_tensor = torch.FloatTensor(y_train)
        X_test_tensor = torch.FloatTensor(X_test)
        y_test_tensor = torch.FloatTensor(y_test)
        
        # Create model
        model = SimpleRNN(input_size=1, hidden_size=32, output_size=1, num_layers=2)
        
        # Define loss function and optimizer
        criterion = nn.MSELoss()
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
        n_epochs = 50
        train_losses = []
        
        print("\nTraining RNN for time series prediction...")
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
            
            # Print progress
            if (epoch + 1) % 10 == 0:
                print(f'Epoch [{epoch+1}/{n_epochs}], Loss: {loss.item():.4f}')
        
        # Evaluate model
        model.eval()
        with torch.no_grad():
            train_outputs = model(X_train_tensor)
            train_mse = criterion(train_outputs, y_train_tensor).item()
            
            test_outputs = model(X_test_tensor)
            test_mse = criterion(test_outputs, y_test_tensor).item()
        
        print(f"\nTime Series Prediction Results:")
        print(f"  Final training loss: {train_losses[-1]:.4f}")
        print(f"  Training MSE: {train_mse:.4f}")
        print(f"  Test MSE: {test_mse:.4f}")
        
        # Plot training loss
        plt.figure(figsize=(10, 4))
        plt.plot(train_losses)
        plt.xlabel('Epoch')
        plt.ylabel('Loss')
        plt.title('Training Loss for Time Series Prediction')
        plt.grid(True, alpha=0.3)
        plt.show()
        
        # Show sample predictions
        print("\nSample predictions:")
        with torch.no_grad():
            sample_predictions = model(X_test_tensor[:5])
            for i in range(5):
                actual = y_test_tensor[i].item()
                predicted = sample_predictions[i].item()
                print(f"  Sample {i+1}: Actual={actual:.4f}, Predicted={predicted:.4f}")
        
        return model, train_losses
    
    @staticmethod
    def sequence_classification():
        """Sequence classification example"""
        print("\n\nSequence Classification with RNN:")
        print("-" * 35)
        
        # Generate data
        X, y = RNNDemo.generate_sequence_classification_data(1000, 50, 3)
        
        # Split data
        X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
        
        # Convert to PyTorch tensors
        X_train_tensor = torch.FloatTensor(X_train)
        y_train_tensor = torch.LongTensor(y_train)
        X_test_tensor = torch.FloatTensor(X_test)
        y_test_tensor = torch.LongTensor(y_test)
        
        # Create models
        models = {
            'RNN': SimpleRNN(input_size=1, hidden_size=32, output_size=3, num_layers=2),
            'LSTM': LSTMModel(input_size=1, hidden_size=32, output_size=3, num_layers=2),
            'GRU': GRUModel(input_size=1, hidden_size=32, output_size=3, num_layers=2)
        }
        
        results = {}
        
        for name, model in models.items():
            print(f"\nTraining {name} model...")
            
            # Define loss function and optimizer
            criterion = nn.CrossEntropyLoss()
            optimizer = optim.Adam(model.parameters(), lr=0.001)
            
            # Training loop (20 epochs for comparison)
            n_epochs = 20
            train_losses = []
            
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
            
            # Evaluate model
            model.eval()
            with torch.no_grad():
                train_outputs = model(X_train_tensor)
                _, train_predicted = torch.max(train_outputs.data, 1)
                train_accuracy = (train_predicted == y_train_tensor).sum().item() / len(y_train_tensor)
                
                test_outputs = model(X_test_tensor)
                _, test_predicted = torch.max(test_outputs.data, 1)
                test_accuracy = (test_predicted == y_test_tensor).sum().item() / len(y_test_tensor)
            
            print(f"  {name} - Train Accuracy: {train_accuracy:.4f} ({train_accuracy*100:.2f}%)")
            print(f"  {name} - Test Accuracy: {test_accuracy:.4f} ({test_accuracy*100:.2f}%)")
            results[name] = {'train_acc': train_accuracy, 'test_acc': test_accuracy, 'losses': train_losses}
        
        # Compare results
        print(f"\nModel Comparison:")
        sorted_results = sorted(results.items(), key=lambda x: x[1]['test_acc'], reverse=True)
        for name, result in sorted_results:
            print(f"  {name}: {result['test_acc']:.4f} ({result['test_acc']*100:.2f}%)")
        
        # Plot training losses
        plt.figure(figsize=(12, 4))
        for i, (name, result) in enumerate(results.items()):
            plt.subplot(1, 3, i+1)
            plt.plot(result['losses'])
            plt.xlabel('Epoch')
            plt.ylabel('Loss')
            plt.title(f'{name} Training Loss')
            plt.grid(True, alpha=0.3)
        
        plt.tight_layout()
        plt.show()
        
        return models, results
    
    @staticmethod
    def visualize_rnn_hidden_states():
        """Visualize RNN hidden states"""
        print("\n\nVisualizing RNN Hidden States:")
        print("-" * 30)
        
        # Generate sample data
        X, _ = RNNDemo.generate_sequence_classification_data(1, 50, 3)
        X_tensor = torch.FloatTensor(X)
        
        # Create models
        rnn_model = SimpleRNN(input_size=1, hidden_size=16, output_size=3)
        lstm_model = LSTMModel(input_size=1, hidden_size=16, output_size=3)
        gru_model = GRUModel(input_size=1, hidden_size=16, output_size=3)
        
        # Extract hidden states
        with torch.no_grad():
            # RNN
            rnn_h0 = torch.zeros(1, X_tensor.size(0), 16)
            rnn_out, rnn_hidden = rnn_model.rnn(X_tensor, rnn_h0)
            print(f"RNN - Input shape: {X_tensor.shape}")
            print(f"RNN - Output shape: {rnn_out.shape}")
            print(f"RNN - Hidden state shape: {rnn_hidden.shape}")
            
            # LSTM
            lstm_h0 = torch.zeros(1, X_tensor.size(0), 16)
            lstm_c0 = torch.zeros(1, X_tensor.size(0), 16)
            lstm_out, (lstm_hidden, lstm_cell) = lstm_model.lstm(X_tensor, (lstm_h0, lstm_c0))
            print(f"LSTM - Output shape: {lstm_out.shape}")
            print(f"LSTM - Hidden state shape: {lstm_hidden.shape}")
            print(f"LSTM - Cell state shape: {lstm_cell.shape}")
            
            # GRU
            gru_h0 = torch.zeros(1, X_tensor.size(0), 16)
            gru_out, gru_hidden = gru_model.gru(X_tensor, gru_h0)
            print(f"GRU - Output shape: {gru_out.shape}")
            print(f"GRU - Hidden state shape: {gru_hidden.shape}")


def demonstrate_rnn():
    """Demonstrate RNN concepts"""
    # Time series prediction
    RNNDemo.time_series_prediction()
    
    # Sequence classification
    RNNDemo.sequence_classification()
    
    # Visualize hidden states
    RNNDemo.visualize_rnn_hidden_states()


if __name__ == "__main__":
    demonstrate_rnn()