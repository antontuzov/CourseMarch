"""
Transformer Implementation with PyTorch
Week 9: Modern Deep Learning
"""

import torch
import torch.nn as nn
import torch.optim as optim
import numpy as np
import matplotlib.pyplot as plt
from sklearn.datasets import make_classification
from sklearn.model_selection import train_test_split


class MultiHeadAttention(nn.Module):
    """Multi-head attention mechanism"""
    
    def __init__(self, embedding_dim, num_heads):
        super(MultiHeadAttention, self).__init__()
        self.embedding_dim = embedding_dim
        self.num_heads = num_heads
        self.head_dim = embedding_dim // num_heads
        
        assert (
            self.head_dim * num_heads == embedding_dim
        ), "embedding_dim must be divisible by num_heads"
        
        self.W_q = nn.Linear(embedding_dim, embedding_dim)
        self.W_k = nn.Linear(embedding_dim, embedding_dim)
        self.W_v = nn.Linear(embedding_dim, embedding_dim)
        self.W_o = nn.Linear(embedding_dim, embedding_dim)
        
    def forward(self, query, key, value, mask=None):
        batch_size = query.size(0)
        
        # Linear transformations
        Q = self.W_q(query)
        K = self.W_k(key)
        V = self.W_v(value)
        
        # Split into heads
        Q = Q.view(batch_size, -1, self.num_heads, self.head_dim).transpose(1, 2)
        K = K.view(batch_size, -1, self.num_heads, self.head_dim).transpose(1, 2)
        V = V.view(batch_size, -1, self.num_heads, self.head_dim).transpose(1, 2)
        
        # Scaled dot-product attention
        scores = torch.matmul(Q, K.transpose(-2, -1)) / torch.sqrt(torch.tensor(self.head_dim, dtype=torch.float32))
        
        if mask is not None:
            scores = scores.masked_fill(mask == 0, -1e9)
        
        attention = torch.softmax(scores, dim=-1)
        
        # Apply attention to values
        x = torch.matmul(attention, V)
        
        # Concatenate heads
        x = x.transpose(1, 2).contiguous().view(batch_size, -1, self.embedding_dim)
        
        # Final linear transformation
        x = self.W_o(x)
        
        return x


class FeedForward(nn.Module):
    """Feed-forward network"""
    
    def __init__(self, embedding_dim, hidden_dim=None):
        super(FeedForward, self).__init__()
        if hidden_dim is None:
            hidden_dim = embedding_dim * 4
            
        self.net = nn.Sequential(
            nn.Linear(embedding_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, embedding_dim)
        )
        
    def forward(self, x):
        return self.net(x)


class TransformerLayer(nn.Module):
    """Single transformer layer"""
    
    def __init__(self, embedding_dim, num_heads):
        super(TransformerLayer, self).__init__()
        self.attention = MultiHeadAttention(embedding_dim, num_heads)
        self.feed_forward = FeedForward(embedding_dim)
        self.norm1 = nn.LayerNorm(embedding_dim)
        self.norm2 = nn.LayerNorm(embedding_dim)
        
    def forward(self, x, mask=None):
        # Multi-head attention with residual connection
        attn_out = self.attention(x, x, x, mask)
        x = self.norm1(x + attn_out)
        
        # Feed-forward with residual connection
        ff_out = self.feed_forward(x)
        x = self.norm2(x + ff_out)
        
        return x


class SimpleTransformer(nn.Module):
    """Simple transformer model"""
    
    def __init__(self, vocab_size, embedding_dim, num_heads, num_layers, max_length=512):
        super(SimpleTransformer, self).__init__()
        self.embedding_dim = embedding_dim
        self.max_length = max_length
        
        # Embedding layers
        self.token_embedding = nn.Embedding(vocab_size, embedding_dim)
        self.position_embedding = nn.Embedding(max_length, embedding_dim)
        
        # Transformer layers
        self.layers = nn.ModuleList([
            TransformerLayer(embedding_dim, num_heads) 
            for _ in range(num_layers)
        ])
        
        # Output layer
        self.output_layer = nn.Linear(embedding_dim, vocab_size)
        
    def forward(self, x, mask=None):
        batch_size, seq_length = x.size()
        
        # Create position indices
        positions = torch.arange(0, seq_length).expand(batch_size, seq_length)
        
        # Apply embeddings
        x = self.token_embedding(x) + self.position_embedding(positions)
        
        # Pass through transformer layers
        for layer in self.layers:
            x = layer(x, mask)
        
        # Output projection
        x = self.output_layer(x)
        
        return x


class TransformerDemo:
    """Transformer demonstrations"""
    
    @staticmethod
    def generate_sequence_data(n_samples=1000, seq_length=20, vocab_size=100):
        """Generate sample sequence data"""
        X = []
        y = []
        
        for i in range(n_samples):
            # Generate a simple sequence pattern
            start_token = np.random.randint(1, vocab_size - 10)  # Avoid 0 (pad) and high numbers
            
            sequence = []
            for j in range(seq_length - 1):
                # Simple pattern: increment by 1, wrapping around
                token = (start_token + j) % vocab_size
                sequence.append(token)
            
            # Add end token (0)
            sequence.append(0)
            
            X.append(sequence[:-1])  # Input (without last token)
            y.append(sequence[1:])   # Target (shifted by one)
        
        return np.array(X, dtype=np.int64), np.array(y, dtype=np.int64)
    
    @staticmethod
    def basic_transformer():
        """Basic transformer example"""
        print("Basic Transformer Example:")
        print("-" * 25)
        
        # Generate data
        X, y = TransformerDemo.generate_sequence_data(1000, 10, 50)
        
        # Split data
        X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
        
        # Convert to PyTorch tensors
        X_train_tensor = torch.LongTensor(X_train)
        y_train_tensor = torch.LongTensor(y_train)
        X_test_tensor = torch.LongTensor(X_test)
        y_test_tensor = torch.LongTensor(y_test)
        
        # Create model
        model = SimpleTransformer(
            vocab_size=50,
            embedding_dim=32,
            num_heads=4,
            num_layers=2,
            max_length=10
        )
        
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
        n_epochs = 50
        train_losses = []
        
        print("\nTraining Transformer...")
        for epoch in range(n_epochs):
            model.train()
            optimizer.zero_grad()
            
            # Forward pass
            outputs = model(X_train_tensor)
            loss = criterion(outputs.view(-1, 50), y_train_tensor.view(-1))
            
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
            train_loss = criterion(train_outputs.view(-1, 50), y_train_tensor.view(-1)).item()
            
            test_outputs = model(X_test_tensor)
            test_loss = criterion(test_outputs.view(-1, 50), y_test_tensor.view(-1)).item()
        
        print(f"\nTransformer Results:")
        print(f"  Final training loss: {train_losses[-1]:.4f}")
        print(f"  Training loss: {train_loss:.4f}")
        print(f"  Test loss: {test_loss:.4f}")
        
        # Plot training loss
        plt.figure(figsize=(10, 4))
        plt.plot(train_losses)
        plt.xlabel('Epoch')
        plt.ylabel('Loss')
        plt.title('Training Loss for Transformer')
        plt.grid(True, alpha=0.3)
        plt.show()
        
        # Show sample predictions
        print("\nSample predictions:")
        with torch.no_grad():
            sample_predictions = model(X_test_tensor[:5])
            for i in range(5):
                actual = y_test_tensor[i]
                predicted = torch.argmax(sample_predictions[i], dim=-1)
                print(f"  Sample {i+1}:")
                print(f"    Actual:    {actual.tolist()}")
                print(f"    Predicted: {predicted.tolist()}")
        
        return model, train_losses
    
    @staticmethod
    def visualize_attention():
        """Visualize attention mechanism"""
        print("\n\nVisualizing Attention Mechanism:")
        print("-" * 30)
        
        # Create a simple attention layer
        attention = MultiHeadAttention(embedding_dim=16, num_heads=2)
        
        # Create sample input
        batch_size, seq_length, embedding_dim = 2, 5, 16
        x = torch.randn(batch_size, seq_length, embedding_dim)
        
        # Compute attention
        with torch.no_grad():
            output = attention(x, x, x)
        
        print(f"Input shape: {x.shape}")
        print(f"Output shape: {output.shape}")
        print("Attention mechanism successfully computed!")
        
        return attention
    
    @staticmethod
    def compare_transformer_configs():
        """Compare different transformer configurations"""
        print("\n\nComparing Transformer Configurations:")
        print("-" * 35)
        
        # Generate data
        X, y = TransformerDemo.generate_sequence_data(500, 10, 50)
        
        # Split data
        X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
        
        # Convert to PyTorch tensors
        X_train_tensor = torch.LongTensor(X_train)
        y_train_tensor = torch.LongTensor(y_train)
        X_test_tensor = torch.LongTensor(X_test)
        y_test_tensor = torch.LongTensor(y_test)
        
        # Test different configurations
        configs = [
            {"name": "Small (2 layers, 2 heads)", "layers": 2, "heads": 2},
            {"name": "Medium (4 layers, 4 heads)", "layers": 4, "heads": 4},
            {"name": "Large (6 layers, 8 heads)", "layers": 6, "heads": 8}
        ]
        
        results = {}
        
        for config in configs:
            print(f"\nTraining {config['name']}...")
            
            # Create model
            model = SimpleTransformer(
                vocab_size=50,
                embedding_dim=32,
                num_heads=config["heads"],
                num_layers=config["layers"],
                max_length=10
            )
            
            # Define loss function and optimizer
            criterion = nn.CrossEntropyLoss()
            optimizer = optim.Adam(model.parameters(), lr=0.001)
            
            # Training loop (10 epochs for comparison)
            n_epochs = 10
            for epoch in range(n_epochs):
                model.train()
                optimizer.zero_grad()
                
                # Forward pass
                outputs = model(X_train_tensor)
                loss = criterion(outputs.view(-1, 50), y_train_tensor.view(-1))
                
                # Backward pass and optimization
                loss.backward()
                optimizer.step()
            
            # Evaluate model
            model.eval()
            with torch.no_grad():
                test_outputs = model(X_test_tensor)
                test_loss = criterion(test_outputs.view(-1, 50), y_test_tensor.view(-1)).item()
            
            print(f"  {config['name']} test loss: {test_loss:.4f}")
            results[config["name"]] = test_loss
        
        # Sort results
        sorted_results = sorted(results.items(), key=lambda x: x[1])
        print(f"\nConfiguration Comparison:")
        for name, loss in sorted_results:
            print(f"  {name}: {loss:.4f}")
        
        return results


def demonstrate_transformer():
    """Demonstrate transformer concepts"""
    # Basic transformer
    TransformerDemo.basic_transformer()
    
    # Visualize attention
    TransformerDemo.visualize_attention()
    
    # Compare configurations
    TransformerDemo.compare_transformer_configs()


if __name__ == "__main__":
    demonstrate_transformer()