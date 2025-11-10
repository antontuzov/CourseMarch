"""
Generative Adversarial Network (GAN) Implementation with PyTorch
Week 9: Modern Deep Learning
"""

import torch
import torch.nn as nn
import torch.optim as optim
import numpy as np
import matplotlib.pyplot as plt
from sklearn.datasets import make_classification, make_circles
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler


class Generator(nn.Module):
    """Generator network"""
    
    def __init__(self, latent_dim, output_dim):
        super(Generator, self).__init__()
        self.model = nn.Sequential(
            nn.Linear(latent_dim, 128),
            nn.ReLU(),
            nn.Linear(128, 256),
            nn.ReLU(),
            nn.Linear(256, output_dim),
            nn.Tanh()  # Output values between -1 and 1
        )
    
    def forward(self, x):
        return self.model(x)


class Discriminator(nn.Module):
    """Discriminator network"""
    
    def __init__(self, input_dim):
        super(Discriminator, self).__init__()
        self.model = nn.Sequential(
            nn.Linear(input_dim, 256),
            nn.LeakyReLU(0.2),
            nn.Linear(256, 128),
            nn.LeakyReLU(0.2),
            nn.Linear(128, 1),
            nn.Sigmoid()  # Output probability between 0 and 1
        )
    
    def forward(self, x):
        return self.model(x)


class GAN:
    """GAN implementation"""
    
    def __init__(self, latent_dim, data_dim):
        self.latent_dim = latent_dim
        self.data_dim = data_dim
        
        # Create generator and discriminator
        self.generator = Generator(latent_dim, data_dim)
        self.discriminator = Discriminator(data_dim)
        
        # Loss function
        self.criterion = nn.BCELoss()
        
        # Optimizers
        self.optimizer_G = optim.Adam(self.generator.parameters(), lr=0.0002, betas=(0.5, 0.999))
        self.optimizer_D = optim.Adam(self.discriminator.parameters(), lr=0.0002, betas=(0.5, 0.999))
    
    def train(self, real_data, epochs=1000, batch_size=64):
        """Train the GAN"""
        generator_losses = []
        discriminator_losses = []
        
        # Convert to PyTorch tensor
        real_data_tensor = torch.FloatTensor(real_data)
        
        print("Training GAN...")
        
        for epoch in range(epochs):
            total_g_loss = 0
            total_d_loss = 0
            num_batches = 0
            
            # Shuffle data
            indices = torch.randperm(real_data_tensor.size(0))
            shuffled_data = real_data_tensor[indices]
            
            # Process data in batches
            for i in range(0, shuffled_data.size(0), batch_size):
                batch = shuffled_data[i:i+batch_size]
                batch_size_actual = batch.size(0)
                
                # Train discriminator
                d_loss = self._train_discriminator(batch)
                total_d_loss += d_loss
                
                # Train generator
                g_loss = self._train_generator(batch_size_actual)
                total_g_loss += g_loss
                
                num_batches += 1
            
            # Average losses for this epoch
            avg_g_loss = total_g_loss / num_batches
            avg_d_loss = total_d_loss / num_batches
            
            generator_losses.append(avg_g_loss)
            discriminator_losses.append(avg_d_loss)
            
            # Print progress
            if (epoch + 1) % 100 == 0:
                print(f'Epoch [{epoch+1}/{epochs}], G Loss: {avg_g_loss:.4f}, D Loss: {avg_d_loss:.4f}')
        
        return generator_losses, discriminator_losses
    
    def _train_discriminator(self, real_batch):
        """Train discriminator for one batch"""
        batch_size = real_batch.size(0)
        
        # Create labels
        real_labels = torch.ones(batch_size, 1)
        fake_labels = torch.zeros(batch_size, 1)
        
        # Train on real data
        self.optimizer_D.zero_grad()
        real_output = self.discriminator(real_batch)
        real_loss = self.criterion(real_output, real_labels)
        
        # Train on fake data
        noise = torch.randn(batch_size, self.latent_dim)
        fake_data = self.generator(noise)
        fake_output = self.discriminator(fake_data.detach())
        fake_loss = self.criterion(fake_output, fake_labels)
        
        # Total discriminator loss
        d_loss = real_loss + fake_loss
        d_loss.backward()
        self.optimizer_D.step()
        
        return d_loss.item()
    
    def _train_generator(self, batch_size):
        """Train generator for one batch"""
        # Create labels (generator wants discriminator to think fake data is real)
        real_labels = torch.ones(batch_size, 1)
        
        # Train generator
        self.optimizer_G.zero_grad()
        noise = torch.randn(batch_size, self.latent_dim)
        fake_data = self.generator(noise)
        fake_output = self.discriminator(fake_data)
        g_loss = self.criterion(fake_output, real_labels)
        g_loss.backward()
        self.optimizer_G.step()
        
        return g_loss.item()
    
    def generate_samples(self, n_samples):
        """Generate new samples"""
        with torch.no_grad():
            noise = torch.randn(n_samples, self.latent_dim)
            samples = self.generator(noise)
        return samples.numpy()


class GANDemo:
    """GAN demonstrations"""
    
    @staticmethod
    def generate_real_data(n_samples=1000):
        """Generate sample 2D data (points in circles)"""
        # Generate data in two concentric circles
        X, _ = make_circles(n_samples=n_samples, noise=0.1, factor=0.3, random_state=42)
        return X
    
    @staticmethod
    def basic_gan():
        """Basic GAN example"""
        print("Basic GAN Example:")
        print("-" * 15)
        
        # Generate real data
        real_data = GANDemo.generate_real_data(1000)
        
        # Scale data to [-1, 1] range for Tanh activation
        scaler = StandardScaler()
        real_data_scaled = scaler.fit_transform(real_data)
        
        print(f"Generated {real_data_scaled.shape[0]} real samples in {real_data_scaled.shape[1]}D space")
        
        # Show sample real data
        print("\nSample real data points:")
        for i in range(5):
            print(f"  Point {i+1}: [{real_data_scaled[i, 0]:.4f}, {real_data_scaled[i, 1]:.4f}]")
        
        # Create GAN
        print("\nCreating GAN model...")
        gan = GAN(latent_dim=10, data_dim=2)
        
        print("GAN architecture:")
        print("  Generator:")
        print("    - Layer 1: 10 -> 128 (ReLU)")
        print("    - Layer 2: 128 -> 256 (ReLU)")
        print("    - Layer 3: 256 -> 2 (Tanh)")
        print("  Discriminator:")
        print("    - Layer 1: 2 -> 256 (LeakyReLU)")
        print("    - Layer 2: 256 -> 128 (LeakyReLU)")
        print("    - Layer 3: 128 -> 1 (Sigmoid)")
        
        # Train GAN
        print("\nTraining GAN...")
        generator_losses, discriminator_losses = gan.train(real_data_scaled, epochs=500, batch_size=64)
        
        # Show final losses
        print(f"\nFinal losses:")
        print(f"  Generator loss: {generator_losses[-1]:.4f}")
        print(f"  Discriminator loss: {discriminator_losses[-1]:.4f}")
        
        # Generate new samples
        print("\nGenerating new samples...")
        fake_samples_scaled = gan.generate_samples(100)
        fake_samples = scaler.inverse_transform(fake_samples_scaled)
        
        print("Generated samples:")
        for i in range(5):
            print(f"  Sample {i+1}: [{fake_samples[i, 0]:.4f}, {fake_samples[i, 1]:.4f}]")
        
        # Compare distributions
        print("\nComparing distributions:")
        real_mean = np.mean(real_data, axis=0)
        fake_mean = np.mean(fake_samples, axis=0)
        
        print(f"  Real data mean: [{real_mean[0]:.4f}, {real_mean[1]:.4f}]")
        print(f"  Generated data mean: [{fake_mean[0]:.4f}, {fake_mean[1]:.4f}]")
        
        # Convert to numpy arrays with explicit typing to ensure proper indexing
        real_data_np: np.ndarray = np.asarray(real_data)
        fake_samples_np: np.ndarray = np.asarray(fake_samples)
        
        # Visualize results
        plt.figure(figsize=(15, 5))
        
        # Real data
        plt.subplot(1, 3, 1)
        plt.scatter(real_data_np[:, 0], real_data_np[:, 1], alpha=0.6, label='Real Data')
        plt.xlabel('X')
        plt.ylabel('Y')
        plt.title('Real Data Distribution')
        plt.legend()
        plt.grid(True, alpha=0.3)
        
        # Generated data
        plt.subplot(1, 3, 2)
        plt.scatter(fake_samples_np[:, 0], fake_samples_np[:, 1], alpha=0.6, label='Generated Data', color='orange')
        plt.xlabel('X')
        plt.ylabel('Y')
        plt.title('Generated Data Distribution')
        plt.legend()
        plt.grid(True, alpha=0.3)
        
        # Combined
        plt.subplot(1, 3, 3)
        plt.scatter(real_data_np[:, 0], real_data_np[:, 1], alpha=0.6, label='Real Data')
        plt.scatter(fake_samples_np[:, 0], fake_samples_np[:, 1], alpha=0.6, label='Generated Data', color='orange')
        plt.xlabel('X')
        plt.ylabel('Y')
        plt.title('Real vs Generated Data')
        plt.legend()
        plt.grid(True, alpha=0.3)
        
        plt.tight_layout()
        plt.show()
        
        # Plot training losses
        plt.figure(figsize=(12, 4))
        
        plt.subplot(1, 2, 1)
        plt.plot(generator_losses, label='Generator')
        plt.xlabel('Epoch')
        plt.ylabel('Loss')
        plt.title('Generator Loss')
        plt.legend()
        plt.grid(True, alpha=0.3)
        
        plt.subplot(1, 2, 2)
        plt.plot(discriminator_losses, label='Discriminator', color='orange')
        plt.xlabel('Epoch')
        plt.ylabel('Loss')
        plt.title('Discriminator Loss')
        plt.legend()
        plt.grid(True, alpha=0.3)
        
        plt.tight_layout()
        plt.show()
        
        return gan, generator_losses, discriminator_losses
    
    @staticmethod
    def visualize_training_progress():
        """Visualize GAN training progress"""
        print("\n\nVisualizing GAN Training Progress:")
        print("-" * 30)
        
        # Generate real data
        real_data = GANDemo.generate_real_data(500)
        scaler = StandardScaler()
        real_data_scaled = scaler.fit_transform(real_data)
        
        # Create GAN
        gan = GAN(latent_dim=10, data_dim=2)
        
        # Train for a few epochs and visualize progress
        epochs_to_visualize = [0, 50, 100, 200]
        fig, axes = plt.subplots(2, 2, figsize=(12, 10))
        axes = axes.flatten()
        
        # Convert to numpy array for consistent indexing
        real_data_np: np.ndarray = np.asarray(real_data)
        
        for i, epoch in enumerate(epochs_to_visualize):
            if epoch > 0:
                # Train for a few epochs
                gan.train(real_data_scaled, epochs=epoch - (epochs_to_visualize[i-1] if i > 0 else 0), batch_size=32)
            
            # Generate samples
            fake_samples_scaled = gan.generate_samples(200)
            fake_samples = scaler.inverse_transform(fake_samples_scaled)
            fake_samples_np: np.ndarray = np.asarray(fake_samples)
            
            # Plot
            axes[i].scatter(real_data_np[:, 0], real_data_np[:, 1], alpha=0.6, label='Real Data')
            axes[i].scatter(fake_samples_np[:, 0], fake_samples_np[:, 1], alpha=0.6, label='Generated Data', color='orange')
            axes[i].set_xlabel('X')
            axes[i].set_ylabel('Y')
            axes[i].set_title(f'Epoch {epoch}')
            axes[i].legend()
            axes[i].grid(True, alpha=0.3)
        
        plt.tight_layout()
        plt.show()
        
        return gan
    
    @staticmethod
    def compare_gan_configs():
        """Compare different GAN configurations"""
        print("\n\nComparing GAN Configurations:")
        print("-" * 25)
        
        # Generate real data
        real_data = GANDemo.generate_real_data(500)
        scaler = StandardScaler()
        real_data_scaled = scaler.fit_transform(real_data)
        
        # Test different configurations
        configs = [
            {"name": "Small (10 latent dim)", "latent_dim": 10},
            {"name": "Medium (50 latent dim)", "latent_dim": 50},
            {"name": "Large (100 latent dim)", "latent_dim": 100}
        ]
        
        results = {}
        
        for config in configs:
            print(f"\nTraining {config['name']}...")
            
            # Create GAN
            gan = GAN(config["latent_dim"], 2)
            
            # Train for a few epochs (20 for comparison)
            generator_losses, discriminator_losses = gan.train(real_data_scaled, epochs=20, batch_size=32)
            
            # Final loss
            final_loss = (generator_losses[-1] + discriminator_losses[-1]) / 2
            print(f"  {config['name']} final average loss: {final_loss:.4f}")
            results[config["name"]] = final_loss
        
        # Sort results
        sorted_results = sorted(results.items(), key=lambda x: x[1])
        print(f"\nConfiguration Comparison:")
        for name, loss in sorted_results:
            print(f"  {name}: {loss:.4f}")
        
        return results


def demonstrate_gan():
    """Demonstrate GAN concepts"""
    # Basic GAN
    GANDemo.basic_gan()
    
    # Visualize training progress
    GANDemo.visualize_training_progress()
    
    # Compare configurations
    GANDemo.compare_gan_configs()


if __name__ == "__main__":
    demonstrate_gan()