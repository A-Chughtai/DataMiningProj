"""
GAN Components for Anomaly Detection
Generator and Discriminator networks to learn realistic normal patterns
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Tuple


class Generator(nn.Module):
    """
    Generator network that learns to generate realistic normal time series patterns
    Takes noise and encoded features as input
    """
    
    def __init__(self,
                 noise_dim: int = 64,
                 feature_dim: int = 128,
                 hidden_dim: int = 256,
                 output_dim: int = 4,
                 seq_len: int = 100):
        """
        Args:
            noise_dim: Dimension of noise vector
            feature_dim: Dimension of encoded features
            hidden_dim: Hidden layer dimension
            output_dim: Output feature dimension
            seq_len: Sequence length
        """
        super().__init__()
        
        self.noise_dim = noise_dim
        self.feature_dim = feature_dim
        self.seq_len = seq_len
        
        # Input: noise + features
        input_dim = noise_dim + feature_dim
        
        # Generator network (using LayerNorm instead of BatchNorm to handle batch_size=1)
        self.fc_layers = nn.Sequential(
            nn.Linear(input_dim, hidden_dim * 2),
            nn.LayerNorm(hidden_dim * 2),
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Linear(hidden_dim * 2, hidden_dim * 4),
            nn.LayerNorm(hidden_dim * 4),
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Linear(hidden_dim * 4, hidden_dim * seq_len),
            nn.LayerNorm(hidden_dim * seq_len),
            nn.ReLU()
        )
        
        # Output projection to sequence
        self.output_projection = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.ReLU(),
            nn.Linear(hidden_dim // 2, output_dim)
        )
    
    def forward(self, noise: torch.Tensor, features: torch.Tensor) -> torch.Tensor:
        """
        Generate synthetic time series
        
        Args:
            noise: Random noise of shape (batch_size, noise_dim)
            features: Encoded features of shape (batch_size, feature_dim)
        
        Returns:
            Generated sequence of shape (batch_size, seq_len, output_dim)
        """
        # Concatenate noise and features
        combined = torch.cat([noise, features], dim=1)
        
        # Pass through FC layers
        hidden = self.fc_layers(combined)
        
        # Reshape to (batch_size, seq_len, hidden_dim)
        batch_size = noise.size(0)
        hidden = hidden.view(batch_size, self.seq_len, -1)
        
        # Project to output dimension
        output = self.output_projection(hidden)
        
        return output


class Discriminator(nn.Module):
    """
    Discriminator network that distinguishes between real and generated sequences
    Also helps identify anomalous patterns
    """
    
    def __init__(self,
                 input_dim: int = 4,
                 hidden_dim: int = 256,
                 seq_len: int = 100):
        """
        Args:
            input_dim: Input feature dimension
            hidden_dim: Hidden layer dimension
            seq_len: Sequence length
        """
        super().__init__()
        
        self.seq_len = seq_len
        
        # Convolutional layers for sequence processing
        self.conv_layers = nn.Sequential(
            # First conv block
            nn.Conv1d(input_dim, hidden_dim // 4, kernel_size=7, padding=3),
            nn.BatchNorm1d(hidden_dim // 4),
            nn.LeakyReLU(0.2),
            nn.Dropout(0.2),
            
            # Second conv block
            nn.Conv1d(hidden_dim // 4, hidden_dim // 2, kernel_size=5, padding=2),
            nn.BatchNorm1d(hidden_dim // 2),
            nn.LeakyReLU(0.2),
            nn.Dropout(0.2),
            
            # Third conv block
            nn.Conv1d(hidden_dim // 2, hidden_dim, kernel_size=3, padding=1),
            nn.BatchNorm1d(hidden_dim),
            nn.LeakyReLU(0.2),
        )
        
        # Global pooling
        self.global_pool = nn.AdaptiveAvgPool1d(1)
        
        # Classification head
        self.classifier = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.LeakyReLU(0.2),
            nn.Dropout(0.3),
            nn.Linear(hidden_dim // 2, 1),
            nn.Sigmoid()  # Output probability of being real
        )
    
    def forward(self, sequence: torch.Tensor) -> torch.Tensor:
        """
        Discriminate real vs generated sequences
        
        Args:
            sequence: Input sequence of shape (batch_size, seq_len, input_dim)
        
        Returns:
            Probability of being real (batch_size, 1)
        """
        # Convert to (batch_size, input_dim, seq_len) for conv1d
        x = sequence.transpose(1, 2)
        
        # Apply convolutional layers
        x = self.conv_layers(x)
        
        # Global pooling
        x = self.global_pool(x).squeeze(-1)  # (batch_size, hidden_dim)
        
        # Classification
        output = self.classifier(x)
        
        return output


class GANLoss(nn.Module):
    """GAN loss functions"""
    
    def __init__(self, use_lsgan: bool = True):
        """
        Args:
            use_lsgan: Use Least Squares GAN loss instead of standard GAN loss
        """
        super().__init__()
        self.use_lsgan = use_lsgan
    
    def discriminator_loss(self,
                          real_pred: torch.Tensor,
                          fake_pred: torch.Tensor) -> torch.Tensor:
        """
        Compute discriminator loss
        
        Args:
            real_pred: Discriminator predictions on real data
            fake_pred: Discriminator predictions on fake data
        
        Returns:
            Discriminator loss
        """
        if self.use_lsgan:
            # Least Squares GAN loss
            real_loss = 0.5 * ((real_pred - 1.0) ** 2).mean()
            fake_loss = 0.5 * (fake_pred ** 2).mean()
        else:
            # Standard GAN loss (binary cross entropy)
            real_loss = F.binary_cross_entropy(real_pred, torch.ones_like(real_pred))
            fake_loss = F.binary_cross_entropy(fake_pred, torch.zeros_like(fake_pred))
        
        return real_loss + fake_loss
    
    def generator_loss(self, fake_pred: torch.Tensor) -> torch.Tensor:
        """
        Compute generator loss
        
        Args:
            fake_pred: Discriminator predictions on fake data
        
        Returns:
            Generator loss
        """
        if self.use_lsgan:
            # Least Squares GAN loss
            return 0.5 * ((fake_pred - 1.0) ** 2).mean()
        else:
            # Standard GAN loss
            return F.binary_cross_entropy(fake_pred, torch.ones_like(fake_pred))


class GANTrainer:
    """
    Helper class for training GAN components
    """
    
    def __init__(self,
                 generator: Generator,
                 discriminator: Discriminator,
                 gan_loss: GANLoss,
                 device: torch.device):
        self.generator = generator
        self.discriminator = discriminator
        self.gan_loss = gan_loss
        self.device = device
    
    def train_discriminator(self,
                           real_sequences: torch.Tensor,
                           noise: torch.Tensor,
                           features: torch.Tensor,
                           optimizer_d: torch.optim.Optimizer) -> float:
        """
        Train discriminator for one step
        
        Returns:
            Discriminator loss
        """
        self.discriminator.zero_grad()
        
        # Real sequences
        real_pred = self.discriminator(real_sequences)
        
        # Generated sequences
        with torch.no_grad():
            fake_sequences = self.generator(noise, features)
        fake_pred = self.discriminator(fake_sequences)
        
        # Compute loss
        d_loss = self.gan_loss.discriminator_loss(real_pred, fake_pred)
        
        # Backward pass
        d_loss.backward()
        optimizer_d.step()
        
        return d_loss.item()
    
    def train_generator(self,
                       noise: torch.Tensor,
                       features: torch.Tensor,
                       optimizer_g: torch.optim.Optimizer) -> float:
        """
        Train generator for one step
        
        Returns:
            Generator loss
        """
        self.generator.zero_grad()
        
        # Generate sequences
        fake_sequences = self.generator(noise, features)
        fake_pred = self.discriminator(fake_sequences)
        
        # Compute loss
        g_loss = self.gan_loss.generator_loss(fake_pred)
        
        # Backward pass
        g_loss.backward()
        optimizer_g.step()
        
        return g_loss.item()

