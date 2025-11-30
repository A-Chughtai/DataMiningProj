"""
Transformer Architecture for Time Series Anomaly Detection
Implements encoder-decoder transformer for sequence reconstruction
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import math
from typing import Optional, Tuple


class PositionalEncoding(nn.Module):
    """Positional encoding for transformer"""
    
    def __init__(self, d_model: int, max_len: int = 5000, dropout: float = 0.1):
        super().__init__()
        self.dropout = nn.Dropout(p=dropout)
        
        position = torch.arange(max_len).unsqueeze(1)
        div_term = torch.exp(torch.arange(0, d_model, 2) * (-math.log(10000.0) / d_model))
        pe = torch.zeros(max_len, d_model)
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        pe = pe.unsqueeze(0)
        self.register_buffer('pe', pe)
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x: Tensor of shape (batch_size, seq_len, d_model)
        """
        x = x + self.pe[:, :x.size(1), :]
        return self.dropout(x)


class TransformerEncoder(nn.Module):
    """Transformer encoder for feature extraction"""
    
    def __init__(self, 
                 d_model: int = 128,
                 nhead: int = 8,
                 num_layers: int = 4,
                 dim_feedforward: int = 512,
                 dropout: float = 0.1,
                 max_len: int = 5000):
        super().__init__()
        
        self.d_model = d_model
        
        # Input projection
        self.input_projection = nn.Linear(4, d_model)  # 4 features: consumption, hour, day, month
        
        # Positional encoding
        self.pos_encoder = PositionalEncoding(d_model, max_len, dropout)
        
        # Transformer encoder layers
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=nhead,
            dim_feedforward=dim_feedforward,
            dropout=dropout,
            batch_first=True
        )
        self.transformer_encoder = nn.TransformerEncoder(encoder_layer, num_layers=num_layers)
        
        self.dropout = nn.Dropout(dropout)
    
    def forward(self, x: torch.Tensor, mask: Optional[torch.Tensor] = None) -> torch.Tensor:
        """
        Args:
            x: Input tensor of shape (batch_size, seq_len, n_features)
            mask: Optional attention mask
        
        Returns:
            Encoded representation of shape (batch_size, seq_len, d_model)
        """
        # Project input to d_model
        x = self.input_projection(x)
        
        # Add positional encoding
        x = self.pos_encoder(x)
        
        # Apply transformer encoder
        encoded = self.transformer_encoder(x, src_key_padding_mask=mask)
        
        return encoded


class TransformerDecoder(nn.Module):
    """Transformer decoder for sequence reconstruction"""
    
    def __init__(self,
                 d_model: int = 128,
                 nhead: int = 8,
                 num_layers: int = 4,
                 dim_feedforward: int = 512,
                 dropout: float = 0.1,
                 output_dim: int = 4,
                 max_len: int = 5000):
        super().__init__()
        
        self.d_model = d_model
        
        # Positional encoding
        self.pos_encoder = PositionalEncoding(d_model, max_len, dropout)
        
        # Transformer decoder layers
        decoder_layer = nn.TransformerDecoderLayer(
            d_model=d_model,
            nhead=nhead,
            dim_feedforward=dim_feedforward,
            dropout=dropout,
            batch_first=True
        )
        self.transformer_decoder = nn.TransformerDecoder(decoder_layer, num_layers=num_layers)
        
        # Output projection
        self.output_projection = nn.Linear(d_model, output_dim)
        
        self.dropout = nn.Dropout(dropout)
    
    def forward(self, 
                memory: torch.Tensor,
                tgt: Optional[torch.Tensor] = None,
                tgt_mask: Optional[torch.Tensor] = None,
                memory_mask: Optional[torch.Tensor] = None) -> torch.Tensor:
        """
        Args:
            memory: Encoder output of shape (batch_size, seq_len, d_model)
            tgt: Target sequence (for training) or None (for inference)
            tgt_mask: Target mask
            memory_mask: Memory mask
        
        Returns:
            Reconstructed sequence of shape (batch_size, seq_len, output_dim)
        """
        if tgt is None:
            # Use memory as initial target (autoencoder mode)
            tgt = memory
        
        # Add positional encoding
        tgt = self.pos_encoder(tgt)
        
        # Apply transformer decoder
        decoded = self.transformer_decoder(
            tgt, memory, 
            tgt_mask=tgt_mask,
            memory_key_padding_mask=memory_mask
        )
        
        # Project to output dimension
        output = self.output_projection(decoded)
        
        return output


class TransformerAutoencoder(nn.Module):
    """
    Complete Transformer Autoencoder for time series reconstruction
    Used for anomaly detection via reconstruction error
    """
    
    def __init__(self,
                 d_model: int = 128,
                 nhead: int = 8,
                 num_encoder_layers: int = 4,
                 num_decoder_layers: int = 4,
                 dim_feedforward: int = 512,
                 dropout: float = 0.1,
                 input_dim: int = 4,
                 max_len: int = 5000):
        super().__init__()
        
        self.encoder = TransformerEncoder(
            d_model=d_model,
            nhead=nhead,
            num_layers=num_encoder_layers,
            dim_feedforward=dim_feedforward,
            dropout=dropout,
            max_len=max_len
        )
        
        self.decoder = TransformerDecoder(
            d_model=d_model,
            nhead=nhead,
            num_layers=num_decoder_layers,
            dim_feedforward=dim_feedforward,
            dropout=dropout,
            output_dim=input_dim,
            max_len=max_len
        )
        
        # Feature extractor for contrastive learning
        self.feature_extractor = nn.Sequential(
            nn.Linear(d_model, dim_feedforward),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(dim_feedforward, d_model)
        )
    
    def encode(self, x: torch.Tensor) -> torch.Tensor:
        """Encode input sequence"""
        return self.encoder(x)
    
    def decode(self, encoded: torch.Tensor) -> torch.Tensor:
        """Decode encoded representation"""
        return self.decoder(encoded)
    
    def extract_features(self, x: torch.Tensor) -> torch.Tensor:
        """Extract features for contrastive learning"""
        encoded = self.encode(x)
        # Use mean pooling over time dimension
        pooled = encoded.mean(dim=1)  # (batch_size, d_model)
        features = self.feature_extractor(pooled)
        return features
    
    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Forward pass
        
        Returns:
            reconstructed: Reconstructed sequence
            features: Extracted features for contrastive learning
        """
        encoded = self.encode(x)
        reconstructed = self.decode(encoded)
        features = self.extract_features(x)
        
        return reconstructed, features
    
    def get_reconstruction_error(self, x: torch.Tensor) -> torch.Tensor:
        """
        Compute reconstruction error for anomaly detection
        
        Returns:
            Error per sample of shape (batch_size,)
        """
        with torch.no_grad():
            reconstructed, _ = self.forward(x)
            # Mean squared error per sample
            error = F.mse_loss(reconstructed, x, reduction='none')
            error = error.mean(dim=(1, 2))  # Average over time and features
        return error

