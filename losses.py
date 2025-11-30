"""
Loss Functions for Anomaly Detection
Includes contrastive loss and reconstruction loss
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Tuple, Optional


class ContrastiveLoss(nn.Module):
    """
    Contrastive loss to enforce distinction between normal and anomalous patterns
    Uses InfoNCE (NT-Xent) loss formulation
    """
    
    def __init__(self, temperature: float = 0.07, margin: float = 1.0):
        """
        Args:
            temperature: Temperature parameter for softmax
            margin: Margin for contrastive loss
        """
        super().__init__()
        self.temperature = temperature
        self.margin = margin
    
    def forward(self, 
                features: torch.Tensor, 
                labels: torch.Tensor) -> torch.Tensor:
        """
        Compute contrastive loss
        
        Args:
            features: Feature representations of shape (batch_size, feature_dim)
            labels: Binary labels (0=normal, 1=anomaly) of shape (batch_size,)
        
        Returns:
            Contrastive loss value
        """
        batch_size = features.size(0)
        
        # Normalize features
        features = F.normalize(features, p=2, dim=1)
        
        # Compute similarity matrix
        similarity_matrix = torch.matmul(features, features.t()) / self.temperature
        
        # Create mask for positive pairs (same class)
        labels = labels.unsqueeze(1)
        label_mask = (labels == labels.t()).float()
        
        # Remove diagonal (self-similarity)
        label_mask = label_mask - torch.eye(batch_size, device=features.device)
        
        # Separate positive and negative pairs
        positive_mask = label_mask
        negative_mask = 1 - label_mask - torch.eye(batch_size, device=features.device)
        
        # Compute positive and negative similarities
        positive_sim = similarity_matrix * positive_mask
        negative_sim = similarity_matrix * negative_mask
        
        # InfoNCE loss: maximize positive similarity, minimize negative similarity
        # For each sample, we want high similarity with same-class samples
        # and low similarity with different-class samples
        
        # Numerator: exp(positive_sim)
        # Denominator: exp(positive_sim) + sum(exp(negative_sim))
        
        # For each anchor, compute loss
        losses = []
        for i in range(batch_size):
            # Positive pairs for this anchor
            pos_indices = positive_mask[i].nonzero(as_tuple=True)[0]
            neg_indices = negative_mask[i].nonzero(as_tuple=True)[0]
            
            if len(pos_indices) > 0 and len(neg_indices) > 0:
                # Positive similarities
                pos_sim = similarity_matrix[i, pos_indices]
                
                # Negative similarities
                neg_sim = similarity_matrix[i, neg_indices]
                
                # Compute InfoNCE loss
                # log(exp(pos) / (exp(pos) + sum(exp(neg))))
                numerator = torch.exp(pos_sim).sum()
                denominator = numerator + torch.exp(neg_sim).sum()
                
                loss = -torch.log(numerator / (denominator + 1e-8))
                losses.append(loss)
            else:
                # Fallback: use margin-based contrastive loss
                # Pull same-class samples together, push different-class samples apart
                pos_sim = positive_sim[i].sum()
                neg_sim = negative_sim[i].sum()
                
                # Margin-based loss
                loss = F.relu(self.margin - pos_sim) + F.relu(neg_sim - (-self.margin))
                losses.append(loss)
        
        if len(losses) == 0:
            return torch.tensor(0.0, device=features.device, requires_grad=True)
        
        return torch.stack(losses).mean()


class ReconstructionLoss(nn.Module):
    """Reconstruction loss for autoencoder with class weighting"""
    
    def __init__(self, reduction: str = 'mean', anomaly_weight: float = 5.0):
        """
        Args:
            reduction: 'mean', 'sum', or 'none'
            anomaly_weight: Weight multiplier for anomaly samples (to handle class imbalance)
        """
        super().__init__()
        self.reduction = reduction
        self.anomaly_weight = anomaly_weight
    
    def forward(self, 
                reconstructed: torch.Tensor, 
                original: torch.Tensor,
                labels: Optional[torch.Tensor] = None) -> torch.Tensor:
        """
        Compute reconstruction loss (MSE) with optional class weighting
        
        Args:
            reconstructed: Reconstructed sequence
            original: Original sequence
            labels: Optional labels for class weighting (0=normal, 1=anomaly)
        
        Returns:
            Reconstruction loss
        """
        # Compute element-wise MSE
        mse = (reconstructed - original) ** 2
        
        # Apply class weighting if labels provided
        if labels is not None:
            # Create weight tensor: anomaly_weight for anomalies, 1.0 for normal
            weights = torch.where(labels == 1, 
                                 torch.tensor(self.anomaly_weight, device=labels.device),
                                 torch.tensor(1.0, device=labels.device))
            # Expand weights to match mse shape
            if len(mse.shape) > 1:
                weights = weights.view(-1, *([1] * (len(mse.shape) - 1)))
            mse = mse * weights
        
        if self.reduction == 'mean':
            return mse.mean()
        elif self.reduction == 'sum':
            return mse.sum()
        else:
            return mse


class CombinedLoss(nn.Module):
    """
    Combined loss function integrating reconstruction and contrastive losses
    with class imbalance handling
    """
    
    def __init__(self, 
                 reconstruction_weight: float = 1.0,
                 contrastive_weight: float = 0.5,
                 temperature: float = 0.07,
                 anomaly_weight: float = 5.0):
        """
        Args:
            reconstruction_weight: Weight for reconstruction loss
            contrastive_weight: Weight for contrastive loss
            temperature: Temperature for contrastive loss
            anomaly_weight: Weight multiplier for anomaly samples in reconstruction loss
        """
        super().__init__()
        self.reconstruction_weight = reconstruction_weight
        self.contrastive_weight = contrastive_weight
        
        self.reconstruction_loss = ReconstructionLoss(anomaly_weight=anomaly_weight)
        self.contrastive_loss = ContrastiveLoss(temperature=temperature)
    
    def forward(self,
                reconstructed: torch.Tensor,
                original: torch.Tensor,
                features: torch.Tensor,
                labels: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        Compute combined loss with class weighting
        
        Returns:
            total_loss: Combined loss
            recon_loss: Reconstruction loss
            cont_loss: Contrastive loss
        """
        # Reconstruction loss with class weighting
        recon_loss = self.reconstruction_loss(reconstructed, original, labels)
        
        # Contrastive loss
        cont_loss = self.contrastive_loss(features, labels)
        
        # Combined loss
        total_loss = (self.reconstruction_weight * recon_loss + 
                     self.contrastive_weight * cont_loss)
        
        return total_loss, recon_loss, cont_loss

