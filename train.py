"""
Main Training Script
Integrates all components: Transformer, Contrastive Loss, and GAN
"""

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
import numpy as np
from tqdm import tqdm
import os
import matplotlib.pyplot as plt
from sklearn.metrics import roc_auc_score, precision_recall_curve, auc, f1_score

from preprocessing import DataPreprocessor
from model import TransformerAutoencoder
from losses import CombinedLoss
from gan import Generator, Discriminator, GANLoss, GANTrainer


class AnomalyDetectionFramework:
    """
    Complete framework integrating:
    - Geometric masking for data augmentation
    - Transformer for feature extraction and reconstruction
    - Contrastive loss for representation learning
    - GAN for learning realistic normal patterns
    """
    
    def __init__(self,
                 d_model: int = 128,
                 nhead: int = 8,
                 num_encoder_layers: int = 4,
                 num_decoder_layers: int = 4,
                 dim_feedforward: int = 512,
                 dropout: float = 0.1,
                 noise_dim: int = 64,
                 device: str = 'cuda' if torch.cuda.is_available() else 'cpu'):
        """
        Initialize the framework
        
        Args:
            d_model: Transformer model dimension
            nhead: Number of attention heads
            num_encoder_layers: Number of encoder layers
            num_decoder_layers: Number of decoder layers
            dim_feedforward: Feedforward dimension
            dropout: Dropout rate
            noise_dim: GAN noise dimension
            device: Device to run on
        """
        self.device = torch.device(device)
        
        # Transformer autoencoder
        self.transformer = TransformerAutoencoder(
            d_model=d_model,
            nhead=nhead,
            num_encoder_layers=num_encoder_layers,
            num_decoder_layers=num_decoder_layers,
            dim_feedforward=dim_feedforward,
            dropout=dropout
        ).to(self.device)
        
        # GAN components
        self.generator = Generator(
            noise_dim=noise_dim,
            feature_dim=d_model,
            hidden_dim=256,
            output_dim=4,
            seq_len=100
        ).to(self.device)
        
        self.discriminator = Discriminator(
            input_dim=4,
            hidden_dim=256,
            seq_len=100
        ).to(self.device)
        
        # Loss functions with class imbalance handling
        self.combined_loss = CombinedLoss(
            reconstruction_weight=1.0,
            contrastive_weight=0.5,
            anomaly_weight=5.0  # Weight anomalies 5x more in reconstruction loss
        )
        self.gan_loss = GANLoss(use_lsgan=True)
        self.gan_trainer = GANTrainer(
            self.generator,
            self.discriminator,
            self.gan_loss,
            self.device
        )
        
        # Optimizers
        self.optimizer_transformer = optim.Adam(
            self.transformer.parameters(),
            lr=1e-4,
            weight_decay=1e-5
        )
        
        self.optimizer_generator = optim.Adam(
            self.generator.parameters(),
            lr=1e-4,
            weight_decay=1e-5
        )
        
        self.optimizer_discriminator = optim.Adam(
            self.discriminator.parameters(),
            lr=1e-4,
            weight_decay=1e-5
        )
        
        # Learning rate schedulers
        self.scheduler_transformer = optim.lr_scheduler.ReduceLROnPlateau(
            self.optimizer_transformer, mode='min', factor=0.5, patience=5
        )
        
        # Training history
        self.history = {
            'train_loss': [],
            'val_loss': [],
            'recon_loss': [],
            'cont_loss': [],
            'gan_g_loss': [],
            'gan_d_loss': []
        }
    
    def train_epoch(self, train_loader: DataLoader, epoch: int) -> dict:
        """Train for one epoch"""
        self.transformer.train()
        self.generator.train()
        self.discriminator.train()
        
        total_loss = 0
        total_recon_loss = 0
        total_cont_loss = 0
        total_gan_g_loss = 0
        total_gan_d_loss = 0
        
        # Track class distribution
        total_normal = 0
        total_anomaly = 0
        
        pbar = tqdm(train_loader, desc=f'Epoch {epoch}')
        
        for batch_idx, (sequences, labels) in enumerate(pbar):
            sequences = sequences.to(self.device)
            labels = labels.to(self.device)
            
            # Filter normal samples for GAN training
            normal_mask = (labels == 0)
            normal_sequences = sequences[normal_mask]
            
            # Skip GAN training if too few normal samples (need at least 2 for stable training)
            if len(normal_sequences) >= 2:
                # Extract features from normal samples
                with torch.no_grad():
                    normal_features = self.transformer.extract_features(normal_sequences)
                
                # Train GAN (only on normal samples)
                noise = torch.randn(len(normal_sequences), 64, device=self.device)
                
                # Train discriminator
                d_loss = self.gan_trainer.train_discriminator(
                    normal_sequences, noise, normal_features, self.optimizer_discriminator
                )
                total_gan_d_loss += d_loss
                
                # Train generator (every 2 steps)
                if batch_idx % 2 == 0:
                    g_loss = self.gan_trainer.train_generator(
                        noise, normal_features, self.optimizer_generator
                    )
                    total_gan_g_loss += g_loss
            
            # Train transformer with combined loss
            self.optimizer_transformer.zero_grad()
            
            # Forward pass
            reconstructed, features = self.transformer(sequences)
            
            # Combined loss
            loss, recon_loss, cont_loss = self.combined_loss(
                reconstructed, sequences, features, labels
            )
            
            # Backward pass
            loss.backward()
            torch.nn.utils.clip_grad_norm_(self.transformer.parameters(), max_norm=1.0)
            self.optimizer_transformer.step()
            
            # Accumulate losses
            total_loss += loss.item()
            total_recon_loss += recon_loss.item()
            total_cont_loss += cont_loss.item()
            
            # Track class distribution
            total_normal += (labels == 0).sum().item()
            total_anomaly += (labels == 1).sum().item()
            
            # Update progress bar
            pbar.set_postfix({
                'loss': loss.item(),
                'recon': recon_loss.item(),
                'cont': cont_loss.item()
            })
        
        n_batches = len(train_loader)
        
        # Log class distribution
        if epoch == 1 or epoch % 5 == 0:
            print(f"\nTrain Class Distribution - Normal: {total_normal}, Anomaly: {total_anomaly} "
                  f"(Ratio: {total_normal/max(total_anomaly, 1):.2f}:1)")
        
        return {
            'loss': total_loss / n_batches,
            'recon_loss': total_recon_loss / n_batches,
            'cont_loss': total_cont_loss / n_batches,
            'gan_g_loss': total_gan_g_loss / max(1, n_batches // 2),
            'gan_d_loss': total_gan_d_loss / n_batches
        }
    
    def validate(self, val_loader: DataLoader) -> dict:
        """Validate the model"""
        self.transformer.eval()
        
        total_loss = 0
        all_reconstruction_errors = []
        all_labels = []
        
        with torch.no_grad():
            for sequences, labels in val_loader:
                sequences = sequences.to(self.device)
                labels = labels.to(self.device)
                
                # Forward pass
                reconstructed, features = self.transformer(sequences)
                
                # Combined loss
                loss, recon_loss, cont_loss = self.combined_loss(
                    reconstructed, sequences, features, labels
                )
                
                total_loss += loss.item()
                
                # Compute reconstruction errors for anomaly detection
                errors = self.transformer.get_reconstruction_error(sequences)
                all_reconstruction_errors.append(errors.cpu().numpy())
                all_labels.append(labels.cpu().numpy())
        
        # Concatenate all results
        all_reconstruction_errors = np.concatenate(all_reconstruction_errors)
        all_labels = np.concatenate(all_labels)
        
        # Compute metrics
        try:
            auc_score = roc_auc_score(all_labels, all_reconstruction_errors)
        except:
            auc_score = 0.0
        
        precision, recall, thresholds = precision_recall_curve(all_labels, all_reconstruction_errors)
        pr_auc = auc(recall, precision)
        
        # Find optimal threshold using F1 score
        f1_scores = 2 * (precision * recall) / (precision + recall + 1e-8)
        optimal_idx = np.argmax(f1_scores)
        optimal_threshold = thresholds[optimal_idx] if optimal_idx < len(thresholds) else np.percentile(all_reconstruction_errors, 95)
        optimal_f1 = f1_scores[optimal_idx]
        
        # Compute predictions with optimal threshold
        optimal_predictions = (all_reconstruction_errors >= optimal_threshold).astype(int)
        
        return {
            'loss': total_loss / len(val_loader),
            'auc': auc_score,
            'pr_auc': pr_auc,
            'optimal_threshold': optimal_threshold,
            'optimal_f1': optimal_f1,
            'reconstruction_errors': all_reconstruction_errors,
            'labels': all_labels
        }
    
    def train(self,
              train_loader: DataLoader,
              val_loader: DataLoader,
              n_epochs: int = 50,
              save_dir: str = './checkpoints'):
        """Main training loop"""
        os.makedirs(save_dir, exist_ok=True)
        
        best_val_loss = float('inf')
        
        for epoch in range(1, n_epochs + 1):
            # Train
            train_metrics = self.train_epoch(train_loader, epoch)
            
            # Validate
            val_metrics = self.validate(val_loader)
            
            # Update learning rate
            self.scheduler_transformer.step(val_metrics['loss'])
            
            # Save history
            self.history['train_loss'].append(train_metrics['loss'])
            self.history['val_loss'].append(val_metrics['loss'])
            self.history['recon_loss'].append(train_metrics['recon_loss'])
            self.history['cont_loss'].append(train_metrics['cont_loss'])
            self.history['gan_g_loss'].append(train_metrics['gan_g_loss'])
            self.history['gan_d_loss'].append(train_metrics['gan_d_loss'])
            
            # Print metrics
            print(f"\nEpoch {epoch}/{n_epochs}")
            print(f"Train Loss: {train_metrics['loss']:.4f} "
                  f"(Recon: {train_metrics['recon_loss']:.4f}, "
                  f"Cont: {train_metrics['cont_loss']:.4f})")
            print(f"Val Loss: {val_metrics['loss']:.4f}, "
                  f"AUC: {val_metrics['auc']:.4f}, "
                  f"PR-AUC: {val_metrics['pr_auc']:.4f}, "
                  f"F1: {val_metrics['optimal_f1']:.4f}")
            print(f"Optimal Threshold: {val_metrics['optimal_threshold']:.4f}")
            print(f"GAN - G: {train_metrics['gan_g_loss']:.4f}, "
                  f"D: {train_metrics['gan_d_loss']:.4f}")
            
            # Log class distribution in validation set
            val_labels = val_metrics['labels']
            normal_count = np.sum(val_labels == 0)
            anomaly_count = np.sum(val_labels == 1)
            print(f"Val Class Distribution - Normal: {normal_count}, Anomaly: {anomaly_count} "
                  f"(Ratio: {normal_count/max(anomaly_count, 1):.2f}:1)")
            
            # Save best model
            if val_metrics['loss'] < best_val_loss:
                best_val_loss = val_metrics['loss']
                self.save_checkpoint(save_dir, epoch, val_metrics)
        
        # Plot training history
        self.plot_history(save_dir)
    
    def save_checkpoint(self, save_dir: str, epoch: int, metrics: dict):
        """Save model checkpoint"""
        checkpoint = {
            'epoch': epoch,
            'transformer_state_dict': self.transformer.state_dict(),
            'generator_state_dict': self.generator.state_dict(),
            'discriminator_state_dict': self.discriminator.state_dict(),
            'optimizer_transformer_state_dict': self.optimizer_transformer.state_dict(),
            'optimizer_generator_state_dict': self.optimizer_generator.state_dict(),
            'optimizer_discriminator_state_dict': self.optimizer_discriminator.state_dict(),
            'metrics': metrics,
            'history': self.history
        }
        
        torch.save(checkpoint, os.path.join(save_dir, 'best_model.pt'))
        print(f"Saved checkpoint at epoch {epoch}")
    
    def load_checkpoint(self, checkpoint_path: str):
        """Load model checkpoint"""
        checkpoint = torch.load(checkpoint_path, map_location=self.device)
        self.transformer.load_state_dict(checkpoint['transformer_state_dict'])
        self.generator.load_state_dict(checkpoint['generator_state_dict'])
        self.discriminator.load_state_dict(checkpoint['discriminator_state_dict'])
        self.optimizer_transformer.load_state_dict(checkpoint['optimizer_transformer_state_dict'])
        self.optimizer_generator.load_state_dict(checkpoint['optimizer_generator_state_dict'])
        self.optimizer_discriminator.load_state_dict(checkpoint['optimizer_discriminator_state_dict'])
        self.history = checkpoint.get('history', self.history)
        print(f"Loaded checkpoint from epoch {checkpoint['epoch']}")
    
    def plot_history(self, save_dir: str):
        """Plot training history"""
        fig, axes = plt.subplots(2, 2, figsize=(15, 10))
        
        # Loss curves
        axes[0, 0].plot(self.history['train_loss'], label='Train Loss')
        axes[0, 0].plot(self.history['val_loss'], label='Val Loss')
        axes[0, 0].set_xlabel('Epoch')
        axes[0, 0].set_ylabel('Loss')
        axes[0, 0].set_title('Training and Validation Loss')
        axes[0, 0].legend()
        axes[0, 0].grid(True)
        
        # Component losses
        axes[0, 1].plot(self.history['recon_loss'], label='Reconstruction Loss')
        axes[0, 1].plot(self.history['cont_loss'], label='Contrastive Loss')
        axes[0, 1].set_xlabel('Epoch')
        axes[0, 1].set_ylabel('Loss')
        axes[0, 1].set_title('Component Losses')
        axes[0, 1].legend()
        axes[0, 1].grid(True)
        
        # GAN losses
        axes[1, 0].plot(self.history['gan_g_loss'], label='Generator Loss')
        axes[1, 0].plot(self.history['gan_d_loss'], label='Discriminator Loss')
        axes[1, 0].set_xlabel('Epoch')
        axes[1, 0].set_ylabel('Loss')
        axes[1, 0].set_title('GAN Losses')
        axes[1, 0].legend()
        axes[1, 0].grid(True)
        
        # Combined view
        axes[1, 1].plot(self.history['train_loss'], label='Train Loss', alpha=0.7)
        axes[1, 1].plot(self.history['recon_loss'], label='Recon Loss', alpha=0.7)
        axes[1, 1].plot(self.history['cont_loss'], label='Contrastive Loss', alpha=0.7)
        axes[1, 1].set_xlabel('Epoch')
        axes[1, 1].set_ylabel('Loss')
        axes[1, 1].set_title('All Losses')
        axes[1, 1].legend()
        axes[1, 1].grid(True)
        
        plt.tight_layout()
        plt.savefig(os.path.join(save_dir, 'training_history.png'))
        plt.close()
        print(f"Saved training history plot to {save_dir}/training_history.png")


def main():
    """Main training function"""
    # Set random seeds for reproducibility
    torch.manual_seed(42)
    np.random.seed(42)
    
    # Initialize data preprocessor
    preprocessor = DataPreprocessor(
        sequence_length=100,
        stride=10,
        test_size=0.2,
        val_size=0.1,
        normalize=True
    )
    
    # Load and preprocess data
    print("Preprocessing data...")
    train_loader, val_loader, test_loader = preprocessor.preprocess(
        'CC_LCL-FullData.csv',
        apply_augmentation=True
    )
    
    # Initialize framework
    print("Initializing framework...")
    framework = AnomalyDetectionFramework(
        d_model=32,
        nhead=8,
        num_encoder_layers=1,
        num_decoder_layers=1,
        dim_feedforward=32,
        dropout=0.1
    )
    
    # Train
    print("Starting training...")
    framework.train(
        train_loader,
        val_loader,
        n_epochs=2,
        save_dir='./checkpoints'
    )
    
    print("Training completed!")


if __name__ == '__main__':
    main()

