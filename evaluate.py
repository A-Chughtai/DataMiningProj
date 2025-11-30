"""
Evaluation and Anomaly Detection Script
Computes metrics and visualizes results
"""

import torch
import numpy as np
import matplotlib.pyplot as plt
from sklearn.metrics import (
    roc_auc_score, 
    precision_recall_curve, 
    auc,
    confusion_matrix,
    classification_report,
    roc_curve
)
import seaborn as sns
from torch.utils.data import DataLoader
from typing import Optional

from preprocessing import DataPreprocessor
from model import TransformerAutoencoder
from gan import Generator, Discriminator
from train import AnomalyDetectionFramework


class AnomalyDetector:
    """Anomaly detection using the trained framework"""
    
    def __init__(self, framework: AnomalyDetectionFramework):
        self.framework = framework
        self.device = framework.device
    
    def detect_anomalies(self, 
                        test_loader: DataLoader,
                        threshold: Optional[float] = None,
                        threshold_percentile: Optional[float] = None,
                        optimize_f1: bool = True) -> dict:
        """
        Detect anomalies in test data
        
        Args:
            test_loader: Test data loader
            threshold: Fixed threshold value (if provided, overrides other methods)
            threshold_percentile: Percentile to use as anomaly threshold (if threshold not provided)
            optimize_f1: If True, optimize threshold for F1 score (overrides percentile)
        
        Returns:
            Dictionary with predictions, scores, and metrics
        """
        self.framework.transformer.eval()
        self.framework.generator.eval()
        self.framework.discriminator.eval()
        
        all_reconstruction_errors = []
        all_discriminator_scores = []
        all_labels = []
        all_sequences = []
        
        with torch.no_grad():
            for sequences, labels in test_loader:
                sequences = sequences.to(self.device)
                labels = labels.to(self.device)
                
                # Reconstruction error
                recon_errors = self.framework.transformer.get_reconstruction_error(sequences)
                all_reconstruction_errors.append(recon_errors.cpu().numpy())
                
                # Discriminator score (lower score = more anomalous)
                disc_scores = self.framework.discriminator(sequences)
                all_discriminator_scores.append(disc_scores.cpu().numpy().flatten())
                
                all_labels.append(labels.cpu().numpy())
                all_sequences.append(sequences.cpu().numpy())
        
        # Concatenate all results
        all_reconstruction_errors = np.concatenate(all_reconstruction_errors)
        all_discriminator_scores = np.concatenate(all_discriminator_scores)
        all_labels = np.concatenate(all_labels)
        all_sequences = np.concatenate(all_sequences)
        
        # Combine scores (weighted combination)
        # Normalize both scores to [0, 1]
        recon_normalized = (all_reconstruction_errors - all_reconstruction_errors.min()) / \
                          (all_reconstruction_errors.max() - all_reconstruction_errors.min() + 1e-8)
        disc_normalized = 1 - all_discriminator_scores  # Invert (low discriminator score = anomaly)
        disc_normalized = (disc_normalized - disc_normalized.min()) / \
                        (disc_normalized.max() - disc_normalized.min() + 1e-8)
        
        # Combined anomaly score
        combined_scores = 0.7 * recon_normalized + 0.3 * disc_normalized
        
        # Determine threshold
        if threshold is not None:
            # Use provided threshold
            optimal_threshold = threshold
        elif optimize_f1:
            # Optimize threshold for F1 score
            precision, recall, thresholds = precision_recall_curve(all_labels, combined_scores)
            f1_scores = 2 * (precision * recall) / (precision + recall + 1e-8)
            optimal_idx = np.argmax(f1_scores)
            if optimal_idx < len(thresholds):
                optimal_threshold = thresholds[optimal_idx]
            else:
                optimal_threshold = np.percentile(combined_scores, 95.0)
            print(f"Optimized threshold for F1: {optimal_threshold:.4f} (F1={f1_scores[optimal_idx]:.4f})")
        elif threshold_percentile is not None:
            # Use percentile-based threshold
            optimal_threshold = np.percentile(combined_scores, threshold_percentile)
        else:
            # Default: optimize for F1
            precision, recall, thresholds = precision_recall_curve(all_labels, combined_scores)
            f1_scores = 2 * (precision * recall) / (precision + recall + 1e-8)
            optimal_idx = np.argmax(f1_scores)
            if optimal_idx < len(thresholds):
                optimal_threshold = thresholds[optimal_idx]
            else:
                optimal_threshold = np.percentile(combined_scores, 95.0)
        
        predictions = (combined_scores >= optimal_threshold).astype(int)
        
        # Compute metrics
        metrics = self.compute_metrics(all_labels, predictions, combined_scores)
        
        return {
            'predictions': predictions,
            'scores': combined_scores,
            'reconstruction_errors': all_reconstruction_errors,
            'discriminator_scores': all_discriminator_scores,
            'labels': all_labels,
            'sequences': all_sequences,
            'threshold': optimal_threshold,
            'metrics': metrics
        }
    
    def compute_metrics(self, 
                       true_labels: np.ndarray,
                       predictions: np.ndarray,
                       scores: np.ndarray) -> dict:
        """Compute evaluation metrics"""
        # Classification metrics
        cm = confusion_matrix(true_labels, predictions)
        report = classification_report(true_labels, predictions, output_dict=True)
        
        # ROC AUC
        try:
            roc_auc = roc_auc_score(true_labels, scores)
        except:
            roc_auc = 0.0
        
        # PR AUC
        precision, recall, _ = precision_recall_curve(true_labels, scores)
        pr_auc = auc(recall, precision)
        
        # F1 score
        f1 = report['1']['f1-score'] if '1' in report else 0.0
        
        return {
            'confusion_matrix': cm,
            'classification_report': report,
            'roc_auc': roc_auc,
            'pr_auc': pr_auc,
            'f1_score': f1,
            'precision': report['1']['precision'] if '1' in report else 0.0,
            'recall': report['1']['recall'] if '1' in report else 0.0
        }
    
    def visualize_results(self, 
                         results: dict,
                         save_dir: str = './results',
                         n_examples: int = 5):
        """Visualize anomaly detection results"""
        import os
        os.makedirs(save_dir, exist_ok=True)
        
        predictions = results['predictions']
        scores = results['scores']
        labels = results['labels']
        sequences = results['sequences']
        reconstruction_errors = results['reconstruction_errors']
        threshold = results['threshold']
        
        # Print class distribution
        normal_count = np.sum(labels == 0)
        anomaly_count = np.sum(labels == 1)
        print(f"\nTest Class Distribution - Normal: {normal_count}, Anomaly: {anomaly_count} "
              f"(Ratio: {normal_count/max(anomaly_count, 1):.2f}:1)")
        
        # 1. ROC Curve
        fpr, tpr, _ = roc_curve(labels, scores)
        plt.figure(figsize=(10, 8))
        plt.plot(fpr, tpr, label=f'ROC Curve (AUC = {results["metrics"]["roc_auc"]:.3f})')
        plt.plot([0, 1], [0, 1], 'k--', label='Random')
        plt.xlabel('False Positive Rate')
        plt.ylabel('True Positive Rate')
        plt.title('ROC Curve')
        plt.legend()
        plt.grid(True)
        plt.savefig(os.path.join(save_dir, 'roc_curve.png'))
        plt.close()
        
        # 2. Precision-Recall Curve
        precision, recall, _ = precision_recall_curve(labels, scores)
        plt.figure(figsize=(10, 8))
        plt.plot(recall, precision, label=f'PR Curve (AUC = {results["metrics"]["pr_auc"]:.3f})')
        plt.xlabel('Recall')
        plt.ylabel('Precision')
        plt.title('Precision-Recall Curve')
        plt.legend()
        plt.grid(True)
        plt.savefig(os.path.join(save_dir, 'pr_curve.png'))
        plt.close()
        
        # 3. Score Distribution
        plt.figure(figsize=(12, 6))
        plt.hist(scores[labels == 0], bins=50, alpha=0.7, label='Normal', density=True)
        plt.hist(scores[labels == 1], bins=50, alpha=0.7, label='Anomaly', density=True)
        plt.axvline(threshold, color='r', linestyle='--', label=f'Threshold ({threshold:.3f})')
        plt.xlabel('Anomaly Score')
        plt.ylabel('Density')
        plt.title('Anomaly Score Distribution')
        plt.legend()
        plt.grid(True)
        plt.savefig(os.path.join(save_dir, 'score_distribution.png'))
        plt.close()
        
        # 4. Confusion Matrix
        cm = results['metrics']['confusion_matrix']
        plt.figure(figsize=(8, 6))
        sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', 
                   xticklabels=['Normal', 'Anomaly'],
                   yticklabels=['Normal', 'Anomaly'])
        plt.xlabel('Predicted')
        plt.ylabel('Actual')
        plt.title('Confusion Matrix')
        plt.savefig(os.path.join(save_dir, 'confusion_matrix.png'))
        plt.close()
        
        # 5. Example sequences
        # Find some anomaly examples
        anomaly_indices = np.where((labels == 1) & (predictions == 1))[0][:n_examples]
        normal_indices = np.where((labels == 0) & (predictions == 0))[0][:n_examples]
        
        fig, axes = plt.subplots(2, n_examples, figsize=(20, 8))
        if n_examples == 1:
            axes = axes.reshape(2, 1)
        
        for i, idx in enumerate(anomaly_indices[:n_examples]):
            seq = sequences[idx]
            axes[0, i].plot(seq[:, 0], label='Consumption')
            axes[0, i].set_title(f'Anomaly (Score: {scores[idx]:.3f})')
            axes[0, i].set_xlabel('Time Step')
            axes[0, i].set_ylabel('Value')
            axes[0, i].grid(True)
            axes[0, i].legend()
        
        for i, idx in enumerate(normal_indices[:n_examples]):
            seq = sequences[idx]
            axes[1, i].plot(seq[:, 0], label='Consumption')
            axes[1, i].set_title(f'Normal (Score: {scores[idx]:.3f})')
            axes[1, i].set_xlabel('Time Step')
            axes[1, i].set_ylabel('Value')
            axes[1, i].grid(True)
            axes[1, i].legend()
        
        plt.tight_layout()
        plt.savefig(os.path.join(save_dir, 'example_sequences.png'))
        plt.close()
        
        # 6. Reconstruction Error vs Label
        plt.figure(figsize=(10, 6))
        plt.scatter(reconstruction_errors[labels == 0], scores[labels == 0], 
                   alpha=0.5, label='Normal', s=10)
        plt.scatter(reconstruction_errors[labels == 1], scores[labels == 1], 
                   alpha=0.5, label='Anomaly', s=10)
        plt.xlabel('Reconstruction Error')
        plt.ylabel('Anomaly Score')
        plt.title('Reconstruction Error vs Anomaly Score')
        plt.legend()
        plt.grid(True)
        plt.savefig(os.path.join(save_dir, 'reconstruction_vs_score.png'))
        plt.close()
        
        print(f"Visualizations saved to {save_dir}/")
    
    def print_metrics(self, results: dict):
        """Print evaluation metrics"""
        metrics = results['metrics']
        
        print("\n" + "="*50)
        print("ANOMALY DETECTION EVALUATION METRICS")
        print("="*50)
        print(f"\nROC-AUC Score: {metrics['roc_auc']:.4f}")
        print(f"PR-AUC Score: {metrics['pr_auc']:.4f}")
        print(f"F1 Score: {metrics['f1_score']:.4f}")
        print(f"Precision: {metrics['precision']:.4f}")
        print(f"Recall: {metrics['recall']:.4f}")
        
        print("\nConfusion Matrix:")
        print(metrics['confusion_matrix'])
        
        print("\nClassification Report:")
        print(classification_report(results['labels'], results['predictions']))
        print("="*50 + "\n")


def main():
    """Main evaluation function"""
    import os
    
    # Set random seeds
    torch.manual_seed(42)
    np.random.seed(42)
    
    # Load data
    print("Loading test data...")
    preprocessor = DataPreprocessor(
        sequence_length=100,
        stride=10,
        test_size=0.2,
        val_size=0.1,
        normalize=True
    )
    
    _, _, test_loader = preprocessor.preprocess(
        'CC_LCL-FullData.csv',
        apply_augmentation=False  # No augmentation for testing
    )
    
    # Initialize framework
    print("Loading trained model...")
    framework = AnomalyDetectionFramework()
    
    # Load checkpoint
    checkpoint_path = './checkpoints/best_model.pt'
    if os.path.exists(checkpoint_path):
        framework.load_checkpoint(checkpoint_path)
    else:
        print(f"Warning: Checkpoint not found at {checkpoint_path}")
        print("Please train the model first using train.py")
        return
    
    # Create detector
    detector = AnomalyDetector(framework)
    
    # Detect anomalies (optimize threshold for F1 score to handle class imbalance)
    print("Detecting anomalies...")
    results = detector.detect_anomalies(test_loader, optimize_f1=True)
    
    # Print metrics
    detector.print_metrics(results)
    
    # Visualize results
    print("Generating visualizations...")
    detector.visualize_results(results, save_dir='./results')
    
    print("Evaluation completed!")


if __name__ == '__main__':
    main()

