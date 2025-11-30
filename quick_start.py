"""
Quick Start Script
Demonstrates how to use the framework for training and evaluation
"""

import torch
import numpy as np
from preprocessing import DataPreprocessor
from train import AnomalyDetectionFramework
from evaluate import AnomalyDetector

def main():
    """Quick start example"""
    print("="*60)
    print("Time Series Anomaly Detection Framework - Quick Start")
    print("="*60)
    
    # Set random seeds for reproducibility
    torch.manual_seed(42)
    np.random.seed(42)
    
    # Step 1: Preprocess data
    print("\n[Step 1] Preprocessing data...")
    preprocessor = DataPreprocessor(
        sequence_length=100,
        stride=10,
        test_size=0.2,
        val_size=0.1,
        normalize=True
    )
    
    train_loader, val_loader, test_loader = preprocessor.preprocess(
        'mydata.csv',
        apply_augmentation=True
    )
    print("✓ Data preprocessing completed")
    
    # Step 2: Initialize framework
    print("\n[Step 2] Initializing framework...")
    framework = AnomalyDetectionFramework(
        d_model=32,
        nhead=8,
        num_encoder_layers=1,
        num_decoder_layers=1,
        dim_feedforward=32,
        dropout=0.1
    )
    print("✓ Framework initialized")
    
    # Step 3: Train (use fewer epochs for quick start)
    print("\n[Step 3] Training model...")
    print("Note: This may take a while. For quick testing, reduce n_epochs in train.py")
    framework.train(
        train_loader,
        val_loader,
        n_epochs=2,  # Reduced for quick start
        save_dir='./checkpoints'
    )
    print("✓ Training completed")
    
    # Step 4: Evaluate
    print("\n[Step 4] Evaluating model...")
    detector = AnomalyDetector(framework)
    results = detector.detect_anomalies(test_loader, threshold_percentile=95.0)
    
    # Print metrics
    detector.print_metrics(results)
    
    # Generate visualizations
    print("\n[Step 5] Generating visualizations...")
    detector.visualize_results(results, save_dir='./results')
    print("✓ Evaluation completed")
    
    print("\n" + "="*60)
    print("Quick start completed successfully!")
    print("="*60)
    print("\nCheck the following directories for outputs:")
    print("  - ./checkpoints/ : Model checkpoints")
    print("  - ./results/     : Evaluation visualizations")

if __name__ == '__main__':
    main()

