# Time Series Anomaly Detection Framework

A comprehensive framework for anomaly detection in multivariate time series data, combining geometric masking, Transformer architecture, contrastive learning, and GAN components to enhance generalization and performance.

## Overview

This framework addresses the challenge of anomaly detection in contaminated training data by integrating multiple advanced techniques:

- **Geometric Masking**: Data augmentation techniques to expand effective training data and improve robustness
- **Transformer Architecture**: Feature extraction and sequence reconstruction from multivariate time series
- **Contrastive Loss**: Enforces distinction between normal and anomalous patterns in learned representations
- **GAN Components**: Learn realistic normal patterns and handle contamination in training data

Together, these techniques reduce overfitting and improve generalization through regularization and representation learning.

## Dataset

**London Electricity Consumption Dataset (CC_LCL-FullData.csv)**

The dataset contains electricity consumption data from London households with the following features:
- `LCLid`: Household identifier
- `stdorToU`: Standard or time-of-use tariff
- `DateTime`: Timestamp (half-hourly intervals)
- `KWH/hh (per half hour)`: Electricity consumption in kilowatt-hours

The dataset is preprocessed to create multivariate time series sequences with:
- Consumption values
- Temporal features (hour, day of week, month)

## Project Structure

```
.
├── preprocessing.py      # Data loading, preprocessing, and geometric masking
├── model.py             # Transformer encoder-decoder architecture
├── losses.py            # Contrastive loss and reconstruction loss
├── gan.py               # GAN generator and discriminator
├── train.py             # Main training script
├── evaluate.py          # Evaluation and visualization
├── requirements.txt     # Python dependencies
├── README.md           # This file
└── CC_LCL-FullData.csv # Dataset file
```

## Installation

1. Clone or download this repository

2. Install required dependencies:
```bash
pip install -r requirements.txt
```

3. Ensure you have the dataset file `CC_LCL-FullData.csv` in the project directory

## Preprocessing Steps

The preprocessing pipeline includes:

1. **Data Loading**: Reads the CSV file in chunks to handle large datasets
2. **Data Cleaning**: Removes missing values and zero consumption records
3. **Feature Engineering**: 
   - Extracts temporal features (hour, day of week, month)
   - Creates multivariate sequences with consumption and temporal features
4. **Sequence Creation**: Uses sliding window approach to create fixed-length sequences
5. **Normalization**: StandardScaler normalization for numerical stability
6. **Geometric Masking Augmentation**:
   - **Time Masking**: Masks consecutive time steps
   - **Feature Masking**: Masks random features at each time step
   - **Random Masking**: Masks random elements across the sequence
7. **Data Splitting**: Train/validation/test split (70%/10%/20%)

## Model Architecture

### Transformer Autoencoder

The core model consists of:

1. **Encoder** (`TransformerEncoder`):
   - Input projection layer (4 features → d_model)
   - Positional encoding
   - Multi-head self-attention layers
   - Feedforward networks with residual connections

2. **Decoder** (`TransformerDecoder`):
   - Positional encoding
   - Multi-head cross-attention layers
   - Output projection (d_model → 4 features)

3. **Feature Extractor**:
   - Mean pooling over time dimension
   - MLP for feature extraction (for contrastive learning)

**Architecture Parameters:**
- `d_model`: 128 (model dimension)
- `nhead`: 8 (number of attention heads)
- `num_encoder_layers`: 4
- `num_decoder_layers`: 4
- `dim_feedforward`: 512
- `dropout`: 0.1

### GAN Components

1. **Generator**:
   - Takes noise vector (64-dim) and encoded features (128-dim) as input
   - Generates synthetic time series sequences
   - Learns to produce realistic normal patterns

2. **Discriminator**:
   - 1D convolutional layers for sequence processing
   - Distinguishes between real and generated sequences
   - Helps identify anomalous patterns

### Loss Functions

1. **Reconstruction Loss**: Mean Squared Error between original and reconstructed sequences

2. **Contrastive Loss**: InfoNCE (NT-Xent) loss that:
   - Maximizes similarity between same-class samples (normal-normal, anomaly-anomaly)
   - Minimizes similarity between different-class samples (normal-anomaly)

3. **GAN Loss**: Least Squares GAN (LSGAN) loss for stable training

4. **Combined Loss**: Weighted combination of reconstruction and contrastive losses

## Training Procedure

### Training Process

1. **Data Preparation**: Load and preprocess data with geometric masking augmentation

2. **Model Initialization**: Initialize Transformer, Generator, and Discriminator

3. **Training Loop** (for each epoch):
   - **Transformer Training**:
     - Forward pass through encoder-decoder
     - Compute reconstruction loss
     - Extract features for contrastive learning
     - Compute contrastive loss
     - Backpropagate combined loss
   
   - **GAN Training** (on normal samples only):
     - Train discriminator to distinguish real vs generated sequences
     - Train generator to fool discriminator
     - Helps model learn realistic normal patterns

4. **Validation**: Evaluate on validation set and compute metrics

5. **Checkpointing**: Save best model based on validation loss

### Training Configuration

- **Batch Size**: 32
- **Learning Rate**: 1e-4 (with ReduceLROnPlateau scheduler)
- **Weight Decay**: 1e-5
- **Gradient Clipping**: Max norm = 1.0
- **Epochs**: 50 (configurable)

### Running Training

```bash
python train.py
```

The training script will:
- Preprocess the data
- Train the complete framework
- Save checkpoints to `./checkpoints/`
- Generate training history plots

## Evaluation Metrics

The framework evaluates anomaly detection performance using:

1. **ROC-AUC**: Area under the Receiver Operating Characteristic curve
2. **PR-AUC**: Area under the Precision-Recall curve
3. **F1 Score**: Harmonic mean of precision and recall
4. **Precision**: Proportion of true anomalies among predicted anomalies
5. **Recall**: Proportion of anomalies correctly identified
6. **Confusion Matrix**: Detailed classification breakdown

### Anomaly Detection

Anomalies are detected using a combined scoring approach:

1. **Reconstruction Error**: Higher error indicates potential anomaly
2. **Discriminator Score**: Lower score indicates potential anomaly
3. **Combined Score**: Weighted combination (70% reconstruction, 30% discriminator)
4. **Threshold**: 95th percentile of scores (configurable)

### Running Evaluation

```bash
python evaluate.py
```

This will:
- Load the trained model
- Evaluate on test set
- Compute all metrics
- Generate visualizations in `./results/`

## Results

The evaluation generates several visualizations:

1. **ROC Curve**: Shows true positive rate vs false positive rate
2. **Precision-Recall Curve**: Shows precision vs recall trade-off
3. **Score Distribution**: Distribution of anomaly scores for normal vs anomalous samples
4. **Confusion Matrix**: Classification results
5. **Example Sequences**: Visual examples of detected anomalies and normal patterns
6. **Reconstruction Error Analysis**: Relationship between reconstruction error and anomaly scores

## Key Features

### Geometric Masking

Three masking strategies are implemented:
- **Time Masking**: Masks consecutive time steps (simulates missing data)
- **Feature Masking**: Masks random features at each time step
- **Random Masking**: Masks random elements across the sequence

This augmentation:
- Expands effective training data
- Improves model robustness
- Helps handle missing data scenarios

### Contrastive Learning

The contrastive loss enforces:
- **Positive pairs**: Same-class samples should have similar representations
- **Negative pairs**: Different-class samples should have dissimilar representations

This helps the model learn discriminative features for anomaly detection.

### GAN Integration

The GAN components:
- Learn realistic normal patterns from training data
- Help handle contamination in training data
- Provide additional signal for anomaly detection via discriminator scores

## Implementation Details

### Code Structure

- **Modular Design**: Each component is in a separate module for clarity
- **Object-Oriented**: Classes for easy extension and modification
- **Reproducibility**: Random seeds set for consistent results
- **Error Handling**: Graceful handling of edge cases

### Performance Considerations

- **Chunked Data Loading**: Handles large datasets efficiently
- **GPU Support**: Automatic CUDA detection and usage
- **Memory Efficiency**: Batch processing to manage memory
- **Early Stopping**: Learning rate scheduling prevents overfitting

## Reproducibility

To ensure reproducibility:

1. Set random seeds (included in code)
2. Use fixed train/val/test splits
3. Save model checkpoints
4. Document hyperparameters

## Dependencies

- Python 3.8+
- PyTorch 2.0+
- NumPy, Pandas for data processing
- Scikit-learn for metrics and preprocessing
- Matplotlib, Seaborn for visualization
- tqdm for progress bars

## Usage Example

```python
from preprocessing import DataPreprocessor
from train import AnomalyDetectionFramework

# Preprocess data
preprocessor = DataPreprocessor(sequence_length=100, stride=10)
train_loader, val_loader, test_loader = preprocessor.preprocess('CC_LCL-FullData.csv')

# Initialize framework
framework = AnomalyDetectionFramework(d_model=128, nhead=8)

# Train
framework.train(train_loader, val_loader, n_epochs=50)

# Evaluate
from evaluate import AnomalyDetector
detector = AnomalyDetector(framework)
results = detector.detect_anomalies(test_loader)
detector.print_metrics(results)
```

## Correctness and Functionality

The implementation includes:

✅ **Geometric Masking**: Three masking strategies implemented and applied during training  
✅ **Transformer Architecture**: Complete encoder-decoder with positional encoding and attention  
✅ **Contrastive Loss**: InfoNCE loss for representation learning  
✅ **GAN Components**: Generator and discriminator with LSGAN loss  
✅ **Integration**: All components work together in unified training loop  
✅ **Evaluation**: Comprehensive metrics and visualizations  
✅ **Error Handling**: Robust to edge cases and missing data  

## Effectiveness

The framework is designed to:

- **Reduce Overfitting**: Through regularization (dropout, weight decay) and data augmentation
- **Improve Generalization**: Via contrastive learning and GAN training
- **Handle Contamination**: GAN learns clean normal patterns even with contaminated data
- **Robust Feature Learning**: Transformer captures temporal dependencies effectively

## Future Improvements

Potential enhancements:

1. **Hyperparameter Tuning**: Automated hyperparameter search
2. **Additional Datasets**: Support for more time series datasets
3. **Online Learning**: Incremental learning capabilities
4. **Interpretability**: Attention visualization and feature importance
5. **Ensemble Methods**: Combine multiple models for better performance

## License

This project is for educational purposes as part of a Data Mining course assignment.

## Contact

For questions or issues, please refer to the course instructor or create an issue in the repository.

---

**Note**: This implementation demonstrates the integration of multiple advanced techniques for time series anomaly detection. The framework is designed to be modular, extensible, and well-documented for educational and research purposes.

