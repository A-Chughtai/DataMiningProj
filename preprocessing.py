"""
Data Preprocessing Module
Handles data loading, preprocessing, and geometric masking for data augmentation
"""

import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler, MinMaxScaler
from sklearn.model_selection import train_test_split
import torch
from torch.utils.data import Dataset, DataLoader
from typing import Tuple, Optional


class TimeSeriesDataset(Dataset):
    """Dataset class for multivariate time series"""
    
    def __init__(self, sequences: np.ndarray, labels: Optional[np.ndarray] = None):
        self.sequences = torch.FloatTensor(sequences)
        self.labels = torch.FloatTensor(labels) if labels is not None else None
    
    def __len__(self):
        return len(self.sequences)
    
    def __getitem__(self, idx):
        if self.labels is not None:
            return self.sequences[idx], self.labels[idx]
        return self.sequences[idx]


class GeometricMasking:
    """
    Geometric masking techniques for data augmentation
    Includes time masking, feature masking, and random masking
    """
    
    def __init__(self, mask_ratio: float = 0.15, num_masks: int = 1):
        """
        Args:
            mask_ratio: Ratio of sequence length to mask
            num_masks: Number of masks to apply
        """
        self.mask_ratio = mask_ratio
        self.num_masks = num_masks
    
    def time_mask(self, sequence: np.ndarray) -> np.ndarray:
        """Apply time-based masking (mask consecutive time steps)"""
        masked = sequence.copy()
        seq_len = len(sequence)
        mask_len = int(seq_len * self.mask_ratio)
        
        for _ in range(self.num_masks):
            start_idx = np.random.randint(0, max(1, seq_len - mask_len))
            end_idx = min(start_idx + mask_len, seq_len)
            masked[start_idx:end_idx] = 0
        
        return masked
    
    def feature_mask(self, sequence: np.ndarray) -> np.ndarray:
        """Apply feature-based masking (mask random features at each time step)"""
        masked = sequence.copy()
        if len(sequence.shape) == 1:
            # Univariate case
            mask_indices = np.random.choice(
                len(sequence), 
                size=int(len(sequence) * self.mask_ratio), 
                replace=False
            )
            masked[mask_indices] = 0
        else:
            # Multivariate case
            num_features = sequence.shape[1]
            for t in range(len(sequence)):
                num_masked_features = max(1, int(num_features * self.mask_ratio))
                feature_indices = np.random.choice(
                    num_features, 
                    size=num_masked_features, 
                    replace=False
                )
                masked[t, feature_indices] = 0
        
        return masked
    
    def random_mask(self, sequence: np.ndarray) -> np.ndarray:
        """Apply random masking (mask random elements)"""
        masked = sequence.copy()
        mask_indices = np.random.choice(
            sequence.size,
            size=int(sequence.size * self.mask_ratio),
            replace=False
        )
        masked.flat[mask_indices] = 0
        return masked
    
    def apply(self, sequence: np.ndarray, mask_type: str = 'time') -> np.ndarray:
        """
        Apply geometric masking
        
        Args:
            sequence: Input sequence
            mask_type: Type of masking ('time', 'feature', 'random')
        
        Returns:
            Masked sequence
        """
        if mask_type == 'time':
            return self.time_mask(sequence)
        elif mask_type == 'feature':
            return self.feature_mask(sequence)
        elif mask_type == 'random':
            return self.random_mask(sequence)
        else:
            raise ValueError(f"Unknown mask type: {mask_type}")


class DataPreprocessor:
    """Main data preprocessing class"""
    
    def __init__(self, 
                 sequence_length: int = 100,
                 stride: int = 10,
                 test_size: float = 0.2,
                 val_size: float = 0.1,
                 normalize: bool = True):
        """
        Args:
            sequence_length: Length of time series sequences
            stride: Stride for sliding window
            test_size: Proportion of data for testing
            val_size: Proportion of data for validation
            normalize: Whether to normalize the data
        """
        self.sequence_length = sequence_length
        self.stride = stride
        self.test_size = test_size
        self.val_size = val_size
        self.normalize = normalize
        self.scaler = StandardScaler()
        self.geometric_masking = GeometricMasking()
    
    def load_data(self, file_path: str, sample_households: int = 50) -> pd.DataFrame:
        """
        Load and prepare the London electricity consumption dataset
        
        Args:
            file_path: Path to CSV file
            sample_households: Number of households to sample (for faster processing)
        
        Returns:
            Processed DataFrame
        """
        print("Loading data...")
        # Read in chunks to handle large files
        chunk_list = []
        chunk_size = 100000
        
        for chunk in pd.read_csv(file_path, chunksize=chunk_size):
            chunk_list.append(chunk)
            if len(chunk_list) * chunk_size > 5000000:  # Limit total size
                break
        
        df = pd.concat(chunk_list, ignore_index=True)
        
        # Convert DateTime
        df['DateTime'] = pd.to_datetime(df['DateTime'])
        
        # Convert consumption column to numeric (handle string values)
        consumption_col = 'KWH/hh (per half hour) '
        df[consumption_col] = pd.to_numeric(df[consumption_col], errors='coerce')
        
        # Remove rows with missing or zero consumption
        df = df[df[consumption_col].notna() & (df[consumption_col] > 0)]
        
        # Sample households if needed
        if sample_households > 0:
            unique_households = df['LCLid'].unique()
            if len(unique_households) > sample_households:
                sampled_households = np.random.choice(
                    unique_households, 
                    size=sample_households, 
                    replace=False
                )
                df = df[df['LCLid'].isin(sampled_households)]
        
        # Sort by household and time
        df = df.sort_values(['LCLid', 'DateTime']).reset_index(drop=True)
        
        print(f"Loaded {len(df)} records from {df['LCLid'].nunique()} households")
        return df
    
    def create_multivariate_sequences(self, df: pd.DataFrame) -> Tuple[np.ndarray, np.ndarray]:
        """
        Create multivariate time series sequences from the dataset
        
        Args:
            df: Input DataFrame
        
        Returns:
            sequences: Array of shape (n_sequences, sequence_length, n_features)
            labels: Array of shape (n_sequences,) - 0 for normal, 1 for anomaly
        """
        sequences = []
        labels = []
        
        # Group by household
        for household_id, group in df.groupby('LCLid'):
            # Extract consumption values
            consumption = group['KWH/hh (per half hour) '].values
            
            # Create features: consumption, hour, day_of_week, month
            group['hour'] = group['DateTime'].dt.hour
            group['day_of_week'] = group['DateTime'].dt.dayofweek
            group['month'] = group['DateTime'].dt.month
            
            # Create multivariate features
            features = np.column_stack([
                group['KWH/hh (per half hour) '].values,
                group['hour'].values / 24.0,  # Normalize hour
                group['day_of_week'].values / 7.0,  # Normalize day
                group['month'].values / 12.0  # Normalize month
            ])
            
            # Create sliding windows
            for i in range(0, len(features) - self.sequence_length + 1, self.stride):
                seq = features[i:i + self.sequence_length]
                sequences.append(seq)
                
                # Simple anomaly label: high consumption deviation
                mean_consumption = seq[:, 0].mean()
                std_consumption = seq[:, 0].std()
                # Label as anomaly if consumption is > 3 std from mean
                is_anomaly = 1 if np.any(np.abs(seq[:, 0] - mean_consumption) > 3 * std_consumption) else 0
                labels.append(is_anomaly)
        
        sequences = np.array(sequences)
        labels = np.array(labels)
        
        print(f"Created {len(sequences)} sequences of shape {sequences.shape}")
        return sequences, labels
    
    def preprocess(self, 
                   file_path: str,
                   apply_augmentation: bool = True) -> Tuple[DataLoader, DataLoader, DataLoader]:
        """
        Complete preprocessing pipeline
        
        Args:
            file_path: Path to data file
            apply_augmentation: Whether to apply geometric masking augmentation
        
        Returns:
            train_loader, val_loader, test_loader
        """
        # Load data
        df = self.load_data(file_path)
        
        # Create sequences
        sequences, labels = self.create_multivariate_sequences(df)
        
        # Normalize
        if self.normalize:
            n_samples, n_timesteps, n_features = sequences.shape
            sequences_reshaped = sequences.reshape(-1, n_features)
            sequences_normalized = self.scaler.fit_transform(sequences_reshaped)
            sequences = sequences_normalized.reshape(n_samples, n_timesteps, n_features)
        
        # Apply geometric masking augmentation to training data
        if apply_augmentation:
            augmented_sequences = []
            augmented_labels = []
            
            # Augment normal samples (label == 0)
            normal_indices = np.where(labels == 0)[0]
            for idx in normal_indices[:len(normal_indices) // 2]:  # Augment half of normal samples
                seq = sequences[idx]
                # Apply different masking strategies
                for mask_type in ['time', 'feature', 'random']:
                    masked_seq = self.geometric_masking.apply(seq, mask_type=mask_type)
                    augmented_sequences.append(masked_seq)
                    augmented_labels.append(0)  # Still normal
        
            if len(augmented_sequences) > 0:
                augmented_sequences = np.array(augmented_sequences)
                augmented_labels = np.array(augmented_labels)
                sequences = np.vstack([sequences, augmented_sequences])
                labels = np.hstack([labels, augmented_labels])
                print(f"After augmentation: {len(sequences)} sequences")
        
        # Split data
        X_train, X_temp, y_train, y_temp = train_test_split(
            sequences, labels, test_size=self.test_size + self.val_size, 
            random_state=42, stratify=labels
        )
        
        X_val, X_test, y_val, y_test = train_test_split(
            X_temp, y_temp, test_size=self.test_size / (self.test_size + self.val_size),
            random_state=42, stratify=y_temp
        )
        
        # Create datasets
        train_dataset = TimeSeriesDataset(X_train, y_train)
        val_dataset = TimeSeriesDataset(X_val, y_val)
        test_dataset = TimeSeriesDataset(X_test, y_test)
        
        # Create data loaders
        train_loader = DataLoader(train_dataset, batch_size=32, shuffle=True)
        val_loader = DataLoader(val_dataset, batch_size=32, shuffle=False)
        test_loader = DataLoader(test_dataset, batch_size=32, shuffle=False)
        
        print(f"Train: {len(X_train)}, Val: {len(X_val)}, Test: {len(X_test)}")
        
        return train_loader, val_loader, test_loader

