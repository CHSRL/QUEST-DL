"""
Dataloader utilities for CIMPL.

Provides:
    - SequenceDataset: builds (x_dyn, x_stat), y from numpy arrays
    - create_loaders: returns train_loader, val_loader, test_loader

Supports dynamic + static features and matches BaseModel + LSTMStatDyn expectations.

"""

from __future__ import annotations

import numpy as np
import torch
from torch.utils.data import Dataset, DataLoader
from typing import Tuple, Optional


class SequenceDataset(Dataset):
    """
    A generic dataset for dynamic + static samples.

    X_dyn:  numpy [N, T, dyn_features]
    X_stat: numpy [N, stat_features] or None
    y:      numpy [N, 1]

    Returns either:
       ( (x_dyn, x_stat), y )   if static exists
       ( x_dyn, y )             if static is None
    """

    def __init__(self, X_dyn: np.ndarray, y: np.ndarray, X_stat: Optional[np.ndarray] = None):
        super().__init__()
        self.X_dyn = torch.tensor(X_dyn, dtype=torch.float32)
        self.y = torch.tensor(y, dtype=torch.float32)
        self.X_stat = torch.tensor(X_stat, dtype=torch.float32) if X_stat is not None else None

    def __len__(self):
        return len(self.X_dyn)

    def __getitem__(self, idx):
        x_dyn = self.X_dyn[idx]  # [T, dyn_features]
        target = self.y[idx]
        if self.X_stat is None:
            return x_dyn, target
        else:
            x_stat = self.X_stat[idx]  # [stat_features]
            return (x_dyn, x_stat), target


    
#NEW

def _split_indices(n_samples: int,train_frac: float,val_frac: float):

    n_train = int(train_frac * n_samples)
    n_val = int(val_frac * n_samples)

    train_idx = np.arange(0, n_train)
    val_idx = np.arange(n_train,n_train + n_val)
    test_idx = np.arange(n_train + n_val,n_samples)

    return train_idx, val_idx, test_idx


def create_loaders(
    X_dyn: np.ndarray,
    X_stat: Optional[np.ndarray],
    y: np.ndarray,
    train_frac: float = 0.7,
    val_frac: float = 0.1,
    batch_size: int = 64,
    shuffle: bool = True,
    num_workers: int = 0,
) -> Tuple[DataLoader, Optional[DataLoader], DataLoader]:
    """
    Create train, val, test dataloaders for CIMPL models.

    Returns:
        train_loader, val_loader, test_loader

    val_loader may be None if val_frac=0.
    """

    N = len(X_dyn)
    train_idx, val_idx, test_idx = _split_indices(N, train_frac, val_frac)

    train_data = SequenceDataset(X_dyn[train_idx], y[train_idx], X_stat[train_idx] if X_stat is not None else None)
    test_data = SequenceDataset(X_dyn[test_idx], y[test_idx], X_stat[test_idx] if X_stat is not None else None)

    val_loader = None
    if val_frac > 0:
        val_data = SequenceDataset(X_dyn[val_idx], y[val_idx], X_stat[val_idx] if X_stat is not None else None)
        val_loader = DataLoader(val_data, batch_size=batch_size, shuffle=False, num_workers=num_workers)

    train_loader = DataLoader(train_data, batch_size=batch_size, shuffle=shuffle, num_workers=num_workers)
    test_loader = DataLoader(test_data, batch_size=batch_size, shuffle=False, num_workers=num_workers)

    return train_loader, val_loader, test_loader, train_idx, val_idx, test_idx


if __name__ == "__main__":
    print("Dataloader module for CIMPL: provides SequenceDataset + create_loaders.")
    

