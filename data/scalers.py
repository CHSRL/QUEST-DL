import numpy as np
from QuestDL.data.base_scaler import BaseScaler


class Normalization(BaseScaler):
    """
    Min-Max scaler for vectors or matrices:
    y: [N] or [N, 1]
    X_stat: [N, n_features]
    """

    def __init__(self, eps: float = 1e-8):
        self.min = None
        self.max = None
        self.eps = eps

    def fit(self, x: np.ndarray):
        x = np.asarray(x)

        if x.ndim == 1:
            self.min = x.min()
            self.max = x.max()
        else:
            self.min = np.min(x, axis=0)
            self.max = np.max(x, axis=0)
            
        return self

    def transform(self, x: np.ndarray) -> np.ndarray:
        return (x - self.min) / (self.max - self.min + self.eps)

    def inverse_transform(self, x: np.ndarray) -> np.ndarray:
        return x * (self.max - self.min + self.eps) + self.min


class StandardScaler(BaseScaler):
    """(x - mean) / std"""

    def __init__(self, eps: float = 1e-8):
        self.mean = None
        self.std = None
        self.eps = eps

    def fit(self, x: np.ndarray):
        self.mean = np.mean(x, axis=0)
        self.std = np.std(x, axis=0)

    def transform(self, x: np.ndarray) -> np.ndarray:
        return (x - self.mean) / (self.std + self.eps)

    def inverse_transform(self, x: np.ndarray) -> np.ndarray:
        return x * (self.std + self.eps) + self.mean

