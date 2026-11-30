from abc import ABC, abstractmethod
import numpy as np


class BaseScaler(ABC):
    """Abstract base class for scalers"""

    @abstractmethod
    def fit(self, x: np.ndarray):
        pass

    @abstractmethod
    def transform(self, x: np.ndarray) -> np.ndarray:
        pass

    def fit_transform(self, x: np.ndarray) -> np.ndarray:
        self.fit(x)
        return self.transform(x)
