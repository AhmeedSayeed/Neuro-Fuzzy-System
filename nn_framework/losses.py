"""Loss function interfaces and implementations (Strategy Pattern)."""

from abc import ABC, abstractmethod
import numpy as np


class Loss(ABC):
    """Abstract base class for neural network loss functions."""

    name: str

    @abstractmethod
    def compute(self, y_pred: np.ndarray, y_true: np.ndarray) -> float:
        """Compute scalar loss value between predictions and true targets."""
        pass

    @abstractmethod
    def derivative(self, y_pred: np.ndarray, y_true: np.ndarray) -> np.ndarray:
        """Compute partial derivative of the loss with respect to y_pred (dE/da^o)."""
        pass


class MSELoss(Loss):
    """Mean / Sum Squared Error loss."""

    name = "mse"

    def compute(self, y_pred: np.ndarray, y_true: np.ndarray) -> float:
        pass

    def derivative(self, y_pred: np.ndarray, y_true: np.ndarray) -> np.ndarray:
        pass


class BinaryCrossEntropyLoss(Loss):
    """Binary Cross-Entropy loss for binary classification tasks."""

    name = "bce"

    def compute(self, y_pred: np.ndarray, y_true: np.ndarray) -> float:
        pass

    def derivative(self, y_pred: np.ndarray, y_true: np.ndarray) -> np.ndarray:
        pass


class CategoricalCrossEntropyLoss(Loss):
    """Categorical Cross-Entropy loss for multi-class classification tasks."""

    name = "cce"

    def compute(self, y_pred: np.ndarray, y_true: np.ndarray) -> float:
        pass

    def derivative(self, y_pred: np.ndarray, y_true: np.ndarray) -> np.ndarray:
        pass


def get_loss(name: str) -> Loss:
    """Factory helper to instantiate a Loss by its string name."""
    pass
