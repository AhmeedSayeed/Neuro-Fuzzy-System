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
        difference = np.asarray(y_pred) - np.asarray(y_true)
        return float(np.mean(difference**2))

    def derivative(self, y_pred: np.ndarray, y_true: np.ndarray) -> np.ndarray:
        difference = np.asarray(y_pred) - np.asarray(y_true)
        return 2.0 * difference / difference.size


class BinaryCrossEntropyLoss(Loss):
    """Binary Cross-Entropy loss for binary classification tasks."""

    name = "bce"

    def compute(self, y_pred: np.ndarray, y_true: np.ndarray) -> float:
        y_pred = np.asarray(y_pred)
        y_true = np.asarray(y_true)
        clipped = np.clip(y_pred, np.finfo(float).eps, 1.0 - np.finfo(float).eps)
        return float(-np.mean(y_true * np.log(clipped) + (1.0 - y_true) * np.log(1.0 - clipped)))

    def derivative(self, y_pred: np.ndarray, y_true: np.ndarray) -> np.ndarray:
        y_pred = np.asarray(y_pred)
        y_true = np.asarray(y_true)
        clipped = np.clip(y_pred, np.finfo(float).eps, 1.0 - np.finfo(float).eps)
        return (clipped - y_true) / (clipped * (1.0 - clipped) * y_pred.size)


class CategoricalCrossEntropyLoss(Loss):
    """Categorical Cross-Entropy loss for multi-class classification tasks."""

    name = "cce"

    def compute(self, y_pred: np.ndarray, y_true: np.ndarray) -> float:
        y_pred = np.asarray(y_pred)
        y_true = np.asarray(y_true)
        clipped = np.clip(y_pred, np.finfo(float).eps, 1.0)
        axis = 0 if y_pred.ndim > 1 else -1
        return float(-np.mean(np.sum(y_true * np.log(clipped), axis=axis)))

    def derivative(self, y_pred: np.ndarray, y_true: np.ndarray) -> np.ndarray:
        y_pred = np.asarray(y_pred)
        y_true = np.asarray(y_true)
        clipped = np.clip(y_pred, np.finfo(float).eps, 1.0)
        batch_size = y_pred.shape[1] if y_pred.ndim > 1 else 1
        return -y_true / clipped / batch_size


def get_loss(name: str) -> Loss:
    """Factory helper to instantiate a Loss by its string name."""
    losses = {
        "mse": MSELoss,
        "bce": BinaryCrossEntropyLoss,
        "cce": CategoricalCrossEntropyLoss,
    }
    try:
        return losses[name.strip().lower()]()
    except (AttributeError, KeyError) as error:
        raise ValueError(f"Unknown loss: {name!r}") from error
