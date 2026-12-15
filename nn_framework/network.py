"""Feedforward Neural Network orchestrator."""

from typing import Callable, Optional, Union
import numpy as np

from .activations import Activation
from .config import TrainingConfig
from .layer import DenseLayer
from .losses import Loss


class NeuralNetwork:
    """Modular Feedforward Neural Network (FFNN) supporting training, evaluation, and persistence."""

    input_dim: int
    config: TrainingConfig
    layers: list[DenseLayer]
    loss: Loss
    rng: np.random.Generator

    def __init__(
        self,
        input_dim: int,
        config: Optional[TrainingConfig] = None,
    ) -> None:
        pass

    def add_layer(
        self,
        units: int,
        activation: Union[str, Activation] = "sigmoid",
        weight_init: str = "xavier",
        use_bias: bool = True,
    ) -> None:
        """Append a DenseLayer, inferring its input_size from the preceding layer."""
        pass

    def forward(self, x: np.ndarray) -> np.ndarray:
        """Propagate input x forward sequentially through all layers."""
        pass

    def backward(self, y_pred: np.ndarray, y_true: np.ndarray) -> None:
        """Propagate error gradients backward from the loss through all layers."""
        pass

    def _update_layers(self) -> None:
        """Update weights and biases across all layers and reset gradients."""
        pass

    def fit(
        self,
        x_train: np.ndarray,
        y_train: np.ndarray,
        x_val: Optional[np.ndarray] = None,
        y_val: Optional[np.ndarray] = None,
        on_epoch_end: Optional[Callable[[int, float, Optional[float]], None]] = None,
    ) -> dict[str, list[float]]:
        """Train the network using vanilla SGD, mini-batch, or batch gradient descent."""
        pass

    def evaluate(
        self,
        x_test: np.ndarray,
        y_test: np.ndarray,
        metrics: Optional[list[str]] = None,
    ) -> dict[str, float]:
        """Evaluate the trained network on test data without updating weights."""
        pass

    def predict(self, x: np.ndarray) -> np.ndarray:
        """Run forward propagation on new input samples and return predictions."""
        pass

    def save(self, filepath: str) -> None:
        """Save network architecture, hyperparameters, and trained weights/biases to a file."""
        pass

    @classmethod
    def load(cls, filepath: str) -> "NeuralNetwork":
        """Load a saved NeuralNetwork model from a file."""
        pass
