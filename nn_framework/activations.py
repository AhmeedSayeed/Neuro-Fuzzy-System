"""Activation function interfaces and implementations (Strategy Pattern)."""

from abc import ABC, abstractmethod
import numpy as np


class Activation(ABC):
    """Abstract base class for neural network activation functions."""

    name: str

    @abstractmethod
    def forward(self, net: np.ndarray) -> np.ndarray:
        """Compute elementwise activation A = f(net)."""
        pass

    @abstractmethod
    def derivative(self, net: np.ndarray, output: np.ndarray) -> np.ndarray:
        """Compute elementwise derivative f'(net)."""
        pass


class Sigmoid(Activation):
    """Sigmoid activation: f(x) = 1 / (1 + exp(-x))."""

    name = "sigmoid"

    def forward(self, net: np.ndarray) -> np.ndarray:
        net = np.asarray(net)
        return 1.0 / (1.0 + np.exp(-np.clip(net, -709.0, 709.0)))

    def derivative(self, net: np.ndarray, output: np.ndarray) -> np.ndarray:
        return output * (1.0 - output)


class Tanh(Activation):
    """Hyperbolic tangent activation: f(x) = tanh(x)."""

    name = "tanh"

    def forward(self, net: np.ndarray) -> np.ndarray:
        return np.tanh(net)

    def derivative(self, net: np.ndarray, output: np.ndarray) -> np.ndarray:
        return 1.0 - output**2


class ReLU(Activation):
    """Rectified Linear Unit activation: f(x) = max(0, x)."""

    name = "relu"

    def forward(self, net: np.ndarray) -> np.ndarray:
        return np.maximum(0.0, net)

    def derivative(self, net: np.ndarray, output: np.ndarray) -> np.ndarray:
        return (net > 0.0).astype(float)


class Softmax(Activation):
    """Softmax activation for multi-class probability outputs."""

    name = "softmax"

    def forward(self, net: np.ndarray) -> np.ndarray:
        net = np.asarray(net)
        axis = 0 if net.ndim > 1 else -1
        shifted = net - np.max(net, axis=axis, keepdims=True)
        exponentials = np.exp(shifted)
        return exponentials / np.sum(exponentials, axis=axis, keepdims=True)

    def derivative(self, net: np.ndarray, output: np.ndarray) -> np.ndarray:
        if output.ndim <= 1:
            return np.diagflat(output) - np.outer(output, output)
        return np.stack(
            [np.diag(probabilities) - np.outer(probabilities, probabilities)
             for probabilities in output.T],
            axis=0,
        )


class Linear(Activation):
    """Identity activation: f(x) = x (typically used for regression outputs)."""

    name = "linear"

    def forward(self, net: np.ndarray) -> np.ndarray:
        return np.asarray(net)

    def derivative(self, net: np.ndarray, output: np.ndarray) -> np.ndarray:
        return np.ones_like(net, dtype=float)


def get_activation(name: str) -> Activation:
    """Factory helper to instantiate an Activation by its string name."""
    activations = {
        "sigmoid": Sigmoid,
        "tanh": Tanh,
        "relu": ReLU,
        "softmax": Softmax,
        "linear": Linear,
    }
    try:
        return activations[name.strip().lower()]()
    except (AttributeError, KeyError) as error:
        raise ValueError(f"Unknown activation: {name!r}") from error
