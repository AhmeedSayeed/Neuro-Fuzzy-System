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
        pass

    def derivative(self, net: np.ndarray, output: np.ndarray) -> np.ndarray:
        pass


class Tanh(Activation):
    """Hyperbolic tangent activation: f(x) = tanh(x)."""

    name = "tanh"

    def forward(self, net: np.ndarray) -> np.ndarray:
        pass

    def derivative(self, net: np.ndarray, output: np.ndarray) -> np.ndarray:
        pass


class ReLU(Activation):
    """Rectified Linear Unit activation: f(x) = max(0, x)."""

    name = "relu"

    def forward(self, net: np.ndarray) -> np.ndarray:
        pass

    def derivative(self, net: np.ndarray, output: np.ndarray) -> np.ndarray:
        pass


class Softmax(Activation):
    """Softmax activation for multi-class probability outputs."""

    name = "softmax"

    def forward(self, net: np.ndarray) -> np.ndarray:
        pass

    def derivative(self, net: np.ndarray, output: np.ndarray) -> np.ndarray:
        pass


class Linear(Activation):
    """Identity activation: f(x) = x (typically used for regression outputs)."""

    name = "linear"

    def forward(self, net: np.ndarray) -> np.ndarray:
        pass

    def derivative(self, net: np.ndarray, output: np.ndarray) -> np.ndarray:
        pass


def get_activation(name: str) -> Activation:
    """Factory helper to instantiate an Activation by its string name."""
    pass
