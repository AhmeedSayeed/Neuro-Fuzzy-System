"""Fully-connected (dense) layer abstraction for forward and backward propagation."""

from typing import Optional, Union
import numpy as np

from .activations import Activation


class DenseLayer:
    """Represents a single fully-connected layer h connecting layer (h-1) to layer h."""

    input_size: int
    output_size: int
    activation: Activation
    use_bias: bool
    weights: np.ndarray
    biases: Optional[np.ndarray]
    last_input: Optional[np.ndarray]
    last_net: Optional[np.ndarray]
    last_output: Optional[np.ndarray]
    delta: Optional[np.ndarray]
    dW: Optional[np.ndarray]
    db: Optional[np.ndarray]

    def __init__(
        self,
        input_size: int,
        output_size: int,
        activation: Union[str, Activation] = "sigmoid",
        weight_init: str = "xavier",
        use_bias: bool = True,
        rng: Optional[np.random.Generator] = None,
    ) -> None:
        pass

    def _initialize_parameters(
        self,
        weight_init: str,
        rng: Optional[np.random.Generator] = None,
    ) -> None:
        """Initialize weights (e.g., uniform, xavier, he) and biases."""
        pass

    def forward(self, a_prev: np.ndarray) -> np.ndarray:
        """Cache A^{h-1}, compute net^h = W^h @ A^{h-1} + b^h and A^h = f(net^h)."""
        pass

    def backward(self, upstream_grad: np.ndarray) -> np.ndarray:
        """Compute delta^h, accumulate dW and db, and return (W^h)^T @ delta^h."""
        pass

    def update_weights(self, learning_rate: float) -> None:
        """Apply gradient descent update to weights and biases using accumulated dW, db."""
        pass

    def reset_gradients(self) -> None:
        """Reset accumulated gradients dW and db before the next batch."""
        pass

    def to_dict(self) -> dict:
        """Serialize layer architecture and learned weights/biases to a dictionary."""
        pass

    @classmethod
    def from_dict(cls, data: dict) -> "DenseLayer":
        """Reconstruct a DenseLayer (with weights and biases) from a dictionary."""
        pass
