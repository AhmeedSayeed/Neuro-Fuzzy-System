"""Fully-connected (dense) layer abstraction for forward and backward propagation."""

from typing import Optional, Union
import numpy as np

from .activations import Activation


class DenseLayer:
    """Represents a single fully-connected layer h connecting layer (h-1) to layer h."""

    input_size: int
    output_size: int
    activation: Activation
    weight_init: str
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
        if input_size <= 0 or output_size <= 0:
            raise ValueError("input_size and output_size must be positive")
        self.input_size = input_size
        self.output_size = output_size
        self.activation = activation if isinstance(activation, Activation) else self._get_activation(activation)
        self.weight_init = weight_init.strip().lower()
        self.use_bias = use_bias
        self.last_input = None
        self.last_net = None
        self.last_output = None
        self.delta = None
        self.dW = np.zeros((output_size, input_size), dtype=float)
        self.db = np.zeros((output_size, 1), dtype=float) if use_bias else None
        self._initialize_parameters(self.weight_init, rng)

    @staticmethod
    def _get_activation(name: str) -> Activation:
        from .activations import get_activation

        return get_activation(name)

    def _initialize_parameters(
        self,
        weight_init: str,
        rng: Optional[np.random.Generator] = None,
    ) -> None:
        """Initialize weights (e.g., uniform, xavier, he) and biases."""
        rng = rng or np.random.default_rng()
        initializer = weight_init.strip().lower()
        if initializer == "uniform":
            limit = 0.5
            self.weights = rng.uniform(-limit, limit, (self.output_size, self.input_size))
        elif initializer == "xavier":
            limit = np.sqrt(6.0 / (self.input_size + self.output_size))
            self.weights = rng.uniform(-limit, limit, (self.output_size, self.input_size))
        elif initializer == "he":
            self.weights = rng.normal(
                0.0,
                np.sqrt(2.0 / self.input_size),
                (self.output_size, self.input_size),
            )
        else:
            raise ValueError(f"Unknown weight initialization: {weight_init!r}")
        self.biases = np.zeros((self.output_size, 1), dtype=float) if self.use_bias else None

    def forward(self, a_prev: np.ndarray) -> np.ndarray:
        """Cache A^{h-1}, compute net^h = W^h @ A^{h-1} + b^h and A^h = f(net^h)."""
        a_prev = np.asarray(a_prev, dtype=float)
        if a_prev.ndim not in (1, 2) or a_prev.shape[0] != self.input_size:
            raise ValueError(
                f"Expected input shape ({self.input_size},) or ({self.input_size}, batch), "
                f"got {a_prev.shape}"
            )
        self.last_input = a_prev
        self.last_net = self.weights @ a_prev
        if self.biases is not None:
            self.last_net = self.last_net + self.biases
        self.last_output = self.activation.forward(self.last_net)
        return self.last_output

    def backward(self, upstream_grad: np.ndarray) -> np.ndarray:
        """Compute delta^h, accumulate dW and db, and return (W^h)^T @ delta^h."""
        if self.last_input is None or self.last_net is None or self.last_output is None:
            raise RuntimeError("forward must be called before backward")
        upstream_grad = np.asarray(upstream_grad, dtype=float)
        derivative = self.activation.derivative(self.last_net, self.last_output)
        if self.activation.name == "softmax":
            if self.last_output.ndim == 1:
                self.delta = derivative @ upstream_grad
            else:
                self.delta = np.einsum("bij,jb->ib", derivative, upstream_grad)
        else:
            self.delta = upstream_grad * derivative
        self.dW += np.outer(self.delta, self.last_input) if self.last_input.ndim == 1 else self.delta @ self.last_input.T
        if self.db is not None:
            self.db += self.delta.reshape(self.output_size, -1).sum(axis=1, keepdims=True)
        return self.weights.T @ self.delta

    def update_weights(self, learning_rate: float) -> None:
        """Apply gradient descent update to weights and biases using accumulated dW, db."""
        self.weights -= learning_rate * self.dW
        if self.biases is not None and self.db is not None:
            self.biases -= learning_rate * self.db

    def reset_gradients(self) -> None:
        """Reset accumulated gradients dW and db before the next batch."""
        self.dW.fill(0.0)
        if self.db is not None:
            self.db.fill(0.0)

    def to_dict(self) -> dict:
        """Serialize layer architecture and learned weights/biases to a dictionary."""
        return {
            "input_size": self.input_size,
            "output_size": self.output_size,
            "activation": self.activation.name,
            "weight_init": self.weight_init,
            "use_bias": self.use_bias,
            "weights": self.weights.tolist(),
            "biases": None if self.biases is None else self.biases.tolist(),
        }

    @classmethod
    def from_dict(cls, data: dict) -> "DenseLayer":
        """Reconstruct a DenseLayer (with weights and biases) from a dictionary."""
        layer = cls(
            input_size=data["input_size"],
            output_size=data["output_size"],
            activation=data["activation"],
            weight_init=data.get("weight_init", "xavier"),
            use_bias=data.get("use_bias", data.get("biases") is not None),
            rng=np.random.default_rng(0),
        )
        layer.weights = np.asarray(data["weights"], dtype=float)
        if layer.weights.shape != (layer.output_size, layer.input_size):
            raise ValueError("Serialized weights do not match the layer dimensions")
        if layer.use_bias:
            if data.get("biases") is None:
                raise ValueError("Serialized biases are required when use_bias is true")
            layer.biases = np.asarray(data["biases"], dtype=float).reshape(layer.output_size, 1)
        return layer
