"""Feedforward Neural Network orchestrator."""

from typing import Callable, Optional, Union
import json
from pathlib import Path
import numpy as np

from .activations import Activation
from .config import TrainingConfig
from .layer import DenseLayer
from .losses import Loss, get_loss


class NeuralNetwork:
    """Modular Feedforward Neural Network (FFNN) supporting training, evaluation, and persistence."""

    input_dim: int
    config: TrainingConfig
    layers: list[DenseLayer]
    loss: Loss
    rng: np.random.Generator
    _last_input_is_single: Optional[bool]

    def __init__(
        self,
        input_dim: int,
        config: Optional[TrainingConfig] = None,
    ) -> None:
        if (
            isinstance(input_dim, bool)
            or not isinstance(input_dim, (int, np.integer))
            or input_dim <= 0
        ):
            raise ValueError("input_dim must be a positive integer")
        if config is not None and not isinstance(config, TrainingConfig):
            raise TypeError("config must be a TrainingConfig or None")

        self.input_dim = int(input_dim)
        self.config = config if config is not None else TrainingConfig()
        self.layers = []
        self.loss = get_loss(self.config.loss)
        self.rng = np.random.default_rng(self.config.random_seed)
        self._last_input_is_single = None

    def add_layer(
        self,
        units: int,
        activation: Union[str, Activation] = "sigmoid",
        weight_init: str = "xavier",
        use_bias: bool = True,
    ) -> None:
        """Append a DenseLayer, inferring its input_size from the preceding layer."""
        if (
            isinstance(units, bool)
            or not isinstance(units, (int, np.integer))
            or units <= 0
        ):
            raise ValueError("units must be a positive integer")

        input_size = self.layers[-1].output_size if self.layers else self.input_dim
        layer = DenseLayer(
            input_size=input_size,
            output_size=int(units),
            activation=activation,
            weight_init=weight_init,
            use_bias=use_bias,
            rng=self.rng,
        )
        self.layers.append(layer)

    def forward(self, x: np.ndarray) -> np.ndarray:
        """Propagate input x forward sequentially through all layers."""
        if not self.layers:
            raise RuntimeError("Cannot run forward pass before adding layers")

        x_arr = np.asarray(x, dtype=float)
        if x_arr.ndim == 1:
            if x_arr.shape[0] != self.input_dim:
                raise ValueError(
                    f"Expected input of shape ({self.input_dim},), got {x_arr.shape}"
                )
            is_single = True
            activations = x_arr.reshape(self.input_dim, 1)
        elif x_arr.ndim == 2:
            if x_arr.shape[0] == 0:
                raise ValueError("Input batch must contain at least one sample")
            if x_arr.shape[1] != self.input_dim:
                raise ValueError(
                    f"Expected input of shape (n_samples, {self.input_dim}), "
                    f"got {x_arr.shape}"
                )
            is_single = False
            activations = x_arr.T
        else:
            raise ValueError(
                f"Expected input of shape ({self.input_dim},) or "
                f"(n_samples, {self.input_dim}), got {x_arr.shape}"
            )

        for layer in self.layers:
            activations = layer.forward(activations)

        self._last_input_is_single = is_single
        return activations[:, 0] if is_single else activations.T

    @staticmethod
    def _one_hot_labels(
        labels: np.ndarray,
        batch_size: int,
        output_size: int,
    ) -> np.ndarray:
        flat = np.asarray(labels, dtype=float).reshape(-1)
        if flat.size != batch_size:
            raise ValueError(
                f"Expected {batch_size} class labels, got {flat.size}"
            )
        rounded = np.round(flat)
        if not np.allclose(flat, rounded):
            raise ValueError("Class labels must be integers")
        if np.any(rounded < 0) or np.any(rounded >= output_size):
            raise ValueError(
                f"Class labels must be in the range [0, {output_size - 1}]"
            )
        one_hot = np.zeros((batch_size, output_size), dtype=float)
        one_hot[np.arange(batch_size), rounded.astype(int)] = 1.0
        return one_hot.T

    def _normalize_output_array(
        self,
        values: np.ndarray,
        name: str,
        allow_labels: bool = False,
    ) -> np.ndarray:
        if not self.layers:
            raise RuntimeError("Cannot process outputs before adding layers")
        last_layer = self.layers[-1]
        cache = last_layer.last_output
        if cache is None or self._last_input_is_single is None:
            raise RuntimeError("forward must be called before processing outputs")

        output_size = last_layer.output_size
        batch_size = cache.shape[1]
        is_single = self._last_input_is_single
        arr = np.asarray(values, dtype=float)

        if is_single:
            if arr.ndim == 0:
                if output_size == 1:
                    return arr.reshape(1, 1)
                if allow_labels:
                    return self._one_hot_labels(arr, 1, output_size)
                raise ValueError(
                    f"{name} must have shape ({output_size},), got {arr.shape}"
                )
            if arr.ndim == 1:
                if arr.shape[0] == output_size:
                    return arr.reshape(output_size, 1)
                if allow_labels and output_size > 1 and arr.shape[0] == 1:
                    return self._one_hot_labels(arr, 1, output_size)
                raise ValueError(
                    f"{name} must have shape ({output_size},), got {arr.shape}"
                )
            if arr.ndim == 2:
                if arr.shape == (output_size, 1):
                    return arr
                if arr.shape == (1, output_size):
                    return arr.T
                if allow_labels and output_size > 1 and arr.shape == (1, 1):
                    return self._one_hot_labels(arr, 1, output_size)
                raise ValueError(
                    f"{name} must have shape ({output_size},), got {arr.shape}"
                )
            raise ValueError(
                f"{name} must have shape ({output_size},), got {arr.shape}"
            )

        if arr.ndim == 0:
            if batch_size == 1:
                if output_size == 1:
                    return arr.reshape(1, 1)
                if allow_labels:
                    return self._one_hot_labels(arr, 1, output_size)
            raise ValueError(
                f"{name} must have shape ({batch_size}, {output_size}) "
                f"for a batch forward pass, got {arr.shape}"
            )

        if output_size == 1:
            if arr.ndim == 1 and arr.shape[0] == batch_size:
                return arr.reshape(1, batch_size)
            if arr.ndim == 2:
                if arr.shape == (batch_size, 1):
                    return arr.T
                if arr.shape == (1, batch_size):
                    return arr
            raise ValueError(
                f"{name} must have shape ({batch_size}, 1) "
                f"for a batch forward pass, got {arr.shape}"
            )

        if arr.ndim == 1:
            if allow_labels and arr.shape[0] == batch_size:
                return self._one_hot_labels(arr, batch_size, output_size)
            raise ValueError(
                f"{name} must have shape ({batch_size}, {output_size}) "
                f"or ({batch_size},) class labels, got {arr.shape}"
            )
        if arr.ndim != 2:
            raise ValueError(
                f"{name} must have shape ({batch_size}, {output_size}), "
                f"got {arr.shape}"
            )
        if arr.shape == (batch_size, output_size):
            return arr.T
        if arr.shape == (output_size, batch_size):
            return arr
        if allow_labels and (
            arr.shape == (batch_size, 1) or arr.shape == (1, batch_size)
        ):
            return self._one_hot_labels(arr, batch_size, output_size)
        raise ValueError(
            f"{name} must have shape ({batch_size}, {output_size}), "
            f"got {arr.shape}"
        )

    def backward(self, y_pred: np.ndarray, y_true: np.ndarray) -> None:
        """Propagate error gradients backward from the loss through all layers."""
        if not self.layers:
            raise RuntimeError("Cannot run backward pass before adding layers")
        last_layer = self.layers[-1]
        if last_layer.last_output is None or self._last_input_is_single is None:
            raise RuntimeError("forward must be called before backward")

        batch_size = last_layer.last_output.shape[1]
        pred_internal = self._normalize_output_array(
            y_pred, "y_pred", allow_labels=False
        )
        true_internal = self._normalize_output_array(
            y_true, "y_true", allow_labels=True
        )

        # Delta-rule output error: delta^o = (target - out) * f'(net).
        # DenseLayer computes the negated gradient and update_weights subtracts it,
        # which is equivalent to the textbook W <- W + learning_rate * delta * input.
        if self.loss.name == "mse":
            upstream = (pred_internal - true_internal) / batch_size
        else:
            upstream = self.loss.derivative(pred_internal, true_internal)

        for layer in reversed(self.layers):
            upstream = layer.backward(upstream)

    def _update_layers(self) -> None:
        """Update weights and biases across all layers and reset gradients."""
        for layer in self.layers:
            layer.update_weights(self.config.learning_rate)
            layer.reset_gradients()

    def _normalize_features_batch(
        self,
        x: np.ndarray,
        name: str,
    ) -> np.ndarray:
        arr = np.asarray(x, dtype=float)
        if arr.ndim == 1:
            if arr.shape[0] != self.input_dim:
                raise ValueError(
                    f"{name} must have shape ({self.input_dim},) or "
                    f"(n_samples, {self.input_dim}), got {arr.shape}"
                )
            arr = arr.reshape(1, self.input_dim)
        elif arr.ndim == 2:
            if arr.shape[0] == 0:
                raise ValueError(f"{name} batch must contain at least one sample")
            if arr.shape[1] != self.input_dim:
                raise ValueError(
                    f"{name} must have shape (n_samples, {self.input_dim}), "
                    f"got {arr.shape}"
                )
        else:
            raise ValueError(
                f"{name} must have shape ({self.input_dim},) or "
                f"(n_samples, {self.input_dim}), got {arr.shape}"
            )
        return arr

    def _prepare_training_data(
        self,
        x: np.ndarray,
        y: np.ndarray,
        x_name: str,
        y_name: str,
    ) -> tuple[np.ndarray, np.ndarray]:
        x_row = self._normalize_features_batch(x, x_name)
        self.forward(x_row)
        y_internal = self._normalize_output_array(y, y_name, allow_labels=True)
        return x_row, y_internal.T.copy()

    def _dataset_loss(self, x_row: np.ndarray, y_row: np.ndarray) -> float:
        self.forward(x_row)
        pred_internal = self.layers[-1].last_output
        true_internal = self._normalize_output_array(
            y_row, "y_true", allow_labels=False
        )
        return float(self.loss.compute(pred_internal, true_internal))

    def fit(
        self,
        x_train: np.ndarray,
        y_train: np.ndarray,
        x_val: Optional[np.ndarray] = None,
        y_val: Optional[np.ndarray] = None,
        on_epoch_end: Optional[Callable[[int, float, Optional[float]], None]] = None,
    ) -> dict[str, list[float]]:
        """Train the network using vanilla SGD, mini-batch, or batch gradient descent."""
        if not self.layers:
            raise RuntimeError("Cannot fit before adding layers")
        if (x_val is None) != (y_val is None):
            raise ValueError("x_val and y_val must be provided together")

        epochs = self.config.epochs
        if (
            isinstance(epochs, bool)
            or not isinstance(epochs, (int, np.integer))
            or epochs < 0
        ):
            raise ValueError("epochs must be a non-negative integer")
        batch_size = self.config.batch_size
        if isinstance(batch_size, bool) or not isinstance(
            batch_size, (int, np.integer)
        ):
            raise ValueError("batch_size must be an integer")

        x_train_row, y_train_row = self._prepare_training_data(
            x_train, y_train, "x_train", "y_train"
        )
        n_samples = x_train_row.shape[0]
        effective_batch_size = (
            n_samples
            if batch_size <= 0 or batch_size >= n_samples
            else int(batch_size)
        )

        x_val_row: Optional[np.ndarray] = None
        y_val_row: Optional[np.ndarray] = None
        if x_val is not None and y_val is not None:
            x_val_row, y_val_row = self._prepare_training_data(
                x_val, y_val, "x_val", "y_val"
            )

        history: dict[str, list[float]] = {"loss": [], "val_loss": []}

        for epoch in range(1, int(epochs) + 1):
            permutation = self.rng.permutation(n_samples)
            for start in range(0, n_samples, effective_batch_size):
                batch_indices = permutation[start : start + effective_batch_size]
                x_batch = x_train_row[batch_indices]
                y_batch = y_train_row[batch_indices]

                for layer in self.layers:
                    layer.reset_gradients()
                predictions = self.forward(x_batch)
                self.backward(predictions, y_batch)
                self._update_layers()

            train_loss = self._dataset_loss(x_train_row, y_train_row)
            history["loss"].append(float(train_loss))

            val_loss: Optional[float] = None
            if x_val_row is not None and y_val_row is not None:
                val_loss = self._dataset_loss(x_val_row, y_val_row)
                history["val_loss"].append(float(val_loss))

            if on_epoch_end is not None:
                on_epoch_end(epoch, float(train_loss), val_loss)

            threshold = self.config.error_threshold
            if threshold is not None and train_loss <= threshold:
                break

        return history

    def evaluate(
        self,
        x_test: np.ndarray,
        y_test: np.ndarray,
        metrics: Optional[list[str]] = None,
    ) -> dict[str, float]:
        """Evaluate the trained network on test data without updating weights."""
        if not self.layers:
            raise RuntimeError("Cannot evaluate before adding layers")

        self.forward(x_test)
        last_layer = self.layers[-1]
        pred_internal = last_layer.last_output
        true_internal = self._normalize_output_array(
            y_test, "y_test", allow_labels=True
        )
        loss_value = float(self.loss.compute(pred_internal, true_internal))

        pred_flat = pred_internal.reshape(-1)
        true_flat = true_internal.reshape(-1)
        errors = pred_flat - true_flat
        mse = float(np.mean(errors**2))
        rmse = float(np.sqrt(mse))
        mae = float(np.mean(np.abs(errors)))
        ss_res = float(np.sum(errors**2))
        ss_tot = float(np.sum((true_flat - np.mean(true_flat)) ** 2))
        r2 = 0.0 if np.isclose(ss_tot, 0.0) else float(1.0 - ss_res / ss_tot)

        if last_layer.output_size == 1:
            accuracy = float(
                np.mean(
                    (pred_internal.reshape(-1) >= 0.5)
                    == (true_internal.reshape(-1) >= 0.5)
                )
            )
        else:
            predicted_classes = np.argmax(pred_internal, axis=0)
            true_classes = np.argmax(true_internal, axis=0)
            accuracy = float(np.mean(predicted_classes == true_classes))

        if metrics is None:
            requested_metrics = ["rmse", "mae", "r2", "accuracy"]
        elif isinstance(metrics, str):
            requested_metrics = [metrics]
        else:
            requested_metrics = list(metrics)

        results: dict[str, float] = {"loss": loss_value}
        for raw_name in requested_metrics:
            name = str(raw_name).strip().lower()
            if name == "loss":
                continue
            if name in ("mse", "mean_squared_error"):
                results[name] = mse
            elif name in ("rmse", "root_mean_squared_error"):
                results[name] = rmse
            elif name in ("mae", "mean_absolute_error"):
                results[name] = mae
            elif name in ("r2", "r2_score"):
                results[name] = r2
            elif name in ("accuracy", "acc"):
                results[name] = accuracy
            else:
                raise ValueError(f"Unknown evaluation metric: {raw_name!r}")
        return results

    def predict(self, x: np.ndarray) -> np.ndarray:
        """Run forward propagation on new input samples and return predictions."""
        return self.forward(x)

    def save(self, filepath: str) -> None:
        """Save network architecture, hyperparameters, and trained weights/biases to a file."""
        path = Path(filepath)
        path.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "format": "nn_framework.NeuralNetwork",
            "version": 1,
            "input_dim": self.input_dim,
            "config": self.config.to_dict(),
            "loss": self.loss.name,
            "layers": [layer.to_dict() for layer in self.layers],
        }
        with path.open("w", encoding="utf-8") as file_handle:
            json.dump(payload, file_handle, indent=2)

    @classmethod
    def load(cls, filepath: str) -> "NeuralNetwork":
        """Load a saved NeuralNetwork model from a file."""
        path = Path(filepath)
        with path.open("r", encoding="utf-8") as file_handle:
            data = json.load(file_handle)
        if not isinstance(data, dict):
            raise ValueError("Saved model file must contain a JSON object")
        missing = [key for key in ("input_dim", "config", "layers") if key not in data]
        if missing:
            raise ValueError(
                f"Saved model file is missing required keys: {missing}"
            )

        config_data = data["config"]
        if not isinstance(config_data, dict):
            raise ValueError("Saved model 'config' must be a JSON object")
        try:
            config = TrainingConfig.from_dict(config_data)
        except (TypeError, ValueError) as error:
            raise ValueError(f"Invalid saved training config: {error}") from error

        model = cls(input_dim=data["input_dim"], config=config)
        loss_name = data.get("loss")
        if loss_name is not None:
            if not isinstance(loss_name, str):
                raise ValueError("Saved model 'loss' must be a string")
            model.loss = get_loss(loss_name)
            model.config.loss = loss_name

        layers_data = data["layers"]
        if not isinstance(layers_data, list):
            raise ValueError("Saved model 'layers' must be a list")

        expected_input_size = model.input_dim
        for index, layer_data in enumerate(layers_data):
            if not isinstance(layer_data, dict):
                raise ValueError(
                    f"Saved layer at index {index} must be a JSON object"
                )
            try:
                layer = DenseLayer.from_dict(layer_data)
            except (KeyError, TypeError, ValueError) as error:
                raise ValueError(
                    f"Invalid saved layer at index {index}: {error}"
                ) from error
            if layer.input_size != expected_input_size:
                raise ValueError(
                    f"Layer {index} has input_size {layer.input_size}, "
                    f"expected {expected_input_size}"
                )
            model.layers.append(layer)
            expected_input_size = layer.output_size

        return model
