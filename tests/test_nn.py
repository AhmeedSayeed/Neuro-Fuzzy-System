"""Automated sanity, convergence, and persistence tests for the neural network."""

import json
from pathlib import Path

import numpy as np
import pytest

from nn_framework import NeuralNetwork, TrainingConfig


class TestXNORConvergence:
    """Verify backpropagation learns the non-linearly separable XNOR function."""

    def test_xnor_convergence(self) -> None:
        x = np.array(
            [
                [0.0, 0.0],
                [0.0, 1.0],
                [1.0, 0.0],
                [1.0, 1.0],
            ],
            dtype=float,
        )
        y = np.array(
            [[1.0], [0.0], [0.0], [1.0]],
            dtype=float,
        )

        config = TrainingConfig(
            learning_rate=1.0,
            epochs=2000,
            batch_size=4,
            loss="mse",
            random_seed=42,
        )
        model = NeuralNetwork(input_dim=2, config=config)
        model.add_layer(4, activation="sigmoid", weight_init="xavier")
        model.add_layer(1, activation="sigmoid", weight_init="xavier")

        history = model.fit(x, y)

        assert len(history["loss"]) == config.epochs
        assert history["loss"][-1] < 0.05
        assert all(np.isfinite(history["loss"]))

        predictions = model.predict(x).reshape(-1)
        predicted_classes = predictions >= 0.5
        expected_classes = y.reshape(-1) == 1.0
        assert np.array_equal(predicted_classes, expected_classes)
        assert np.all(predictions[expected_classes] > 0.8)
        assert np.all(predictions[~expected_classes] < 0.2)


class TestRegressionSanity:
    """Verify the network can fit a simple continuous regression problem."""

    def test_regression_sanity(self) -> None:
        rng = np.random.default_rng(0)
        x = rng.uniform(-1.0, 1.0, size=(64, 2))
        y = 2.0 * x[:, :1] - 3.0 * x[:, 1:] + 0.5

        config = TrainingConfig(
            learning_rate=0.1,
            epochs=150,
            batch_size=16,
            loss="mse",
            random_seed=1,
        )
        model = NeuralNetwork(input_dim=2, config=config)
        model.add_layer(8, activation="tanh", weight_init="xavier")
        model.add_layer(1, activation="linear", weight_init="xavier")

        history = model.fit(
            x,
            y,
            x_val=x[:16],
            y_val=y[:16],
        )

        assert len(history["loss"]) == config.epochs
        assert len(history["val_loss"]) == config.epochs
        assert history["loss"][-1] < history["loss"][0]

        prediction = model.predict(x)
        assert prediction.shape == (64, 1)

        metrics = model.evaluate(x, y)
        assert metrics["loss"] < 0.05
        assert metrics["rmse"] < 0.2
        assert metrics["mae"] < 0.2
        assert metrics["r2"] > 0.95


class TestForwardBackwardAndModes:
    """Validate propagation shapes, callbacks, and training batch modes."""

    def test_forward_shapes_and_gradients(self) -> None:
        model = NeuralNetwork(
            input_dim=2,
            config=TrainingConfig(loss="mse", random_seed=7),
        )
        model.add_layer(3, activation="tanh", weight_init="xavier")
        model.add_layer(1, activation="linear", weight_init="xavier")

        single = model.forward(np.array([1.0, 2.0]))
        assert single.shape == (1,)

        batch = np.array([[1.0, 2.0], [3.0, 4.0], [5.0, 6.0]])
        batch_output = model.forward(batch)
        assert batch_output.shape == (3, 1)

        weights_before = [layer.weights.copy() for layer in model.layers]
        model.backward(batch_output, np.array([[0.5], [1.5], [2.5]]))

        assert all(np.all(np.isfinite(layer.dW)) for layer in model.layers)
        assert np.any(np.abs(model.layers[0].dW) > 0.0)
        for before, layer in zip(weights_before, model.layers):
            assert np.allclose(before, layer.weights)

    @pytest.mark.parametrize("batch_size", [1, 8, 0, 100])
    def test_training_batch_modes(self, batch_size: int) -> None:
        rng = np.random.default_rng(5)
        x = rng.normal(size=(24, 2))
        y = (x[:, :1] - 0.5 * x[:, 1:] + 0.25)

        model = NeuralNetwork(
            input_dim=2,
            config=TrainingConfig(
                learning_rate=0.05,
                epochs=3,
                batch_size=batch_size,
                loss="mse",
                random_seed=2,
            ),
        )
        model.add_layer(4, activation="tanh", weight_init="xavier")
        model.add_layer(1, activation="linear", weight_init="xavier")

        history = model.fit(x, y)
        assert len(history["loss"]) == 3
        assert all(np.isfinite(history["loss"]))
        assert history["val_loss"] == []

    def test_callback_and_validation_history(self) -> None:
        rng = np.random.default_rng(3)
        x = rng.normal(size=(16, 2))
        y = (x[:, :1] + x[:, 1:] + 0.1)

        callback_calls: list[tuple[int, float, float | None]] = []
        model = NeuralNetwork(
            input_dim=2,
            config=TrainingConfig(
                learning_rate=0.05,
                epochs=4,
                batch_size=8,
                loss="mse",
                random_seed=4,
            ),
        )
        model.add_layer(3, activation="tanh", weight_init="xavier")
        model.add_layer(1, activation="linear", weight_init="xavier")

        history = model.fit(
            x,
            y,
            x_val=x[:8],
            y_val=y[:8],
            on_epoch_end=lambda epoch, train_loss, val_loss: callback_calls.append(
                (epoch, train_loss, val_loss)
            ),
        )

        assert len(callback_calls) == 4
        assert [entry[0] for entry in callback_calls] == [1, 2, 3, 4]
        assert all(isinstance(entry[1], float) for entry in callback_calls)
        assert all(entry[2] is not None for entry in callback_calls)
        assert len(history["val_loss"]) == 4

    def test_early_stopping_with_error_threshold(self) -> None:
        x = np.array([[1.0], [2.0], [3.0], [4.0]])
        y = x * 2.0

        calls: list[tuple[int, float, float | None]] = []
        model = NeuralNetwork(
            input_dim=1,
            config=TrainingConfig(
                learning_rate=0.05,
                epochs=50,
                batch_size=0,
                loss="mse",
                error_threshold=1e9,
                random_seed=0,
            ),
        )
        model.add_layer(1, activation="linear")

        history = model.fit(
            x,
            y,
            on_epoch_end=lambda epoch, train_loss, val_loss: calls.append(
                (epoch, train_loss, val_loss)
            ),
        )

        assert len(history["loss"]) == 1
        assert len(calls) == 1
        assert calls[0][0] == 1
        assert calls[0][2] is None


class TestEvaluation:
    """Verify loss and metric calculations on known predictions/targets."""

    def test_regression_metrics(self) -> None:
        model = NeuralNetwork(
            input_dim=1,
            config=TrainingConfig(loss="mse"),
        )
        model.add_layer(1, activation="linear", use_bias=False)
        model.layers[0].weights = np.array([[1.0]])

        x = np.array([[1.0], [2.0], [3.0]])
        y = np.array([[2.0], [4.0], [6.0]])

        metrics = model.evaluate(x, y, metrics=["loss", "mse", "rmse", "mae", "r2"])

        assert metrics["loss"] == pytest.approx(14.0 / 3.0)
        assert metrics["mse"] == pytest.approx(14.0 / 3.0)
        assert metrics["rmse"] == pytest.approx(np.sqrt(14.0 / 3.0))
        assert metrics["mae"] == pytest.approx(2.0)
        assert metrics["r2"] == pytest.approx(-0.75)

        with pytest.raises(ValueError):
            model.evaluate(x, y, metrics=["not_a_metric"])

    def test_classification_accuracy(self) -> None:
        model = NeuralNetwork(
            input_dim=1,
            config=TrainingConfig(loss="bce"),
        )
        model.add_layer(1, activation="sigmoid", use_bias=False)
        model.layers[0].weights = np.array([[1.0]])

        x = np.array([[-3.0], [-1.0], [1.0], [3.0]])
        y = np.array([[0.0], [0.0], [1.0], [1.0]])

        metrics = model.evaluate(x, y)
        assert metrics["accuracy"] == 1.0

        single_metrics = model.evaluate(x[3], y[3])
        assert single_metrics["accuracy"] == 1.0


class TestPersistence:
    """Verify models can be saved and restored without changing behavior."""

    def test_save_load_equivalence(self, tmp_path: Path) -> None:
        rng = np.random.default_rng(9)
        x = rng.normal(size=(32, 2))
        y = (0.5 * x[:, :1] - x[:, 1:] + 1.0)

        config = TrainingConfig(
            learning_rate=0.05,
            epochs=5,
            batch_size=8,
            loss="mse",
            random_seed=6,
        )
        model = NeuralNetwork(input_dim=2, config=config)
        model.add_layer(5, activation="tanh", weight_init="xavier")
        model.add_layer(1, activation="linear", weight_init="xavier")
        model.fit(x, y)

        model_path = tmp_path / "nested" / "model.json"
        model.save(str(model_path))

        saved = json.loads(model_path.read_text(encoding="utf-8"))
        assert saved["input_dim"] == 2
        assert len(saved["layers"]) == 2
        assert saved["loss"] == "mse"

        loaded = NeuralNetwork.load(str(model_path))
        assert loaded.input_dim == model.input_dim
        assert loaded.config.to_dict() == model.config.to_dict()
        assert loaded.loss.name == model.loss.name
        assert len(loaded.layers) == len(model.layers)

        for original, restored in zip(model.layers, loaded.layers):
            assert restored.input_size == original.input_size
            assert restored.output_size == original.output_size
            assert restored.activation.name == original.activation.name
            assert restored.weight_init == original.weight_init
            assert restored.use_bias == original.use_bias
            assert np.allclose(restored.weights, original.weights)
            if original.biases is not None:
                assert restored.biases is not None
                assert np.allclose(restored.biases, original.biases)

        assert np.allclose(loaded.predict(x), model.predict(x))
        loaded_metrics = loaded.evaluate(x, y)
        model_metrics = model.evaluate(x, y)
        assert loaded_metrics == pytest.approx(model_metrics)

    def test_load_rejects_malformed_files(self, tmp_path: Path) -> None:
        bad_json = tmp_path / "bad.json"
        bad_json.write_text("{not valid json", encoding="utf-8")
        with pytest.raises(ValueError):
            NeuralNetwork.load(str(bad_json))

        missing_keys = tmp_path / "missing.json"
        missing_keys.write_text(json.dumps({"input_dim": 2}), encoding="utf-8")
        with pytest.raises(ValueError):
            NeuralNetwork.load(str(missing_keys))


class TestInputValidation:
    """Verify invalid architecture and input shapes fail clearly."""

    def test_invalid_inputs_raise(self) -> None:
        with pytest.raises(ValueError):
            NeuralNetwork(input_dim=0)

        model = NeuralNetwork(input_dim=2)
        with pytest.raises(RuntimeError):
            model.forward(np.zeros(2))
        with pytest.raises(RuntimeError):
            model.backward(np.zeros(1), np.zeros(1))

        model.add_layer(1, activation="linear")
        with pytest.raises(ValueError):
            model.add_layer(0)

        with pytest.raises(ValueError):
            model.forward(np.zeros((4, 3)))

        model.forward(np.zeros((2, 2)))
        with pytest.raises(ValueError):
            model.backward(np.zeros((2, 1)), np.zeros((2, 2)))
