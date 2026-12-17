"""Model training, hyperparameter tuning, and baseline comparison (Member 3).

Trains the Part 1 from-scratch ``NeuralNetwork`` on the UCI Seoul Bike Sharing
Demand dataset, compares it against a pure-NumPy Linear Regression baseline on
RMSE, MAE, and R^2 (original bike-count scale), and persists:
    - ``saved_models/preprocessor.json``   (train-fitted scalers & schema)
    - ``saved_models/bike_demand_nn.json`` (best tuned NeuralNetwork weights)
    - ``saved_models/training_results.json`` (metrics, loss curves, test predictions)
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
import json
from pathlib import Path
from typing import Any, Optional, Sequence, Union

import numpy as np

from data.preprocessing import (
    DEFAULT_PREPROCESSOR_PATH,
    DEFAULT_RAW_DATA_PATH,
    DataPreprocessor,
    DatasetBundle,
    prepare_datasets,
)
from nn_framework import NeuralNetwork, TrainingConfig

PathLike = Union[str, Path]

DEFAULT_MODEL_PATH = Path("saved_models/bike_demand_nn.json")
DEFAULT_RESULTS_PATH = Path("saved_models/training_results.json")


def compute_regression_metrics(
    y_true: np.ndarray,
    y_pred: np.ndarray,
) -> dict[str, float]:
    """Compute RMSE, MAE, and R^2 on the original hourly bike-count scale."""
    true_flat = np.asarray(y_true, dtype=float).reshape(-1)
    pred_flat = np.asarray(y_pred, dtype=float).reshape(-1)
    if true_flat.shape != pred_flat.shape:
        raise ValueError(
            f"Shape mismatch in metrics: y_true={true_flat.shape}, y_pred={pred_flat.shape}"
        )

    errors = pred_flat - true_flat
    rmse = float(np.sqrt(np.mean(errors**2)))
    mae = float(np.mean(np.abs(errors)))

    ss_res = float(np.sum(errors**2))
    ss_tot = float(np.sum((true_flat - np.mean(true_flat)) ** 2))
    r2 = 0.0 if np.isclose(ss_tot, 0.0) else float(1.0 - (ss_res / ss_tot))

    return {"rmse": rmse, "mae": mae, "r2": r2}


class LinearRegressionBaseline:
    """Pure-NumPy Ordinary Least Squares (OLS) baseline using SVD least-squares.

    Uses ``np.linalg.lstsq`` so collinear one-hot columns alongside the intercept
    are handled with numerical stability without external ML libraries.
    """

    def __init__(self) -> None:
        self.weights: Optional[np.ndarray] = None
        self.bias: Optional[float] = None

    def fit(self, x_train: np.ndarray, y_train: np.ndarray) -> "LinearRegressionBaseline":
        """Fit linear parameters strictly on training features and raw targets."""
        x_arr = np.asarray(x_train, dtype=float)
        y_arr = np.asarray(y_train, dtype=float).reshape(-1, 1)

        ones = np.ones((x_arr.shape[0], 1), dtype=float)
        design_matrix = np.hstack([x_arr, ones])
        params, _, _, _ = np.linalg.lstsq(design_matrix, y_arr, rcond=None)

        self.weights = params[:-1, :]
        self.bias = float(params[-1, 0])
        return self

    def predict(
        self,
        x: np.ndarray,
        clip_non_negative: bool = True,
    ) -> np.ndarray:
        """Predict hourly bike rental demand in shape ``(n_samples, 1)``."""
        if self.weights is None or self.bias is None:
            raise RuntimeError("LinearRegressionBaseline must be fit before calling predict.")
        x_arr = np.asarray(x, dtype=float)
        if x_arr.ndim == 1:
            x_arr = x_arr.reshape(1, -1)
        preds = x_arr @ self.weights + self.bias
        if clip_non_negative:
            preds = np.maximum(0.0, preds)
        return preds

    def to_dict(self) -> dict[str, Any]:
        if self.weights is None or self.bias is None:
            raise RuntimeError("Cannot serialize an unfitted LinearRegressionBaseline.")
        return {
            "weights": self.weights.reshape(-1).tolist(),
            "bias": self.bias,
        }


@dataclass(frozen=True)
class NNExperimentConfig:
    """Architecture and training configuration for a single NN tuning candidate."""

    name: str
    hidden_layers: tuple[int, ...]
    activation: str
    weight_init: str
    learning_rate: float
    batch_size: int
    epochs: int
    error_threshold: Optional[float] = 1e-5
    random_seed: int = 42


DEFAULT_TUNING_GRID: tuple[NNExperimentConfig, ...] = (
    NNExperimentConfig(
        name="mlp_32_16_relu",
        hidden_layers=(32, 16),
        activation="relu",
        weight_init="he",
        learning_rate=0.05,
        batch_size=32,
        epochs=200,
        random_seed=42,
    ),
    NNExperimentConfig(
        name="mlp_64_32_relu",
        hidden_layers=(64, 32),
        activation="relu",
        weight_init="he",
        learning_rate=0.05,
        batch_size=32,
        epochs=250,
        random_seed=42,
    ),
    NNExperimentConfig(
        name="mlp_64_32_16_relu",
        hidden_layers=(64, 32, 16),
        activation="relu",
        weight_init="he",
        learning_rate=0.03,
        batch_size=32,
        epochs=250,
        random_seed=42,
    ),
    NNExperimentConfig(
        name="mlp_64_32_tanh",
        hidden_layers=(64, 32),
        activation="tanh",
        weight_init="xavier",
        learning_rate=0.05,
        batch_size=32,
        epochs=250,
        random_seed=42,
    ),
)


def build_neural_network(
    input_dim: int,
    spec: NNExperimentConfig,
) -> NeuralNetwork:
    """Construct a regression FFNN using the Part 1 ``nn_framework`` package."""
    config = TrainingConfig(
        learning_rate=spec.learning_rate,
        epochs=spec.epochs,
        batch_size=spec.batch_size,
        loss="mse",
        error_threshold=spec.error_threshold,
        random_seed=spec.random_seed,
    )
    model = NeuralNetwork(input_dim=input_dim, config=config)
    for units in spec.hidden_layers:
        model.add_layer(
            units=units,
            activation=spec.activation,
            weight_init=spec.weight_init,
            use_bias=True,
        )
    # Continuous demand regression output layer.
    model.add_layer(
        units=1,
        activation="linear",
        weight_init="xavier",
        use_bias=True,
    )
    return model


def is_neural_network_ready() -> bool:
    """Return True if Part 1 ``NeuralNetwork`` (Member 2) is implemented and runnable."""
    try:
        probe_cfg = TrainingConfig(learning_rate=0.01, epochs=1, batch_size=2, loss="mse", random_seed=0)
        probe = NeuralNetwork(input_dim=2, config=probe_cfg)
        probe.add_layer(units=2, activation="relu", weight_init="he")
        probe.add_layer(units=1, activation="linear", weight_init="xavier")
        if not getattr(probe, "layers", None):
            return False
        x_dummy = np.zeros((2, 2), dtype=float)
        y_dummy = np.zeros((2, 1), dtype=float)
        history = probe.fit(x_dummy, y_dummy)
        preds = probe.predict(x_dummy)
        return history is not None and preds is not None
    except Exception:
        return False


def _predict_raw_demand(
    model: NeuralNetwork,
    x: np.ndarray,
    preprocessor: DataPreprocessor,
) -> np.ndarray:
    """Run NN forward pass and inverse-transform predictions to non-negative bike counts."""
    y_pred_scaled = model.predict(x)
    y_pred_scaled = np.asarray(y_pred_scaled, dtype=float).reshape(len(x), 1)
    return preprocessor.inverse_transform_target(y_pred_scaled, clip_non_negative=True)


def _normalize_history(history: Any) -> dict[str, list[float]]:
    """Standardize the training history dictionary returned by ``NeuralNetwork.fit``."""
    if not isinstance(history, dict):
        return {"train_loss": [], "val_loss": []}

    train_keys = ("train_loss", "loss", "training_loss")
    val_keys = ("val_loss", "validation_loss")

    train_loss: list[float] = []
    for key in train_keys:
        if key in history and history[key] is not None:
            train_loss = [float(v) for v in history[key]]
            break

    val_loss: list[float] = []
    for key in val_keys:
        if key in history and history[key] is not None:
            val_loss = [float(v) for v in history[key]]
            break

    return {"train_loss": train_loss, "val_loss": val_loss}


def train_and_tune_nn(
    bundle: DatasetBundle,
    candidates: Sequence[NNExperimentConfig] = DEFAULT_TUNING_GRID,
    verbose: bool = True,
) -> dict[str, Any]:
    """Train all candidate NN architectures and select the best by validation RMSE."""
    leaderboard: list[dict[str, Any]] = []
    best_model: Optional[NeuralNetwork] = None
    best_spec: Optional[NNExperimentConfig] = None
    best_history: dict[str, list[float]] = {"train_loss": [], "val_loss": []}
    best_val_rmse = float("inf")

    for idx, spec in enumerate(candidates, start=1):
        if verbose:
            print(
                f"  [{idx}/{len(candidates)}] Training {spec.name} "
                f"(layers={spec.hidden_layers}, act={spec.activation}, "
                f"lr={spec.learning_rate}, bs={spec.batch_size}, epochs={spec.epochs})..."
            )
        model = build_neural_network(bundle.input_dim, spec)
        raw_history = model.fit(
            bundle.X_train,
            bundle.y_train,
            x_val=bundle.X_val,
            y_val=bundle.y_val,
        )
        history = _normalize_history(raw_history)

        train_preds = _predict_raw_demand(model, bundle.X_train, bundle.preprocessor)
        val_preds = _predict_raw_demand(model, bundle.X_val, bundle.preprocessor)
        train_metrics = compute_regression_metrics(bundle.y_train_raw, train_preds)
        val_metrics = compute_regression_metrics(bundle.y_val_raw, val_preds)

        entry = {
            "config": asdict(spec),
            "train_metrics": train_metrics,
            "val_metrics": val_metrics,
            "epochs_completed": len(history["train_loss"]) or spec.epochs,
        }
        leaderboard.append(entry)

        if verbose:
            print(
                f"      -> Val RMSE: {val_metrics['rmse']:.2f} | "
                f"Val MAE: {val_metrics['mae']:.2f} | Val R^2: {val_metrics['r2']:.4f}"
            )

        if val_metrics["rmse"] < best_val_rmse:
            best_val_rmse = val_metrics["rmse"]
            best_model = model
            best_spec = spec
            best_history = history

    if best_model is None or best_spec is None:
        raise RuntimeError("Hyperparameter tuning produced no valid NeuralNetwork model.")

    # Sort leaderboard from best to worst validation RMSE for clean reporting.
    leaderboard.sort(key=lambda item: item["val_metrics"]["rmse"])

    train_preds_best = _predict_raw_demand(best_model, bundle.X_train, bundle.preprocessor)
    val_preds_best = _predict_raw_demand(best_model, bundle.X_val, bundle.preprocessor)
    test_preds_best = _predict_raw_demand(best_model, bundle.X_test, bundle.preprocessor)

    return {
        "best_model": best_model,
        "best_config": asdict(best_spec),
        "history": best_history,
        "leaderboard": leaderboard,
        "train_metrics": compute_regression_metrics(bundle.y_train_raw, train_preds_best),
        "val_metrics": compute_regression_metrics(bundle.y_val_raw, val_preds_best),
        "test_metrics": compute_regression_metrics(bundle.y_test_raw, test_preds_best),
        "test_predictions": test_preds_best.reshape(-1),
    }


def _compute_improvement(
    baseline_metrics: dict[str, float],
    nn_metrics: dict[str, float],
) -> dict[str, float]:
    """Compute percentage error reduction and R^2 gain of NN over Linear Regression."""
    rmse_reduction_pct = (
        (baseline_metrics["rmse"] - nn_metrics["rmse"]) / baseline_metrics["rmse"] * 100.0
        if baseline_metrics["rmse"] > 0
        else 0.0
    )
    mae_reduction_pct = (
        (baseline_metrics["mae"] - nn_metrics["mae"]) / baseline_metrics["mae"] * 100.0
        if baseline_metrics["mae"] > 0
        else 0.0
    )
    r2_gain = nn_metrics["r2"] - baseline_metrics["r2"]
    return {
        "rmse_reduction_pct": float(rmse_reduction_pct),
        "mae_reduction_pct": float(mae_reduction_pct),
        "r2_gain": float(r2_gain),
    }


def run_training_pipeline(
    raw_data_path: PathLike = DEFAULT_RAW_DATA_PATH,
    preprocessor_path: PathLike = DEFAULT_PREPROCESSOR_PATH,
    model_path: PathLike = DEFAULT_MODEL_PATH,
    results_path: PathLike = DEFAULT_RESULTS_PATH,
    candidates: Sequence[NNExperimentConfig] = DEFAULT_TUNING_GRID,
    random_seed: int = 42,
    verbose: bool = True,
) -> dict[str, Any]:
    """Execute Member 3's end-to-end preprocessing, baseline, and NN training workflow.

    Args:
        raw_data_path: Path to ``SeoulBikeData.csv``.
        preprocessor_path: Output JSON path for fitted feature/target scalers.
        model_path: Output JSON path for the best trained ``NeuralNetwork``.
        results_path: Output JSON path for metrics, loss curves, and predictions.
        candidates: Hyperparameter configurations to evaluate during NN tuning.
        random_seed: Seed for whole-day seasonal train/val/test splitting.
        verbose: Print structured progress and comparison tables.

    Returns:
        Dictionary matching the saved ``training_results.json`` payload.
    """
    if verbose:
        print("=" * 72)
        print("Member 3 — Data Pipeline, Linear Baseline & NN Demand Forecaster")
        print("=" * 72)

    bundle = prepare_datasets(
        filepath=raw_data_path,
        random_seed=random_seed,
        save_preprocessor_path=preprocessor_path,
    )
    split_summary = bundle.split_summary()

    if verbose:
        print(f"Dataset loaded: {raw_data_path} ({bundle.input_dim} engineered features)")
        for split_name, info in split_summary.items():
            print(
                f"  - {split_name.upper():5s}: {info['rows']:4d} rows "
                f"({info['days']:3d} intact days) | seasons={info['days_by_season']}"
            )
        print(f"Saved fitted preprocessor -> {preprocessor_path}\n")

    # ------------------------------------------------------------------
    # 1. Linear Regression Baseline (Pure NumPy OLS)
    # ------------------------------------------------------------------
    baseline = LinearRegressionBaseline().fit(bundle.X_train, bundle.y_train_raw)
    lr_train_metrics = compute_regression_metrics(
        bundle.y_train_raw, baseline.predict(bundle.X_train)
    )
    lr_val_metrics = compute_regression_metrics(
        bundle.y_val_raw, baseline.predict(bundle.X_val)
    )
    lr_test_preds = baseline.predict(bundle.X_test)
    lr_test_metrics = compute_regression_metrics(bundle.y_test_raw, lr_test_preds)

    if verbose:
        print("Linear Regression Baseline (Original Bike-Count Scale):")
        print(
            f"  Train -> RMSE: {lr_train_metrics['rmse']:7.2f} | "
            f"MAE: {lr_train_metrics['mae']:6.2f} | R^2: {lr_train_metrics['r2']:.4f}"
        )
        print(
            f"  Val   -> RMSE: {lr_val_metrics['rmse']:7.2f} | "
            f"MAE: {lr_val_metrics['mae']:6.2f} | R^2: {lr_val_metrics['r2']:.4f}"
        )
        print(
            f"  Test  -> RMSE: {lr_test_metrics['rmse']:7.2f} | "
            f"MAE: {lr_test_metrics['mae']:6.2f} | R^2: {lr_test_metrics['r2']:.4f}\n"
        )

    # ------------------------------------------------------------------
    # 2. From-Scratch Neural Network Training & Tuning
    # ------------------------------------------------------------------
    nn_section: dict[str, Any]
    comparison_section: Optional[dict[str, Any]] = None

    if is_neural_network_ready():
        if verbose:
            print("Tuning From-Scratch NeuralNetwork (Part 1 nn_framework):")
        nn_outcome = train_and_tune_nn(bundle, candidates=candidates, verbose=verbose)

        best_model: NeuralNetwork = nn_outcome["best_model"]
        model_out = Path(model_path)
        model_out.parent.mkdir(parents=True, exist_ok=True)
        best_model.save(str(model_out))

        nn_test_metrics = nn_outcome["test_metrics"]
        comparison_section = _compute_improvement(lr_test_metrics, nn_test_metrics)

        nn_section = {
            "status": "trained",
            "model_path": str(model_out),
            "best_config": nn_outcome["best_config"],
            "history": nn_outcome["history"],
            "leaderboard": nn_outcome["leaderboard"],
            "train_metrics": nn_outcome["train_metrics"],
            "val_metrics": nn_outcome["val_metrics"],
            "test_metrics": nn_test_metrics,
            "test_predictions": nn_outcome["test_predictions"].tolist(),
        }

        if verbose:
            print("\n" + "-" * 72)
            print("Held-Out Test Set Comparison (Original Bike-Count Scale)")
            print("-" * 72)
            print(f"{'Model':<26} {'RMSE':>10} {'MAE':>10} {'R^2':>10}")
            print(
                f"{'Linear Regression':<26} "
                f"{lr_test_metrics['rmse']:>10.2f} "
                f"{lr_test_metrics['mae']:>10.2f} "
                f"{lr_test_metrics['r2']:>10.4f}"
            )
            print(
                f"{'From-Scratch NN (Best)':<26} "
                f"{nn_test_metrics['rmse']:>10.2f} "
                f"{nn_test_metrics['mae']:>10.2f} "
                f"{nn_test_metrics['r2']:>10.4f}"
            )
            print(
                f"\nNN Improvement vs. Linear Baseline: "
                f"RMSE {comparison_section['rmse_reduction_pct']:+.2f}% | "
                f"MAE {comparison_section['mae_reduction_pct']:+.2f}% | "
                f"R^2 {comparison_section['r2_gain']:+.4f}"
            )
            print(f"Saved best trained NN model -> {model_out}")
    else:
        nn_section = {
            "status": "pending_nn_framework_network_implementation",
            "model_path": str(model_path),
            "message": (
                "nn_framework.NeuralNetwork (Member 2) is currently stubbed. "
                "Re-run `python -m hybrid_system.train_model` once network.py is "
                "implemented to train, tune, and save the NN model."
            ),
            "best_config": None,
            "history": {"train_loss": [], "val_loss": []},
            "leaderboard": [],
            "train_metrics": None,
            "val_metrics": None,
            "test_metrics": None,
            "test_predictions": [],
        }
        if verbose:
            print(
                "[INFO] nn_framework.NeuralNetwork (Member 2) is not implemented yet.\n"
                "       Preprocessing and Linear Regression baseline completed cleanly.\n"
                "       Re-run `python -m hybrid_system.train_model` once network.py is ready."
            )

    # ------------------------------------------------------------------
    # 3. Persist Structured Results for Member 4 & Member 5
    # ------------------------------------------------------------------
    results_payload: dict[str, Any] = {
        "random_seed": random_seed,
        "feature_names": list(bundle.feature_names),
        "preprocessor_path": str(preprocessor_path),
        "dataset_summary": split_summary,
        "linear_baseline": {
            "train_metrics": lr_train_metrics,
            "val_metrics": lr_val_metrics,
            "test_metrics": lr_test_metrics,
            "parameters": baseline.to_dict(),
            "test_predictions": lr_test_preds.reshape(-1).tolist(),
        },
        "neural_network": nn_section,
        "comparison": comparison_section,
        "test_ground_truth": {
            "dates": bundle.test_metadata["date"].tolist(),
            "hours": bundle.test_metadata["hour"].tolist(),
            "seasons": bundle.test_metadata["season"].tolist(),
            "is_functioning_day": bundle.test_metadata["is_functioning_day"].tolist(),
            "actual_demand": bundle.y_test_raw.reshape(-1).tolist(),
        },
    }

    results_out = Path(results_path)
    results_out.parent.mkdir(parents=True, exist_ok=True)
    with results_out.open("w", encoding="utf-8") as fh:
        json.dump(results_payload, fh, indent=2)

    if verbose:
        print(f"Saved training & baseline results -> {results_out}")
        print("=" * 72)

    return results_payload


if __name__ == "__main__":
    run_training_pipeline()
