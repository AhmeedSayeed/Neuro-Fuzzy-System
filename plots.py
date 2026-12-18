"""Visualization utilities for the Neuro-Fuzzy Fleet Rebalancing report (Member 5).

Architectural pillar consuming saved JSON artifacts produced by Member 3 and Member 4:
    - ``saved_models/training_results.json`` -> loss curves, actual vs. predicted,
      and NN vs. Linear Regression comparison charts.
    - ``FleetRebalancingFIS``               -> fuzzy membership function plots.
    - ``outputs/simulation_results.json``   -> policy trade-off comparison chart
      (Unmet Demand / Lost Rides vs. Total Truck Dispatches).
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Mapping, Optional, Union

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from hybrid_system.fuzzy_system import FleetRebalancingFIS
from hybrid_system.simulation import DEFAULT_SIMULATION_RESULTS_PATH, SimulationMetrics
from hybrid_system.train_model import DEFAULT_RESULTS_PATH

PathLike = Union[str, Path]

DEFAULT_OUTPUT_DIR = Path("outputs")

_PALETTE = {
    "nn": "#1f77b4",
    "linear": "#ff7f0e",
    "actual": "#2ca02c",
    "train": "#1f77b4",
    "val": "#d62728",
    "no_rebalancing": "#7f7f7f",
    "fixed_threshold": "#ff7f0e",
    "neuro_fuzzy": "#1f77b4",
}

_POLICY_LABELS = {
    "no_rebalancing": "No Rebalancing",
    "fixed_threshold": "Fixed Threshold",
    "neuro_fuzzy": "Neuro-Fuzzy\n(NN -> FIS)",
}


def _load_json(filepath: PathLike) -> dict[str, Any]:
    path = Path(filepath)
    if not path.exists():
        raise FileNotFoundError(f"Required artifact not found: {path}")
    with path.open("r", encoding="utf-8") as fh:
        return json.load(fh)


def _save_figure(fig: plt.Figure, output_path: PathLike, dpi: int = 150) -> Path:
    path = Path(output_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=dpi, bbox_inches="tight")
    plt.close(fig)
    return path


def _apply_clean_style(ax: plt.Axes) -> None:
    ax.grid(True, linestyle="--", linewidth=0.6, alpha=0.5)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)


def plot_training_curves(
    results_path: PathLike = DEFAULT_RESULTS_PATH,
    output_path: PathLike = DEFAULT_OUTPUT_DIR / "training_loss_curves.png",
) -> Path:
    """Plot training vs. validation MSE loss curves across epochs from ``training_results.json``."""
    data = _load_json(results_path)
    history = data["neural_network"]["history"]
    train_loss = history.get("train_loss", [])
    val_loss = history.get("val_loss", [])

    if not train_loss:
        raise ValueError("No training loss history found in training_results.json.")

    epochs = np.arange(1, len(train_loss) + 1)

    fig, ax = plt.subplots(figsize=(8.5, 5.0))
    ax.plot(epochs, train_loss, label="Train MSE Loss", color=_PALETTE["train"], linewidth=2.0)

    if val_loss:
        ax.plot(epochs, val_loss, label="Validation MSE Loss", color=_PALETTE["val"], linewidth=2.0)
        best_idx = int(np.argmin(val_loss))
        best_epoch = int(epochs[best_idx])
        best_val = float(val_loss[best_idx])
        ax.scatter([best_epoch], [best_val], color=_PALETTE["val"], zorder=5, s=45)
        ax.annotate(
            f"Best Val: {best_val:.4f} (ep {best_epoch})",
            xy=(best_epoch, best_val),
            xytext=(10, 12),
            textcoords="offset points",
            fontsize=9,
            arrowprops={"arrowstyle": "->", "color": "#444444", "lw": 0.9},
        )

    ax.set_title("Part 1 Neural Network Training & Validation Loss", fontsize=13, fontweight="bold")
    ax.set_xlabel("Epoch", fontsize=11)
    ax.set_ylabel("Mean Squared Error (MSE, scaled target)", fontsize=11)
    ax.legend(frameon=True, fontsize=10)
    _apply_clean_style(ax)
    fig.tight_layout()

    return _save_figure(fig, output_path)


def plot_actual_vs_predicted(
    results_path: PathLike = DEFAULT_RESULTS_PATH,
    output_path: PathLike = DEFAULT_OUTPUT_DIR / "actual_vs_predicted.png",
    num_days: int = 7,
) -> Path:
    """Plot actual vs. NN and Linear Regression predicted hourly demand over sample test days."""
    if num_days <= 0:
        raise ValueError(f"num_days must be positive, got {num_days}")

    data = _load_json(results_path)
    gt = data["test_ground_truth"]
    actual = np.asarray(gt["actual_demand"], dtype=float)
    dates = gt.get("dates", [])
    nn_pred = np.asarray(data["neural_network"]["test_predictions"], dtype=float)
    lin_pred = np.asarray(data["linear_baseline"]["test_predictions"], dtype=float)

    n_hours = min(len(actual), num_days * 24)
    hours_idx = np.arange(n_hours)

    fig, ax = plt.subplots(figsize=(12.0, 5.0))
    ax.plot(
        hours_idx,
        actual[:n_hours],
        label="Actual Demand",
        color=_PALETTE["actual"],
        linewidth=2.0,
    )
    ax.plot(
        hours_idx,
        nn_pred[:n_hours],
        label="Neural Network (Part 1)",
        color=_PALETTE["nn"],
        linewidth=1.8,
        linestyle="-",
        alpha=0.9,
    )
    ax.plot(
        hours_idx,
        lin_pred[:n_hours],
        label="Linear Regression Baseline",
        color=_PALETTE["linear"],
        linewidth=1.4,
        linestyle="--",
        alpha=0.85,
    )

    day_ticks = list(range(0, n_hours, 24))
    if dates and len(dates) >= n_hours:
        day_labels = [dates[idx] for idx in day_ticks]
    else:
        day_labels = [f"Day {i + 1}" for i in range(len(day_ticks))]

    ax.set_xticks(day_ticks)
    ax.set_xticklabels(day_labels, rotation=20, ha="right", fontsize=9)
    ax.set_title(
        f"Hourly Bike Demand Forecast: Actual vs. Predicted (First {max(1, n_hours // 24)} Test Days)",
        fontsize=13,
        fontweight="bold",
    )
    ax.set_xlabel("Test Date (24-hour intervals)", fontsize=11)
    ax.set_ylabel("Rented Bike Count (bikes/hr)", fontsize=11)
    ax.legend(frameon=True, fontsize=10, loc="upper right")
    _apply_clean_style(ax)
    fig.tight_layout()

    return _save_figure(fig, output_path)


def plot_baseline_comparison(
    results_path: PathLike = DEFAULT_RESULTS_PATH,
    output_path: PathLike = DEFAULT_OUTPUT_DIR / "baseline_comparison.png",
) -> Path:
    """Plot side-by-side RMSE, MAE, and R^2 bar charts comparing Linear Baseline vs. NN."""
    data = _load_json(results_path)
    lin_metrics = data["linear_baseline"]["test_metrics"]
    nn_metrics = data["neural_network"]["test_metrics"]

    metric_specs = [
        ("rmse", "Test RMSE (bikes/hr)", "Lower is better", "{:.1f}"),
        ("mae", "Test MAE (bikes/hr)", "Lower is better", "{:.1f}"),
        ("r2", "Test R² Score", "Higher is better", "{:.3f}"),
    ]

    fig, axes = plt.subplots(1, 3, figsize=(12.5, 4.5))
    models = ["Linear Baseline", "Neural Network"]
    colors = [_PALETTE["linear"], _PALETTE["nn"]]

    for ax, (key, title, subtitle, fmt) in zip(axes, metric_specs):
        values = [float(lin_metrics[key]), float(nn_metrics[key])]
        bars = ax.bar(models, values, color=colors, width=0.52, edgecolor="#333333", linewidth=0.7)
        y_max = max(values) if max(values) > 0 else 1.0
        ax.set_ylim(0, y_max * 1.18)

        for bar, val in zip(bars, values):
            ax.text(
                bar.get_x() + bar.get_width() / 2.0,
                val + y_max * 0.03,
                fmt.format(val),
                ha="center",
                va="bottom",
                fontsize=10,
                fontweight="bold",
            )

        ax.set_title(f"{title}\n({subtitle})", fontsize=11, fontweight="bold")
        _apply_clean_style(ax)
        ax.grid(axis="x", visible=False)

    fig.suptitle(
        "Test Set Performance: Linear Regression Baseline vs. Part 1 Neural Network",
        fontsize=13,
        fontweight="bold",
        y=1.02,
    )
    fig.tight_layout()

    return _save_figure(fig, output_path)


def plot_fuzzy_memberships(
    fis: FleetRebalancingFIS,
    output_dir: PathLike = DEFAULT_OUTPUT_DIR,
) -> list[Path]:
    """Render membership functions for all fuzzy antecedents and the priority consequent."""
    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    variables = [
        (
            fis.predicted_demand,
            "Predicted City-Wide Demand (bikes/hr)",
            "Antecedent 1: Predicted Demand Membership Functions",
            out_dir / "fuzzy_mf_predicted_demand.png",
        ),
        (
            fis.inventory_ratio,
            "Station Inventory Ratio (%)",
            "Antecedent 2: Inventory Ratio Membership Functions",
            out_dir / "fuzzy_mf_inventory_ratio.png",
        ),
        (
            fis.time_urgency,
            "Time-of-Day Urgency Score (0–10)",
            "Antecedent 3: Time Urgency Membership Functions",
            out_dir / "fuzzy_mf_time_urgency.png",
        ),
        (
            fis.rebalancing_priority,
            "Rebalancing Priority Index (0–100)",
            "Consequent: Rebalancing Priority Membership Functions",
            out_dir / "fuzzy_mf_rebalancing_priority.png",
        ),
    ]

    saved_paths: list[Path] = []
    for var, xlabel, title, filepath in variables:
        fig, ax = plt.subplots(figsize=(8.0, 4.2))
        universe = var.universe
        for term_name, term in var.terms.items():
            label = term_name.replace("_", " ").title()
            ax.plot(universe, term.mf, linewidth=2.0, label=label)
            ax.fill_between(universe, 0.0, term.mf, alpha=0.12)

        ax.set_title(title, fontsize=12, fontweight="bold")
        ax.set_xlabel(xlabel, fontsize=10.5)
        ax.set_ylabel("Membership Degree (μ)", fontsize=10.5)
        ax.set_ylim(-0.03, 1.08)
        ax.set_xlim(float(universe[0]), float(universe[-1]))
        ax.legend(frameon=True, fontsize=9.5, loc="best")
        _apply_clean_style(ax)
        fig.tight_layout()
        saved_paths.append(_save_figure(fig, filepath))

    return saved_paths


def _coerce_simulation_metrics(
    simulation_metrics: Mapping[str, SimulationMetrics] | PathLike,
) -> dict[str, dict[str, Any]]:
    if isinstance(simulation_metrics, (str, Path)):
        raw = _load_json(simulation_metrics)
        return {k: dict(v) for k, v in raw.items()}

    coerced: dict[str, dict[str, Any]] = {}
    for name, metrics in simulation_metrics.items():
        coerced[name] = metrics.to_dict() if hasattr(metrics, "to_dict") else dict(metrics)
    return coerced


def plot_simulation_comparison(
    simulation_metrics: Mapping[str, SimulationMetrics] | PathLike = DEFAULT_SIMULATION_RESULTS_PATH,
    output_path: PathLike = DEFAULT_OUTPUT_DIR / "simulation_comparison.png",
) -> Path:
    """Plot Unmet Demand (Lost Rides) vs. Total Truck Dispatches across all three policies."""
    metrics_map = _coerce_simulation_metrics(simulation_metrics)

    ordered_keys = [
        k for k in ("no_rebalancing", "fixed_threshold", "neuro_fuzzy") if k in metrics_map
    ]
    for k in metrics_map:
        if k not in ordered_keys:
            ordered_keys.append(k)

    labels = [_POLICY_LABELS.get(k, k.replace("_", " ").title()) for k in ordered_keys]
    colors = [_PALETTE.get(k, "#4c72b0") for k in ordered_keys]
    unmet = [float(metrics_map[k]["total_unmet_demand"]) for k in ordered_keys]
    dispatches = [int(metrics_map[k]["total_truck_dispatches"]) for k in ordered_keys]
    stockouts = [int(metrics_map[k]["stockout_hours"]) for k in ordered_keys]

    fig, axes = plt.subplots(1, 3, figsize=(13.5, 4.8))

    panel_specs = [
        (axes[0], unmet, "Unmet Demand (Lost Rides)", "Bikes", "{:.1f}"),
        (axes[1], dispatches, "Total Truck Dispatches", "Dispatch Count", "{:d}"),
        (axes[2], stockouts, "Station Stockout Hours", "Hours", "{:d}"),
    ]

    for ax, values, title, ylabel, fmt in panel_specs:
        bars = ax.bar(labels, values, color=colors, width=0.55, edgecolor="#333333", linewidth=0.7)
        y_max = max(values) if max(values) > 0 else 1.0
        ax.set_ylim(0, y_max * 1.18)
        for bar, val in zip(bars, values):
            ax.text(
                bar.get_x() + bar.get_width() / 2.0,
                val + y_max * 0.03,
                fmt.format(val),
                ha="center",
                va="bottom",
                fontsize=9.5,
                fontweight="bold",
            )
        ax.set_title(title, fontsize=11.5, fontweight="bold")
        ax.set_ylabel(ylabel, fontsize=10)
        _apply_clean_style(ax)
        ax.grid(axis="x", visible=False)

    fig.suptitle(
        "Fleet Rebalancing Policy Trade-Off (Test Set Simulation)",
        fontsize=13,
        fontweight="bold",
        y=1.02,
    )
    fig.tight_layout()

    return _save_figure(fig, output_path)


def generate_all_plots(
    results_path: PathLike = DEFAULT_RESULTS_PATH,
    simulation_results_path: PathLike = DEFAULT_SIMULATION_RESULTS_PATH,
    fis: Optional[FleetRebalancingFIS] = None,
    output_dir: PathLike = DEFAULT_OUTPUT_DIR,
) -> list[Path]:
    """Generate and save all report-ready figures into ``outputs/``."""
    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    active_fis = fis if fis is not None else FleetRebalancingFIS()

    generated: list[Path] = [
        plot_training_curves(
            results_path=results_path,
            output_path=out_dir / "training_loss_curves.png",
        ),
        plot_actual_vs_predicted(
            results_path=results_path,
            output_path=out_dir / "actual_vs_predicted.png",
        ),
        plot_baseline_comparison(
            results_path=results_path,
            output_path=out_dir / "baseline_comparison.png",
        ),
    ]
    generated.extend(plot_fuzzy_memberships(fis=active_fis, output_dir=out_dir))
    generated.append(
        plot_simulation_comparison(
            simulation_metrics=simulation_results_path,
            output_path=out_dir / "simulation_comparison.png",
        )
    )
    return generated
