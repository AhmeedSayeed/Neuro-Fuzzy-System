"""Visualization utilities for the Neuro-Fuzzy Fleet Rebalancing report (Member 5).

Architectural pillar consuming saved JSON artifacts produced by Member 3 and Member 4:
    - ``saved_models/training_results.json`` -> loss curves, actual vs. predicted,
      and NN vs. Linear Regression comparison charts.
    - ``FleetRebalancingFIS``               -> fuzzy membership function plots.
    - ``outputs/simulation_results.json``   -> policy trade-off comparison chart
      (Unmet Demand / Lost Rides vs. Total Truck Dispatches).
"""

from __future__ import annotations

from pathlib import Path
from typing import Mapping, Optional, Union

from hybrid_system.fuzzy_system import FleetRebalancingFIS
from hybrid_system.simulation import DEFAULT_SIMULATION_RESULTS_PATH, SimulationMetrics
from hybrid_system.train_model import DEFAULT_RESULTS_PATH

PathLike = Union[str, Path]

DEFAULT_OUTPUT_DIR = Path("outputs")


def plot_training_curves(
    results_path: PathLike = DEFAULT_RESULTS_PATH,
    output_path: PathLike = DEFAULT_OUTPUT_DIR / "training_loss_curves.png",
) -> Path:
    """Plot training vs. validation MSE loss curves across epochs from ``training_results.json``."""
    raise NotImplementedError(
        "Member 5 TODO: implement plot_training_curves() in plots.py."
    )


def plot_actual_vs_predicted(
    results_path: PathLike = DEFAULT_RESULTS_PATH,
    output_path: PathLike = DEFAULT_OUTPUT_DIR / "actual_vs_predicted.png",
    num_days: int = 7,
) -> Path:
    """Plot actual vs. NN and Linear Regression predicted hourly demand over sample test days."""
    raise NotImplementedError(
        "Member 5 TODO: implement plot_actual_vs_predicted() in plots.py."
    )


def plot_baseline_comparison(
    results_path: PathLike = DEFAULT_RESULTS_PATH,
    output_path: PathLike = DEFAULT_OUTPUT_DIR / "baseline_comparison.png",
) -> Path:
    """Plot side-by-side RMSE, MAE, and R^2 bar charts comparing Linear Baseline vs. NN."""
    raise NotImplementedError(
        "Member 5 TODO: implement plot_baseline_comparison() in plots.py."
    )


def plot_fuzzy_memberships(
    fis: FleetRebalancingFIS,
    output_dir: PathLike = DEFAULT_OUTPUT_DIR,
) -> list[Path]:
    """Render membership functions for all fuzzy antecedents and the priority consequent."""
    raise NotImplementedError(
        "Member 5 TODO: implement plot_fuzzy_memberships() in plots.py."
    )


def plot_simulation_comparison(
    simulation_metrics: Mapping[str, SimulationMetrics] | PathLike = DEFAULT_SIMULATION_RESULTS_PATH,
    output_path: PathLike = DEFAULT_OUTPUT_DIR / "simulation_comparison.png",
) -> Path:
    """Plot Unmet Demand (Lost Rides) vs. Total Truck Dispatches across all three policies."""
    raise NotImplementedError(
        "Member 5 TODO: implement plot_simulation_comparison() in plots.py."
    )


def generate_all_plots(
    results_path: PathLike = DEFAULT_RESULTS_PATH,
    simulation_results_path: PathLike = DEFAULT_SIMULATION_RESULTS_PATH,
    fis: Optional[FleetRebalancingFIS] = None,
    output_dir: PathLike = DEFAULT_OUTPUT_DIR,
) -> list[Path]:
    """Generate and save all report-ready figures into ``outputs/``."""
    raise NotImplementedError(
        "Member 5 TODO: implement generate_all_plots() in plots.py."
    )
