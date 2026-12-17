"""Hybrid Neuro-Fuzzy Bike-Sharing Demand Forecasting & Fleet Rebalancing package."""

from importlib import import_module
from typing import Any

from .fuzzy_system import (
    ACTION_THRESHOLDS,
    DEMAND_RANGE,
    INVENTORY_RATIO_RANGE,
    PRIORITY_RANGE,
    URGENCY_RANGE,
    FleetRebalancingFIS,
    RebalancingDecision,
    compute_time_of_day_urgency,
)
from .neuro_fuzzy import NeuroFuzzyFleetSystem
from .simulation import (
    DEFAULT_SIMULATION_RESULTS_PATH,
    FleetSimulation,
    HourlyStepLog,
    SimulationMetrics,
    StationConfig,
)

# Lazy exports for train_model prevent runpy RuntimeWarning when executing
# `python -m hybrid_system.train_model` directly.
_TRAIN_MODEL_EXPORTS = frozenset(
    {
        "DEFAULT_MODEL_PATH",
        "DEFAULT_RESULTS_PATH",
        "DEFAULT_TUNING_GRID",
        "LinearRegressionBaseline",
        "NNExperimentConfig",
        "build_neural_network",
        "compute_regression_metrics",
        "is_neural_network_ready",
        "run_training_pipeline",
        "train_and_tune_nn",
    }
)


def __getattr__(name: str) -> Any:
    if name in _TRAIN_MODEL_EXPORTS:
        module = import_module(".train_model", __name__)
        return getattr(module, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")

__all__ = [
    # Member 3 — Training & Baseline
    "DEFAULT_MODEL_PATH",
    "DEFAULT_RESULTS_PATH",
    "DEFAULT_TUNING_GRID",
    "LinearRegressionBaseline",
    "NNExperimentConfig",
    "build_neural_network",
    "compute_regression_metrics",
    "is_neural_network_ready",
    "run_training_pipeline",
    "train_and_tune_nn",
    # Member 4 — Fuzzy System, Integration & Simulation
    "ACTION_THRESHOLDS",
    "DEMAND_RANGE",
    "INVENTORY_RATIO_RANGE",
    "URGENCY_RANGE",
    "PRIORITY_RANGE",
    "RebalancingDecision",
    "compute_time_of_day_urgency",
    "FleetRebalancingFIS",
    "NeuroFuzzyFleetSystem",
    "DEFAULT_SIMULATION_RESULTS_PATH",
    "StationConfig",
    "HourlyStepLog",
    "SimulationMetrics",
    "FleetSimulation",
]
