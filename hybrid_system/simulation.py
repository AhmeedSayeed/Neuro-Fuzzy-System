"""Hourly station stockout simulation and rebalancing policy comparison (Member 4).

Replays intact chronological test days from ``DatasetBundle.test_metadata`` to
compare three operational fleet policies on identical ground-truth demand:
    1. ``no_rebalancing``  : Zero truck dispatches (upper bound on lost rides).
    2. ``fixed_threshold`` : Crisp rule dispatching whenever inventory < threshold.
    3. ``neuro_fuzzy``     : Hybrid ``NN -> Fuzzy`` priority-based proactive dispatch.

Core trade-off metrics:
    - **Unmet Demand (Lost Rides)** — service quality
    - **Total Truck Dispatches**    — operational cost
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
import json
from pathlib import Path
from typing import Any, Literal, Optional, Sequence, Union

import numpy as np
import pandas as pd

from .fuzzy_system import FleetRebalancingFIS

PathLike = Union[str, Path]
PolicyName = Literal["no_rebalancing", "fixed_threshold", "neuro_fuzzy"]

DEFAULT_SIMULATION_RESULTS_PATH = Path("outputs/simulation_results.json")


@dataclass(frozen=True)
class StationConfig:
    """Physical and operational parameters for the simulated representative station.

    Note on scaling:
        The UCI Seoul dataset records city-wide hourly rentals (0..3,556/hr).
        ``city_to_station_scale`` scales city-wide demand down to a single
        representative high-traffic station (e.g., 40 docks) so stockouts and
        truck restocks behave realistically.
    """

    capacity: int = 40
    initial_inventory_ratio: float = 0.50
    city_to_station_scale: float = 0.015
    restock_target_ratio: float = 0.80
    fixed_threshold_ratio: float = 0.25
    fuzzy_dispatch_threshold: float = 60.0
    reset_daily_inventory: bool = False


@dataclass(frozen=True)
class HourlyStepLog:
    """Per-hour simulation trace entry for debugging and visualization."""

    date: str
    hour: int
    bikes_before: float
    predicted_city_demand: float
    actual_station_demand: float
    dispatched: bool
    bikes_added: float
    bikes_after: float
    unmet_demand: float
    priority_index: float
    action: str


@dataclass(frozen=True)
class SimulationMetrics:
    """Aggregated evaluation metrics for one rebalancing policy across test days."""

    policy_name: str
    total_days: int
    total_hours: int
    total_unmet_demand: float
    total_truck_dispatches: int
    stockout_hours: int
    avg_inventory_ratio: float

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


class FleetSimulation:
    """Chronological hour-by-hour bike station simulator over held-out test days."""

    def __init__(self, station_config: Optional[StationConfig] = None) -> None:
        self.config = station_config or StationConfig()

    def scale_city_demand(self, city_demand: float) -> float:
        """Convert city-wide hourly rental count to representative station demand."""
        return max(0.0, float(city_demand) * self.config.city_to_station_scale)

    def run_policy(
        self,
        policy_name: PolicyName,
        test_metadata: pd.DataFrame,
        predicted_demands: Sequence[float] | np.ndarray,
        fis: Optional[FleetRebalancingFIS] = None,
    ) -> tuple[SimulationMetrics, list[HourlyStepLog]]:
        """Simulate a single rebalancing policy chronologically over ``test_metadata``.

        Implementation notes for Member 4:
            - ``test_metadata`` comes directly from ``DatasetBundle.test_metadata``
              and is guaranteed to contain intact chronological 24-hour days with
              columns ``date``, ``hour``, ``is_functioning_day``, ``actual_demand``.
            - Skip dispatches and demand depletion when ``is_functioning_day == 0``.
            - For each hour: decide dispatch -> add bikes up to ``capacity`` ->
              subtract scaled ``actual_demand`` -> accumulate unmet demand if < 0.
        """
        raise NotImplementedError(
            "Member 4 TODO: implement FleetSimulation.run_policy() in hybrid_system/simulation.py."
        )

    def compare_policies(
        self,
        test_metadata: pd.DataFrame,
        predicted_demands: Sequence[float] | np.ndarray,
        fis: FleetRebalancingFIS,
    ) -> dict[str, SimulationMetrics]:
        """Run and compare No Rebalancing, Fixed-Threshold, and Hybrid NN -> Fuzzy."""
        raise NotImplementedError(
            "Member 4 TODO: implement FleetSimulation.compare_policies() in hybrid_system/simulation.py."
        )

    @staticmethod
    def save_results(
        comparison: dict[str, SimulationMetrics],
        filepath: PathLike = DEFAULT_SIMULATION_RESULTS_PATH,
    ) -> Path:
        """Persist policy comparison metrics to JSON for Member 5 plotting."""
        path = Path(filepath)
        path.parent.mkdir(parents=True, exist_ok=True)
        payload = {name: metrics.to_dict() for name, metrics in comparison.items()}
        with path.open("w", encoding="utf-8") as fh:
            json.dump(payload, fh, indent=2)
        return path
