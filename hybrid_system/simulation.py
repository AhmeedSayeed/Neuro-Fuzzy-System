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

from .fuzzy_system import FleetRebalancingFIS, compute_time_of_day_urgency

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
        if self.config.capacity <= 0:
            raise ValueError(f"Station capacity must be positive, got {self.config.capacity}")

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

        ``test_metadata`` comes directly from ``DatasetBundle.test_metadata``
        and contains intact chronological 24-hour days with columns ``date``,
        ``hour``, ``is_functioning_day``, and ``actual_demand``.
        """
        valid_policies = ("no_rebalancing", "fixed_threshold", "neuro_fuzzy")
        if policy_name not in valid_policies:
            raise ValueError(
                f"Unknown policy {policy_name!r}. Expected one of {valid_policies}."
            )
        if policy_name == "neuro_fuzzy" and fis is None:
            raise ValueError("A FleetRebalancingFIS instance is required for 'neuro_fuzzy'.")

        preds = np.asarray(predicted_demands, dtype=float).reshape(-1)
        n_hours = len(test_metadata)
        if len(preds) != n_hours:
            raise ValueError(
                f"Length mismatch: test_metadata has {n_hours} rows, "
                f"but predicted_demands has {len(preds)} entries."
            )

        required_cols = ("date", "hour", "is_functioning_day", "actual_demand")
        missing_cols = [col for col in required_cols if col not in test_metadata.columns]
        if missing_cols:
            raise ValueError(f"test_metadata is missing required columns: {missing_cols}")

        capacity = float(self.config.capacity)
        initial_bikes = float(np.clip(self.config.initial_inventory_ratio, 0.0, 1.0)) * capacity
        restock_target_bikes = float(np.clip(self.config.restock_target_ratio, 0.0, 1.0)) * capacity

        dates = test_metadata["date"].astype(str).tolist()
        hours = test_metadata["hour"].to_numpy(dtype=int)
        functioning_flags = test_metadata["is_functioning_day"].to_numpy(dtype=int)
        actual_city_demands = test_metadata["actual_demand"].to_numpy(dtype=float)

        bikes = initial_bikes
        prev_date: Optional[str] = None
        total_unmet_demand = 0.0
        total_truck_dispatches = 0
        stockout_hours = 0
        inventory_ratio_sum = 0.0
        step_logs: list[HourlyStepLog] = []

        for idx in range(n_hours):
            date_str = dates[idx]
            hour = int(hours[idx])
            is_functioning = int(functioning_flags[idx]) == 1
            pred_city = max(0.0, float(preds[idx]))

            if self.config.reset_daily_inventory and prev_date is not None and date_str != prev_date:
                bikes = initial_bikes
            prev_date = date_str

            bikes_before = bikes

            if not is_functioning:
                step_logs.append(
                    HourlyStepLog(
                        date=date_str,
                        hour=hour,
                        bikes_before=bikes_before,
                        predicted_city_demand=0.0,
                        actual_station_demand=0.0,
                        dispatched=False,
                        bikes_added=0.0,
                        bikes_after=bikes_before,
                        unmet_demand=0.0,
                        priority_index=0.0,
                        action="Closed",
                    )
                )
                inventory_ratio_sum += (bikes_before / capacity) * 100.0
                continue

            actual_station_demand = self.scale_city_demand(actual_city_demands[idx])
            inv_ratio_pct = (bikes_before / capacity) * 100.0

            dispatched = False
            bikes_added = 0.0
            priority_index = 0.0
            action = "No Action"

            if policy_name == "no_rebalancing":
                pass
            elif policy_name == "fixed_threshold":
                if (bikes_before / capacity) < self.config.fixed_threshold_ratio:
                    bikes_added = max(
                        0.0, min(capacity - bikes_before, restock_target_bikes - bikes_before)
                    )
                    if bikes_added > 0.0:
                        dispatched = True
                        priority_index = 100.0
                        action = "Fixed Dispatch"
            elif policy_name == "neuro_fuzzy":
                assert fis is not None
                urgency = compute_time_of_day_urgency(hour)
                decision = fis.evaluate(
                    predicted_demand=pred_city,
                    inventory_ratio=inv_ratio_pct,
                    time_urgency=urgency,
                    station_capacity=self.config.capacity,
                    target_fill_ratio=self.config.restock_target_ratio,
                )
                priority_index = decision.priority_index
                action = decision.action
                if priority_index >= self.config.fuzzy_dispatch_threshold:
                    bikes_added = max(
                        0.0, min(capacity - bikes_before, restock_target_bikes - bikes_before)
                    )
                    dispatched = bikes_added > 0.0

            available_bikes = min(capacity, bikes_before + bikes_added)
            if actual_station_demand > available_bikes:
                unmet_demand = actual_station_demand - available_bikes
                bikes_after = 0.0
            else:
                unmet_demand = 0.0
                bikes_after = available_bikes - actual_station_demand

            bikes = bikes_after
            total_unmet_demand += unmet_demand
            if dispatched:
                total_truck_dispatches += 1
            if unmet_demand > 0.0:
                stockout_hours += 1
            inventory_ratio_sum += (bikes_after / capacity) * 100.0

            step_logs.append(
                HourlyStepLog(
                    date=date_str,
                    hour=hour,
                    bikes_before=bikes_before,
                    predicted_city_demand=pred_city,
                    actual_station_demand=actual_station_demand,
                    dispatched=dispatched,
                    bikes_added=bikes_added,
                    bikes_after=bikes_after,
                    unmet_demand=unmet_demand,
                    priority_index=priority_index,
                    action=action,
                )
            )

        total_days = int(test_metadata["date"].nunique()) if n_hours > 0 else 0
        avg_inventory_ratio = (inventory_ratio_sum / n_hours) if n_hours > 0 else 0.0

        metrics = SimulationMetrics(
            policy_name=policy_name,
            total_days=total_days,
            total_hours=n_hours,
            total_unmet_demand=float(total_unmet_demand),
            total_truck_dispatches=int(total_truck_dispatches),
            stockout_hours=int(stockout_hours),
            avg_inventory_ratio=float(avg_inventory_ratio),
        )
        return metrics, step_logs

    def compare_policies(
        self,
        test_metadata: pd.DataFrame,
        predicted_demands: Sequence[float] | np.ndarray,
        fis: FleetRebalancingFIS,
    ) -> dict[str, SimulationMetrics]:
        """Run and compare No Rebalancing, Fixed-Threshold, and Hybrid NN -> Fuzzy."""
        results: dict[str, SimulationMetrics] = {}
        for policy in ("no_rebalancing", "fixed_threshold", "neuro_fuzzy"):
            metrics, _ = self.run_policy(
                policy_name=policy,
                test_metadata=test_metadata,
                predicted_demands=predicted_demands,
                fis=fis if policy == "neuro_fuzzy" else None,
            )
            results[policy] = metrics
        return results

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
