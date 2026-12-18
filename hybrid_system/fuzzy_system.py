"""Mamdani Fuzzy Inference System for bike-sharing fleet rebalancing (Member 4).

Architectural pillar defining the fuzzy logic contract:
    Inputs (Antecedents):
        1. ``predicted_demand`` : Hourly demand forecasted by the Part 1 NN (bikes/hr)
        2. ``inventory_ratio``  : Current station fill level (% of docks occupied, 0-100)
        3. ``time_urgency``     : Time-of-day operational urgency score (0-10)
    Output (Consequent):
        - ``rebalancing_priority`` : Crisp Rebalancing Priority Index (0-100),
          mapped to an operational action and recommended restock quantity.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
import skfuzzy as fuzz
from skfuzzy import control as ctrl

# Universe-of-discourse bounds (shared with simulation.py and plots.py).
DEMAND_RANGE: tuple[float, float] = (0.0, 3600.0)
INVENTORY_RATIO_RANGE: tuple[float, float] = (0.0, 100.0)
URGENCY_RANGE: tuple[float, float] = (0.0, 10.0)
PRIORITY_RANGE: tuple[float, float] = (0.0, 100.0)

# Crisp priority cutoffs mapping [0, 100] -> operational fleet action.
ACTION_THRESHOLDS: tuple[tuple[float, str], ...] = (
    (25.0, "No Action"),
    (50.0, "Monitor"),
    (75.0, "Schedule Restock"),
    (100.0, "Urgent Dispatch"),
)

# Hourly urgency lookup reflecting Seoul's bimodal commuter demand peaks.
_HOURLY_URGENCY_MAP: dict[int, float] = {
    0: 2.0,
    1: 1.5,
    2: 1.0,
    3: 0.5,
    4: 0.5,
    5: 1.0,
    6: 3.5,
    7: 7.5,
    8: 9.5,
    9: 7.5,
    10: 5.0,
    11: 5.0,
    12: 5.5,
    13: 5.5,
    14: 5.5,
    15: 6.0,
    16: 7.0,
    17: 8.5,
    18: 10.0,
    19: 9.0,
    20: 8.0,
    21: 6.5,
    22: 5.0,
    23: 3.0,
}


@dataclass(frozen=True)
class RebalancingDecision:
    """Structured output of a single fuzzy fleet rebalancing inference."""

    predicted_demand: float
    inventory_ratio: float
    time_urgency: float
    priority_index: float
    action: str
    recommended_restock_bikes: int


def compute_time_of_day_urgency(hour: int) -> float:
    """Map hour of day (0..23) to a continuous urgency score in [0, 10].

    Intended domain behavior for Seoul bike-sharing bimodal peaks:
        - Rush hours (e.g., 07:00-09:00, 17:00-20:00) -> High urgency (7.5-10.0)
        - Daytime / shoulder hours                    -> Moderate urgency (3.0-7.0)
        - Late night / early morning (00:00-05:00)    -> Off-peak urgency (0.5-2.0)
    """
    if isinstance(hour, bool) or not isinstance(hour, (int, np.integer)):
        raise ValueError(f"hour must be an integer in [0, 23], got {hour!r}")
    hour_int = int(hour)
    if hour_int not in _HOURLY_URGENCY_MAP:
        raise ValueError(f"hour must be in [0, 23], got {hour_int}")
    return _HOURLY_URGENCY_MAP[hour_int]


class FleetRebalancingFIS:
    """Mamdani Fuzzy Inference System built with ``scikit-fuzzy``."""

    predicted_demand: Any
    inventory_ratio: Any
    time_urgency: Any
    rebalancing_priority: Any
    rules: list[Any]
    control_system: Any

    def __init__(
        self,
        demand_range: tuple[float, float] = DEMAND_RANGE,
        inventory_range: tuple[float, float] = INVENTORY_RATIO_RANGE,
        urgency_range: tuple[float, float] = URGENCY_RANGE,
        priority_range: tuple[float, float] = PRIORITY_RANGE,
    ) -> None:
        self.demand_range = demand_range
        self.inventory_range = inventory_range
        self.urgency_range = urgency_range
        self.priority_range = priority_range
        self.predicted_demand = None
        self.inventory_ratio = None
        self.time_urgency = None
        self.rebalancing_priority = None
        self.rules = []
        self.control_system = None
        self._simulator: Any = None

        self._build_variables()
        self._define_membership_functions()
        self.rules = self._build_rules()
        self.control_system = ctrl.ControlSystem(self.rules)
        self._simulator = ctrl.ControlSystemSimulation(self.control_system)

    def _build_variables(self) -> None:
        """Create scikit-fuzzy Antecedent and Consequent universes."""
        demand_universe = np.linspace(self.demand_range[0], self.demand_range[1], 361)
        inventory_universe = np.linspace(self.inventory_range[0], self.inventory_range[1], 101)
        urgency_universe = np.linspace(self.urgency_range[0], self.urgency_range[1], 101)
        priority_universe = np.linspace(self.priority_range[0], self.priority_range[1], 101)

        self.predicted_demand = ctrl.Antecedent(demand_universe, "predicted_demand")
        self.inventory_ratio = ctrl.Antecedent(inventory_universe, "inventory_ratio")
        self.time_urgency = ctrl.Antecedent(urgency_universe, "time_urgency")
        self.rebalancing_priority = ctrl.Consequent(
            priority_universe,
            "rebalancing_priority",
            defuzzify_method="centroid",
        )

    def _define_membership_functions(self) -> None:
        """Define overlapping triangular/trapezoidal membership functions."""
        d_min, d_max = self.demand_range
        i_min, i_max = self.inventory_range
        u_min, u_max = self.urgency_range
        p_min, p_max = self.priority_range

        # 1. Predicted City-Wide Demand (calibrated to Seoul Bike Sharing distribution)
        self.predicted_demand["low"] = fuzz.trapmf(
            self.predicted_demand.universe, [d_min, d_min, 250.0, 650.0]
        )
        self.predicted_demand["medium"] = fuzz.trimf(
            self.predicted_demand.universe, [350.0, 850.0, 1450.0]
        )
        self.predicted_demand["high"] = fuzz.trapmf(
            self.predicted_demand.universe, [1050.0, 1600.0, d_max, d_max]
        )

        # 2. Current Station Inventory Ratio (% of docks occupied)
        #    critical = nearly empty (0-15%), low = vulnerable to surges (8-52%),
        #    adequate = healthy buffer (42-80%), high = well-stocked (70-100%).
        self.inventory_ratio["critical"] = fuzz.trapmf(
            self.inventory_ratio.universe, [i_min, i_min, 6.0, 15.0]
        )
        self.inventory_ratio["low"] = fuzz.trimf(
            self.inventory_ratio.universe, [8.0, 28.0, 52.0]
        )
        self.inventory_ratio["adequate"] = fuzz.trimf(
            self.inventory_ratio.universe, [42.0, 62.0, 80.0]
        )
        self.inventory_ratio["high"] = fuzz.trapmf(
            self.inventory_ratio.universe, [70.0, 84.0, i_max, i_max]
        )

        # 3. Time-of-Day Operational Urgency (0..10)
        self.time_urgency["off_peak"] = fuzz.trapmf(
            self.time_urgency.universe, [u_min, u_min, 2.0, 4.5]
        )
        self.time_urgency["moderate"] = fuzz.trimf(
            self.time_urgency.universe, [2.5, 5.25, 8.0]
        )
        self.time_urgency["rush_hour"] = fuzz.trapmf(
            self.time_urgency.universe, [6.5, 8.25, u_max, u_max]
        )

        # 4. Rebalancing Priority Index (0..100)
        self.rebalancing_priority["no_action"] = fuzz.trapmf(
            self.rebalancing_priority.universe, [p_min, p_min, 12.0, 28.0]
        )
        self.rebalancing_priority["monitor"] = fuzz.trimf(
            self.rebalancing_priority.universe, [20.0, 38.0, 56.0]
        )
        self.rebalancing_priority["schedule_restock"] = fuzz.trimf(
            self.rebalancing_priority.universe, [48.0, 66.0, 82.0]
        )
        self.rebalancing_priority["urgent_dispatch"] = fuzz.trapmf(
            self.rebalancing_priority.universe, [74.0, 88.0, p_max, p_max]
        )

    def _build_rules(self) -> list[Any]:
        """Construct the domain IF-THEN Mamdani rule base (13 rules covering all 36 states)."""
        demand = self.predicted_demand
        inv = self.inventory_ratio
        urg = self.time_urgency
        prio = self.rebalancing_priority

        return [
            # Group 1: High station inventory -> well-stocked, never dispatch
            ctrl.Rule(inv["high"], prio["no_action"]),
            # Group 2: Adequate inventory (42-80%) -> healthy buffer, avoid tiny truck runs
            ctrl.Rule(
                inv["adequate"] & demand["high"] & (urg["rush_hour"] | urg["moderate"]),
                prio["monitor"],
            ),
            ctrl.Rule(inv["adequate"] & demand["high"] & urg["off_peak"], prio["no_action"]),
            ctrl.Rule(inv["adequate"] & demand["medium"] & urg["rush_hour"], prio["monitor"]),
            ctrl.Rule(
                inv["adequate"] & demand["medium"] & (urg["moderate"] | urg["off_peak"]),
                prio["no_action"],
            ),
            ctrl.Rule(inv["adequate"] & demand["low"], prio["no_action"]),
            # Group 3: Low inventory (8-52%) -> proactively dispatch ahead of high/rush demand,
            # while skipping wasted dispatches during quiet low-demand hours
            ctrl.Rule(inv["low"] & demand["high"], prio["urgent_dispatch"]),
            ctrl.Rule(inv["low"] & demand["medium"] & urg["rush_hour"], prio["schedule_restock"]),
            ctrl.Rule(inv["low"] & demand["medium"] & urg["moderate"], prio["monitor"]),
            ctrl.Rule(inv["low"] & demand["medium"] & urg["off_peak"], prio["no_action"]),
            ctrl.Rule(inv["low"] & demand["low"], prio["no_action"]),
            # Group 4: Critical inventory (0-15%, nearly empty) -> prevent prolonged empty-station
            # stockouts across all demand levels
            ctrl.Rule(inv["critical"] & (demand["high"] | demand["medium"]), prio["urgent_dispatch"]),
            ctrl.Rule(inv["critical"] & demand["low"], prio["schedule_restock"]),
        ]

    @staticmethod
    def map_priority_to_action(priority_index: float) -> str:
        """Translate a crisp priority score in [0, 100] into an action label."""
        clipped = max(0.0, min(100.0, float(priority_index)))
        for upper_bound, label in ACTION_THRESHOLDS:
            if clipped <= upper_bound:
                return label
        return ACTION_THRESHOLDS[-1][1]

    def evaluate(
        self,
        predicted_demand: float,
        inventory_ratio: float,
        time_urgency: float,
        station_capacity: int = 40,
        target_fill_ratio: float = 0.80,
    ) -> RebalancingDecision:
        """Run Mamdani inference + defuzzification for one station snapshot.

        Inputs are clipped to their universe bounds to guarantee non-zero rule
        firing strength and prevent out-of-range errors in scikit-fuzzy.
        """
        clipped_demand = float(np.clip(predicted_demand, self.demand_range[0], self.demand_range[1]))
        clipped_inventory = float(
            np.clip(inventory_ratio, self.inventory_range[0], self.inventory_range[1])
        )
        clipped_urgency = float(np.clip(time_urgency, self.urgency_range[0], self.urgency_range[1]))

        self._simulator.reset()
        self._simulator.input["predicted_demand"] = clipped_demand
        self._simulator.input["inventory_ratio"] = clipped_inventory
        self._simulator.input["time_urgency"] = clipped_urgency
        self._simulator.compute()

        priority_index = float(
            np.clip(
                self._simulator.output["rebalancing_priority"],
                self.priority_range[0],
                self.priority_range[1],
            )
        )
        action = self.map_priority_to_action(priority_index)

        if action in ("Schedule Restock", "Urgent Dispatch"):
            current_bikes = (clipped_inventory / 100.0) * station_capacity
            target_bikes = target_fill_ratio * station_capacity
            recommended_restock = max(0, int(round(target_bikes - current_bikes)))
        else:
            recommended_restock = 0

        return RebalancingDecision(
            predicted_demand=clipped_demand,
            inventory_ratio=clipped_inventory,
            time_urgency=clipped_urgency,
            priority_index=priority_index,
            action=action,
            recommended_restock_bikes=recommended_restock,
        )
