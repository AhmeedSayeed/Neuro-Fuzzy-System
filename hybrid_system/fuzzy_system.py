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
from typing import Any, Optional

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
        - Daytime / shoulder hours                    -> Moderate urgency (4.0-6.5)
        - Late night / early morning (00:00-05:00)    -> Off-peak urgency (0.0-2.5)
    """
    raise NotImplementedError(
        "Member 4 TODO: implement compute_time_of_day_urgency(hour) in hybrid_system/fuzzy_system.py."
    )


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

    def _build_variables(self) -> None:
        """Create scikit-fuzzy Antecedent and Consequent universes."""
        raise NotImplementedError(
            "Member 4 TODO: define Antecedent/Consequent variables with skfuzzy.control."
        )

    def _define_membership_functions(self) -> None:
        """Define overlapping triangular/trapezoidal membership functions."""
        raise NotImplementedError(
            "Member 4 TODO: attach linguistic membership functions to fuzzy variables."
        )

    def _build_rules(self) -> list[Any]:
        """Construct the domain IF-THEN Mamdani rule base."""
        raise NotImplementedError(
            "Member 4 TODO: define fuzzy IF-THEN rules for fleet rebalancing."
        )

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

        Implementation note for Member 4:
            Clip crisp inputs to ``self.demand_range``, ``self.inventory_range``,
            and ``self.urgency_range`` before computing to guarantee non-zero
            membership firing strength and avoid scikit-fuzzy out-of-range errors.
        """
        raise NotImplementedError(
            "Member 4 TODO: implement Mamdani inference in FleetRebalancingFIS.evaluate()."
        )
