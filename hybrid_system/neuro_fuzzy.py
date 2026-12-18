"""End-to-end Sequential Neuro-Fuzzy Pipeline (NN -> Fuzzy) (Member 4).

Connects:
    - Part 1 trained ``NeuralNetwork`` (loaded from ``saved_models/bike_demand_nn.json``)
    - Member 3 fitted ``DataPreprocessor`` (loaded from ``saved_models/preprocessor.json``)
    - Member 4 ``FleetRebalancingFIS`` (Mamdani Fuzzy Inference System)
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Mapping, Optional, Sequence, Union

import numpy as np
import pandas as pd

from data.preprocessing import DEFAULT_PREPROCESSOR_PATH, DataPreprocessor
from nn_framework import NeuralNetwork

from .fuzzy_system import (
    FleetRebalancingFIS,
    RebalancingDecision,
    compute_time_of_day_urgency,
)

PathLike = Union[str, Path]

DEFAULT_MODEL_PATH = Path("saved_models/bike_demand_nn.json")


class NeuroFuzzyFleetSystem:
    """Sequential hybrid orchestrator: Raw Features -> NN Demand -> Fuzzy Policy."""

    model: NeuralNetwork
    preprocessor: DataPreprocessor
    fis: FleetRebalancingFIS

    def __init__(
        self,
        model: NeuralNetwork,
        preprocessor: DataPreprocessor,
        fis: FleetRebalancingFIS,
    ) -> None:
        self.model = model
        self.preprocessor = preprocessor
        self.fis = fis

    @classmethod
    def from_saved(
        cls,
        model_path: PathLike = DEFAULT_MODEL_PATH,
        preprocessor_path: PathLike = DEFAULT_PREPROCESSOR_PATH,
        fis: Optional[FleetRebalancingFIS] = None,
    ) -> "NeuroFuzzyFleetSystem":
        """Load trained NN + fitted preprocessor artifacts and attach the FIS."""
        model = NeuralNetwork.load(str(model_path))
        preprocessor = DataPreprocessor.load(preprocessor_path)
        fuzzy_system = fis if fis is not None else FleetRebalancingFIS()
        return cls(model=model, preprocessor=preprocessor, fis=fuzzy_system)

    def _is_functioning_flag(self, x_scaled: np.ndarray) -> Optional[np.ndarray]:
        """Extract the binary is_functioning_day column from scaled features if present."""
        if "is_functioning_day" not in self.preprocessor.feature_names:
            return None
        idx = self.preprocessor.feature_names.index("is_functioning_day")
        x_arr = np.asarray(x_scaled, dtype=float)
        if x_arr.ndim == 1:
            return np.array([x_arr[idx]], dtype=float)
        return x_arr[:, idx]

    def predict_demand(
        self,
        x_scaled: np.ndarray,
        is_functioning_day: Optional[np.ndarray] = None,
    ) -> np.ndarray:
        """Predict non-negative hourly bike demand on the original bike-count scale.

        Uses ``self.model.predict(x_scaled)`` followed by
        ``self.preprocessor.inverse_transform_target(..., clip_non_negative=True)``.
        When ``is_functioning_day`` is supplied, forces demand to 0.0 on closed days.
        """
        x_arr = np.asarray(x_scaled, dtype=float)
        if x_arr.ndim == 1:
            x_arr = x_arr.reshape(1, -1)

        y_pred_scaled = np.asarray(self.model.predict(x_arr), dtype=float).reshape(-1, 1)
        demands = self.preprocessor.inverse_transform_target(
            y_pred_scaled, clip_non_negative=True
        ).reshape(-1)

        if is_functioning_day is not None:
            func_flags = np.asarray(is_functioning_day, dtype=float).reshape(-1)
            if len(func_flags) != len(demands):
                raise ValueError(
                    f"Length mismatch: x_scaled has {len(demands)} rows, "
                    f"but is_functioning_day has {len(func_flags)} entries."
                )
            demands = np.where(func_flags > 0.5, demands, 0.0)

        return demands

    def predict_demand_from_record(self, record: Mapping[str, Any]) -> float:
        """Transform a single raw weather/time dictionary and return predicted demand."""
        x_scaled = self.preprocessor.transform_record(record)
        func_flag = self._is_functioning_flag(x_scaled)
        demands = self.predict_demand(x_scaled, is_functioning_day=func_flag)
        return float(demands[0])

    @staticmethod
    def _extract_hour(record: Mapping[str, Any]) -> int:
        """Extract the integer hour (0..23) from a raw record dictionary."""
        for key, value in record.items():
            if key.strip().lower().startswith("hour"):
                return int(value)
        raise KeyError("Record is missing required 'hour' field.")

    def decide_rebalancing(
        self,
        record: Mapping[str, Any],
        current_bikes: int,
        station_capacity: int = 40,
    ) -> RebalancingDecision:
        """Run full NN -> Fuzzy inference for a single station hour snapshot."""
        if station_capacity <= 0:
            raise ValueError(f"station_capacity must be positive, got {station_capacity}")

        hour = self._extract_hour(record)
        time_urgency = compute_time_of_day_urgency(hour)
        inventory_ratio = float(
            np.clip((float(current_bikes) / float(station_capacity)) * 100.0, 0.0, 100.0)
        )

        x_scaled = self.preprocessor.transform_record(record)
        func_flag = self._is_functioning_flag(x_scaled)
        if func_flag is not None and func_flag[0] <= 0.5:
            return RebalancingDecision(
                predicted_demand=0.0,
                inventory_ratio=inventory_ratio,
                time_urgency=time_urgency,
                priority_index=0.0,
                action="No Action",
                recommended_restock_bikes=0,
            )

        predicted_demand = float(
            self.predict_demand(x_scaled, is_functioning_day=func_flag)[0]
        )
        return self.fis.evaluate(
            predicted_demand=predicted_demand,
            inventory_ratio=inventory_ratio,
            time_urgency=time_urgency,
            station_capacity=station_capacity,
        )

    def evaluate_batch(
        self,
        x_scaled: np.ndarray,
        metadata_df: pd.DataFrame,
        inventory_ratios: Sequence[float],
        station_capacity: int = 40,
    ) -> list[RebalancingDecision]:
        """Run batch NN -> Fuzzy decisions aligned with a metadata DataFrame."""
        if station_capacity <= 0:
            raise ValueError(f"station_capacity must be positive, got {station_capacity}")

        x_arr = np.asarray(x_scaled, dtype=float)
        if x_arr.ndim == 1:
            x_arr = x_arr.reshape(1, -1)

        n_samples = len(x_arr)
        if len(metadata_df) != n_samples or len(inventory_ratios) != n_samples:
            raise ValueError(
                f"Batch length mismatch: x_scaled={n_samples}, "
                f"metadata_df={len(metadata_df)}, inventory_ratios={len(inventory_ratios)}"
            )

        is_func = (
            metadata_df["is_functioning_day"].to_numpy(dtype=float)
            if "is_functioning_day" in metadata_df.columns
            else self._is_functioning_flag(x_arr)
        )
        predicted_demands = self.predict_demand(x_arr, is_functioning_day=is_func)
        hours = metadata_df["hour"].to_numpy(dtype=int)

        decisions: list[RebalancingDecision] = []
        for idx in range(n_samples):
            inv_ratio = float(np.clip(inventory_ratios[idx], 0.0, 100.0))
            urgency = compute_time_of_day_urgency(int(hours[idx]))

            if is_func is not None and is_func[idx] <= 0.5:
                decisions.append(
                    RebalancingDecision(
                        predicted_demand=0.0,
                        inventory_ratio=inv_ratio,
                        time_urgency=urgency,
                        priority_index=0.0,
                        action="No Action",
                        recommended_restock_bikes=0,
                    )
                )
            else:
                decisions.append(
                    self.fis.evaluate(
                        predicted_demand=float(predicted_demands[idx]),
                        inventory_ratio=inv_ratio,
                        time_urgency=urgency,
                        station_capacity=station_capacity,
                    )
                )

        return decisions
