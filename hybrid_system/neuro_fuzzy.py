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

from .fuzzy_system import FleetRebalancingFIS, RebalancingDecision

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
        raise NotImplementedError(
            "Member 4 TODO: load NeuralNetwork.load(model_path), DataPreprocessor.load(preprocessor_path), "
            "and initialize FleetRebalancingFIS in NeuroFuzzyFleetSystem.from_saved()."
        )

    def predict_demand(
        self,
        x_scaled: np.ndarray,
        is_functioning_day: Optional[np.ndarray] = None,
    ) -> np.ndarray:
        """Predict non-negative hourly bike demand on the original bike-count scale.

        Implementation note for Member 4:
            Use ``self.model.predict(x_scaled)`` followed by
            ``self.preprocessor.inverse_transform_target(..., clip_non_negative=True)``.
            When ``is_functioning_day`` is supplied, force demand to 0.0 on closed days.
        """
        raise NotImplementedError(
            "Member 4 TODO: implement NeuroFuzzyFleetSystem.predict_demand()."
        )

    def predict_demand_from_record(self, record: Mapping[str, Any]) -> float:
        """Transform a single raw weather/time dictionary and return predicted demand."""
        raise NotImplementedError(
            "Member 4 TODO: implement NeuroFuzzyFleetSystem.predict_demand_from_record()."
        )

    def decide_rebalancing(
        self,
        record: Mapping[str, Any],
        current_bikes: int,
        station_capacity: int = 40,
    ) -> RebalancingDecision:
        """Run full NN -> Fuzzy inference for a single station hour snapshot."""
        raise NotImplementedError(
            "Member 4 TODO: implement NeuroFuzzyFleetSystem.decide_rebalancing()."
        )

    def evaluate_batch(
        self,
        x_scaled: np.ndarray,
        metadata_df: pd.DataFrame,
        inventory_ratios: Sequence[float],
        station_capacity: int = 40,
    ) -> list[RebalancingDecision]:
        """Run batch NN -> Fuzzy decisions aligned with a metadata DataFrame."""
        raise NotImplementedError(
            "Member 4 TODO: implement NeuroFuzzyFleetSystem.evaluate_batch()."
        )
