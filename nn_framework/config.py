"""Hyperparameter configuration container for neural network training."""

from typing import Optional


class TrainingConfig:
    """Stores training hyperparameters separately from network architecture."""

    learning_rate: float
    epochs: int
    batch_size: int
    loss: str
    error_threshold: Optional[float]
    random_seed: Optional[int]

    def __init__(
        self,
        learning_rate: float = 0.05,
        epochs: int = 100,
        batch_size: int = 1,
        loss: str = "mse",
        error_threshold: Optional[float] = None,
        random_seed: Optional[int] = None,
    ) -> None:
        pass

    def to_dict(self) -> dict:
        """Serialize configuration parameters to a dictionary."""
        pass

    @classmethod
    def from_dict(cls, data: dict) -> "TrainingConfig":
        """Reconstruct a TrainingConfig instance from a dictionary."""
        pass
