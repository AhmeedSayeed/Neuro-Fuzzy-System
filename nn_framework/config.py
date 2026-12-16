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
        self.learning_rate = learning_rate
        self.epochs = epochs
        self.batch_size = batch_size
        self.loss = loss
        self.error_threshold = error_threshold
        self.random_seed = random_seed

    def to_dict(self) -> dict:
        """Serialize configuration parameters to a dictionary."""
        return {
            "learning_rate": self.learning_rate,
            "epochs": self.epochs,
            "batch_size": self.batch_size,
            "loss": self.loss,
            "error_threshold": self.error_threshold,
            "random_seed": self.random_seed,
        }

    @classmethod
    def from_dict(cls, data: dict) -> "TrainingConfig":
        """Reconstruct a TrainingConfig instance from a dictionary."""
        return cls(**data)
