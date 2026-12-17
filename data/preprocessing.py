"""Data loading, feature engineering, whole-day seasonal splitting, and scaling.

This module owns the data contract for the Smart Bike-Sharing Demand Forecasting
& Fleet Rebalancing System (UCI Seoul Bike Sharing Demand dataset).

Key design guarantees:
1. No temporal leakage: train/validation/test splits operate on intact 24-hour
   calendar days stratified across all four seasons.
2. No scaling leakage: feature and target scalers are fit strictly on training data.
3. Reproducibility & downstream reuse: the fitted ``DataPreprocessor`` serializes
   to JSON (``saved_models/preprocessor.json``) so inference (``neuro_fuzzy.py``)
   and simulation (``simulation.py``) apply identical transformations.
"""

from __future__ import annotations

from dataclasses import dataclass
import json
from pathlib import Path
from typing import Any, Mapping, Optional, Union

import numpy as np
import pandas as pd

PathLike = Union[str, Path]

DEFAULT_RAW_DATA_PATH = Path("data/raw/SeoulBikeData.csv")
DEFAULT_PREPROCESSOR_PATH = Path("saved_models/preprocessor.json")

# Continuous weather features retained for modeling.
# Note: "Dew point temperature(°C)" is intentionally excluded due to severe
# multicollinearity with Temperature and Humidity (r > 0.91).
CONTINUOUS_WEATHER_FEATURES: tuple[str, ...] = (
    "temperature",
    "humidity",
    "wind_speed",
    "visibility",
    "solar_radiation",
    "rainfall",
    "snowfall",
)

CYCLICAL_TIME_FEATURES: tuple[str, ...] = (
    "hour_sin",
    "hour_cos",
)

SEASON_CATEGORIES: tuple[str, ...] = (
    "Winter",
    "Spring",
    "Summer",
    "Autumn",
)

SEASON_ONE_HOT_FEATURES: tuple[str, ...] = (
    "season_winter",
    "season_spring",
    "season_summer",
    "season_autumn",
)

BINARY_FEATURES: tuple[str, ...] = (
    "is_holiday",
    "is_functioning_day",
)

FEATURE_NAMES: tuple[str, ...] = (
    CONTINUOUS_WEATHER_FEATURES
    + CYCLICAL_TIME_FEATURES
    + SEASON_ONE_HOT_FEATURES
    + BINARY_FEATURES
)

# Canonical column prefixes used to normalize raw UCI CSV headers safely
# regardless of character encoding artifacts around the degree symbol.
_RAW_COLUMN_PREFIX_MAP: tuple[tuple[str, str], ...] = (
    ("date", "date"),
    ("rented bike count", "rented_bike_count"),
    ("hour", "hour"),
    ("temperature", "temperature"),
    ("humidity", "humidity"),
    ("wind speed", "wind_speed"),
    ("visibility", "visibility"),
    ("dew point temperature", "dew_point_temperature"),
    ("solar radiation", "solar_radiation"),
    ("rainfall", "rainfall"),
    ("snowfall", "snowfall"),
    ("seasons", "season"),
    ("holiday", "holiday"),
    ("functioning day", "functioning_day"),
)

_REQUIRED_CANONICAL_COLUMNS: tuple[str, ...] = (
    "date",
    "rented_bike_count",
    "hour",
    "temperature",
    "humidity",
    "wind_speed",
    "visibility",
    "solar_radiation",
    "rainfall",
    "snowfall",
    "season",
    "holiday",
    "functioning_day",
)


def _normalize_column_name(raw_name: str) -> str:
    """Map a raw UCI CSV column header to its clean canonical identifier."""
    cleaned = raw_name.strip().lower()
    for prefix, canonical in _RAW_COLUMN_PREFIX_MAP:
        if cleaned.startswith(prefix):
            return canonical
    return cleaned.replace(" ", "_")


def load_raw_data(filepath: PathLike = DEFAULT_RAW_DATA_PATH) -> pd.DataFrame:
    """Load, validate, and chronologically sort the raw Seoul Bike dataset.

    Args:
        filepath: Path to ``SeoulBikeData.csv``.

    Returns:
        Cleaned DataFrame with canonical column names, parsed ``date`` column,
        sorted chronologically by ``(date, hour)``.

    Raises:
        FileNotFoundError: If the CSV file does not exist.
        ValueError: If required columns are missing, NaN values exist, or any
            calendar day does not contain all 24 hours (0..23).
    """
    path = Path(filepath)
    if not path.exists():
        raise FileNotFoundError(
            f"Raw dataset not found at '{path}'. "
            "Download UCI SeoulBikeData.csv into data/raw/SeoulBikeData.csv."
        )

    try:
        df = pd.read_csv(path, encoding="latin1")
    except UnicodeDecodeError:
        df = pd.read_csv(path, encoding="utf-8-sig")

    df = df.rename(columns={col: _normalize_column_name(col) for col in df.columns})

    missing_cols = [col for col in _REQUIRED_CANONICAL_COLUMNS if col not in df.columns]
    if missing_cols:
        raise ValueError(f"Dataset is missing required columns: {missing_cols}")

    if df[list(_REQUIRED_CANONICAL_COLUMNS)].isna().any().any():
        nan_counts = df[list(_REQUIRED_CANONICAL_COLUMNS)].isna().sum()
        offending = nan_counts[nan_counts > 0].to_dict()
        raise ValueError(f"Dataset contains unexpected missing values: {offending}")

    df["date"] = pd.to_datetime(df["date"], format="%d/%m/%Y")
    df["hour"] = df["hour"].astype(int)
    df["rented_bike_count"] = df["rented_bike_count"].astype(float)
    df["season"] = df["season"].astype(str).str.strip()
    df["holiday"] = df["holiday"].astype(str).str.strip()
    df["functioning_day"] = df["functioning_day"].astype(str).str.strip()

    # Validate categorical domains.
    invalid_seasons = set(df["season"].unique()) - set(SEASON_CATEGORIES)
    if invalid_seasons:
        raise ValueError(f"Unexpected season values found: {invalid_seasons}")

    # Validate intact 24-hour calendar days for reliable chronological simulation.
    hours_per_day = df.groupby("date")["hour"].count()
    if (hours_per_day != 24).any():
        bad_days = hours_per_day[hours_per_day != 24].index.strftime("%Y-%m-%d").tolist()
        raise ValueError(f"Found days without exactly 24 hourly records: {bad_days[:5]}")

    df = df.sort_values(["date", "hour"]).reset_index(drop=True)
    return df


def split_by_day_seasonal(
    df: pd.DataFrame,
    train_ratio: float = 0.70,
    val_ratio: float = 0.15,
    test_ratio: float = 0.15,
    random_seed: int = 42,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Split hourly records into train, validation, and test sets by intact days.

    Calendar days are stratified across all four seasons so every split contains
    balanced seasonal weather regimes while preventing same-day temporal leakage
    and keeping test days intact (Hours 0..23) for the fleet simulation.

    Args:
        df: Chronologically sorted DataFrame returned by :func:`load_raw_data`.
        train_ratio: Fraction of days per season assigned to training.
        val_ratio: Fraction of days per season assigned to validation.
        test_ratio: Fraction of days per season assigned to testing.
        random_seed: Seed for deterministic day sampling.

    Returns:
        Tuple ``(train_df, val_df, test_df)``, each sorted by ``(date, hour)``.
    """
    if not np.isclose(train_ratio + val_ratio + test_ratio, 1.0, atol=1e-6):
        raise ValueError(
            f"Split ratios must sum to 1.0, got {train_ratio + val_ratio + test_ratio:.4f}"
        )
    if min(train_ratio, val_ratio, test_ratio) <= 0.0:
        raise ValueError("All split ratios (train, val, test) must be strictly positive.")

    day_seasons = df.groupby("date")["season"].nunique()
    if (day_seasons != 1).any():
        raise ValueError("Each calendar day must belong to exactly one season.")

    day_table = df.groupby("date", as_index=False)["season"].first()
    rng = np.random.default_rng(random_seed)

    train_dates: list[pd.Timestamp] = []
    val_dates: list[pd.Timestamp] = []
    test_dates: list[pd.Timestamp] = []

    for season in SEASON_CATEGORIES:
        season_dates = day_table.loc[day_table["season"] == season, "date"].to_numpy()
        shuffled = rng.permutation(season_dates)
        n_days = len(shuffled)

        n_train = int(round(n_days * train_ratio))
        n_val = int(round(n_days * val_ratio))
        n_test = n_days - n_train - n_val

        # Guarantee at least one day in each split when possible.
        if n_test <= 0 and n_days >= 3:
            n_test = 1
            n_train -= 1

        train_dates.extend(shuffled[:n_train])
        val_dates.extend(shuffled[n_train : n_train + n_val])
        test_dates.extend(shuffled[n_train + n_val :])

    train_set = set(train_dates)
    val_set = set(val_dates)
    test_set = set(test_dates)

    if (train_set & val_set) or (train_set & test_set) or (val_set & test_set):
        raise RuntimeError("Data leakage detected: overlapping calendar days across splits.")

    train_df = df[df["date"].isin(train_set)].sort_values(["date", "hour"]).reset_index(drop=True)
    val_df = df[df["date"].isin(val_set)].sort_values(["date", "hour"]).reset_index(drop=True)
    test_df = df[df["date"].isin(test_set)].sort_values(["date", "hour"]).reset_index(drop=True)
    return train_df, val_df, test_df


class FeatureScaler:
    """Z-score standardizer applied exclusively to selected continuous columns."""

    def __init__(self, scaled_indices: tuple[int, ...]) -> None:
        self.scaled_indices: tuple[int, ...] = tuple(scaled_indices)
        self.mean_: Optional[np.ndarray] = None
        self.std_: Optional[np.ndarray] = None

    def fit(self, x: np.ndarray) -> "FeatureScaler":
        """Compute column means and standard deviations on training features only."""
        x = np.asarray(x, dtype=float)
        cols = x[:, self.scaled_indices]
        self.mean_ = np.mean(cols, axis=0)
        std = np.std(cols, axis=0)
        self.std_ = np.where(std == 0.0, 1.0, std)
        return self

    def transform(self, x: np.ndarray) -> np.ndarray:
        """Standardize the continuous feature slice while leaving other columns unchanged."""
        if self.mean_ is None or self.std_ is None:
            raise RuntimeError("FeatureScaler must be fit before calling transform.")
        x_out = np.array(x, dtype=float, copy=True)
        squeeze = x_out.ndim == 1
        if squeeze:
            x_out = x_out.reshape(1, -1)
        x_out[:, self.scaled_indices] = (x_out[:, self.scaled_indices] - self.mean_) / self.std_
        return x_out[0] if squeeze else x_out

    def inverse_transform(self, x_scaled: np.ndarray) -> np.ndarray:
        """Restore continuous features back to their original physical units."""
        if self.mean_ is None or self.std_ is None:
            raise RuntimeError("FeatureScaler must be fit before calling inverse_transform.")
        x_out = np.array(x_scaled, dtype=float, copy=True)
        squeeze = x_out.ndim == 1
        if squeeze:
            x_out = x_out.reshape(1, -1)
        x_out[:, self.scaled_indices] = x_out[:, self.scaled_indices] * self.std_ + self.mean_
        return x_out[0] if squeeze else x_out

    def to_dict(self) -> dict[str, Any]:
        if self.mean_ is None or self.std_ is None:
            raise RuntimeError("Cannot serialize an unfitted FeatureScaler.")
        return {
            "scaled_indices": list(self.scaled_indices),
            "mean": self.mean_.tolist(),
            "std": self.std_.tolist(),
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> "FeatureScaler":
        scaler = cls(scaled_indices=tuple(int(i) for i in data["scaled_indices"]))
        scaler.mean_ = np.asarray(data["mean"], dtype=float)
        scaler.std_ = np.asarray(data["std"], dtype=float)
        return scaler


class TargetScaler:
    """Min-Max target scaler mapping hourly demand onto [0, 1] for stable NN training."""

    def __init__(self) -> None:
        self.min_: Optional[float] = None
        self.max_: Optional[float] = None

    def fit(self, y: np.ndarray) -> "TargetScaler":
        """Compute training target min and max bounds."""
        y_arr = np.asarray(y, dtype=float)
        self.min_ = float(np.min(y_arr))
        self.max_ = float(np.max(y_arr))
        if np.isclose(self.max_, self.min_):
            raise ValueError("Target variable has zero variance and cannot be scaled.")
        return self

    def transform(self, y: np.ndarray) -> np.ndarray:
        """Scale raw bike counts into [0, 1] using training bounds."""
        if self.min_ is None or self.max_ is None:
            raise RuntimeError("TargetScaler must be fit before calling transform.")
        y_arr = np.asarray(y, dtype=float)
        return (y_arr - self.min_) / (self.max_ - self.min_)

    def inverse_transform(
        self,
        y_scaled: np.ndarray,
        clip_non_negative: bool = True,
    ) -> np.ndarray:
        """Restore scaled predictions back to hourly bike counts."""
        if self.min_ is None or self.max_ is None:
            raise RuntimeError("TargetScaler must be fit before calling inverse_transform.")
        y_raw = np.asarray(y_scaled, dtype=float) * (self.max_ - self.min_) + self.min_
        if clip_non_negative:
            y_raw = np.maximum(0.0, y_raw)
        return y_raw

    def to_dict(self) -> dict[str, float]:
        if self.min_ is None or self.max_ is None:
            raise RuntimeError("Cannot serialize an unfitted TargetScaler.")
        return {"min": self.min_, "max": self.max_}

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> "TargetScaler":
        scaler = cls()
        scaler.min_ = float(data["min"])
        scaler.max_ = float(data["max"])
        return scaler


class DataPreprocessor:
    """Stateful feature encoder and train-only scaler with JSON persistence.

    Produces a deterministic 15-feature numeric matrix:
        [0..6]   Standardized continuous weather features (7)
        [7..8]   Cyclical hour encoding: sin(2*pi*h/24), cos(2*pi*h/24) (2)
        [9..12]  Fixed-order season one-hot encoding: Winter, Spring, Summer, Autumn (4)
        [13..14] Binary flags: is_holiday, is_functioning_day (2)
    """

    def __init__(self) -> None:
        self.feature_names: tuple[str, ...] = FEATURE_NAMES
        continuous_indices = tuple(range(len(CONTINUOUS_WEATHER_FEATURES)))
        self.feature_scaler = FeatureScaler(scaled_indices=continuous_indices)
        self.target_scaler = TargetScaler()
        self.is_fitted: bool = False

    @staticmethod
    def encode_dataframe(df: pd.DataFrame) -> np.ndarray:
        """Convert a canonical bike-sharing DataFrame into an unscaled (N, 15) matrix."""
        n_rows = len(df)
        features = np.zeros((n_rows, len(FEATURE_NAMES)), dtype=float)

        # 1. Continuous weather features (indices 0..6)
        for idx, col in enumerate(CONTINUOUS_WEATHER_FEATURES):
            features[:, idx] = df[col].to_numpy(dtype=float)

        # 2. Cyclical hour encoding (indices 7..8)
        hours = df["hour"].to_numpy(dtype=float)
        angles = 2.0 * np.pi * hours / 24.0
        offset = len(CONTINUOUS_WEATHER_FEATURES)
        features[:, offset] = np.sin(angles)
        features[:, offset + 1] = np.cos(angles)

        # 3. Season one-hot encoding in fixed order (indices 9..12)
        season_offset = offset + len(CYCLICAL_TIME_FEATURES)
        seasons = df["season"].astype(str).str.strip()
        for idx, category in enumerate(SEASON_CATEGORIES):
            features[:, season_offset + idx] = (seasons == category).to_numpy(dtype=float)

        # 4. Binary categorical flags (indices 13..14)
        binary_offset = season_offset + len(SEASON_CATEGORIES)
        holiday_vals = df["holiday"].astype(str).str.strip().str.lower()
        func_vals = df["functioning_day"].astype(str).str.strip().str.lower()
        features[:, binary_offset] = (holiday_vals == "holiday").to_numpy(dtype=float)
        features[:, binary_offset + 1] = (func_vals == "yes").to_numpy(dtype=float)

        return features

    def fit(self, train_df: pd.DataFrame) -> "DataPreprocessor":
        """Fit feature and target scalers strictly on the training DataFrame."""
        x_raw = self.encode_dataframe(train_df)
        y_raw = train_df["rented_bike_count"].to_numpy(dtype=float).reshape(-1, 1)
        self.feature_scaler.fit(x_raw)
        self.target_scaler.fit(y_raw)
        self.is_fitted = True
        return self

    def transform_features(self, df: pd.DataFrame) -> np.ndarray:
        """Encode and scale features from a DataFrame into shape (N, 15)."""
        if not self.is_fitted:
            raise RuntimeError("DataPreprocessor must be fit before calling transform_features.")
        x_raw = self.encode_dataframe(df)
        return self.feature_scaler.transform(x_raw)

    def transform_record(self, record: Mapping[str, Any]) -> np.ndarray:
        """Encode and scale a single raw observation dictionary into shape (1, 15).

        Handy for real-time inference in ``neuro_fuzzy.py`` and CLI demos in ``main.py``.
        Expected keys: ``hour``, ``temperature``, ``humidity``, ``wind_speed``,
        ``visibility``, ``solar_radiation``, ``rainfall``, ``snowfall``,
        ``season`` (Winter/Spring/Summer/Autumn), ``holiday`` (Holiday/No Holiday),
        and ``functioning_day`` (Yes/No).
        """
        if not self.is_fitted:
            raise RuntimeError("DataPreprocessor must be fit before calling transform_record.")
        normalized = {_normalize_column_name(k): v for k, v in record.items()}
        single_df = pd.DataFrame([normalized])
        return self.transform_features(single_df)

    def transform_target(self, y: np.ndarray) -> np.ndarray:
        """Scale raw target bike counts into shape (N, 1) in [0, 1]."""
        if not self.is_fitted:
            raise RuntimeError("DataPreprocessor must be fit before calling transform_target.")
        y_col = np.asarray(y, dtype=float).reshape(-1, 1)
        return self.target_scaler.transform(y_col)

    def inverse_transform_target(
        self,
        y_scaled: np.ndarray,
        clip_non_negative: bool = True,
    ) -> np.ndarray:
        """Convert scaled NN outputs back into hourly bike counts."""
        if not self.is_fitted:
            raise RuntimeError("DataPreprocessor must be fit before calling inverse_transform_target.")
        return self.target_scaler.inverse_transform(
            y_scaled, clip_non_negative=clip_non_negative
        )

    def to_dict(self) -> dict[str, Any]:
        if not self.is_fitted:
            raise RuntimeError("Cannot serialize an unfitted DataPreprocessor.")
        return {
            "feature_names": list(self.feature_names),
            "continuous_weather_features": list(CONTINUOUS_WEATHER_FEATURES),
            "season_categories": list(SEASON_CATEGORIES),
            "feature_scaler": self.feature_scaler.to_dict(),
            "target_scaler": self.target_scaler.to_dict(),
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> "DataPreprocessor":
        preprocessor = cls()
        preprocessor.feature_names = tuple(data["feature_names"])
        preprocessor.feature_scaler = FeatureScaler.from_dict(data["feature_scaler"])
        preprocessor.target_scaler = TargetScaler.from_dict(data["target_scaler"])
        preprocessor.is_fitted = True
        return preprocessor

    def save(self, filepath: PathLike = DEFAULT_PREPROCESSOR_PATH) -> Path:
        """Persist fitted scaler statistics and feature schema to a JSON file."""
        path = Path(filepath)
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("w", encoding="utf-8") as fh:
            json.dump(self.to_dict(), fh, indent=2)
        return path

    @classmethod
    def load(cls, filepath: PathLike = DEFAULT_PREPROCESSOR_PATH) -> "DataPreprocessor":
        """Reconstruct a fitted DataPreprocessor from a saved JSON file."""
        path = Path(filepath)
        with path.open("r", encoding="utf-8") as fh:
            data = json.load(fh)
        return cls.from_dict(data)


def _extract_metadata(df: pd.DataFrame) -> pd.DataFrame:
    """Extract aligned operational metadata required by Member 4 simulation & Member 5 plots."""
    return pd.DataFrame(
        {
            "date": df["date"].dt.strftime("%Y-%m-%d"),
            "hour": df["hour"].astype(int),
            "season": df["season"].astype(str),
            "is_holiday": (df["holiday"].str.lower() == "holiday").astype(int),
            "is_functioning_day": (df["functioning_day"].str.lower() == "yes").astype(int),
            "actual_demand": df["rented_bike_count"].astype(float),
        }
    ).reset_index(drop=True)


@dataclass(frozen=True)
class DatasetBundle:
    """Container holding scaled arrays, raw targets, preprocessor, and split metadata.

    Array shapes follow standard ML conventions:
        - ``X_*``: ``(n_samples, 15)``
        - ``y_*`` and ``y_*_raw``: ``(n_samples, 1)``
    """

    X_train: np.ndarray
    y_train: np.ndarray
    y_train_raw: np.ndarray
    X_val: np.ndarray
    y_val: np.ndarray
    y_val_raw: np.ndarray
    X_test: np.ndarray
    y_test: np.ndarray
    y_test_raw: np.ndarray
    feature_names: tuple[str, ...]
    preprocessor: DataPreprocessor
    train_metadata: pd.DataFrame
    val_metadata: pd.DataFrame
    test_metadata: pd.DataFrame

    @property
    def input_dim(self) -> int:
        return int(self.X_train.shape[1])

    def split_summary(self) -> dict[str, Any]:
        """Return row counts, day counts, and seasonal balance for each split."""
        summary: dict[str, Any] = {}
        for name, meta in (
            ("train", self.train_metadata),
            ("val", self.val_metadata),
            ("test", self.test_metadata),
        ):
            days_by_season = (
                meta.groupby("season")["date"].nunique().reindex(SEASON_CATEGORIES, fill_value=0).to_dict()
            )
            summary[name] = {
                "rows": int(len(meta)),
                "days": int(meta["date"].nunique()),
                "days_by_season": {k: int(v) for k, v in days_by_season.items()},
                "non_functioning_hours": int((meta["is_functioning_day"] == 0).sum()),
            }
        return summary


def prepare_datasets(
    filepath: PathLike = DEFAULT_RAW_DATA_PATH,
    train_ratio: float = 0.70,
    val_ratio: float = 0.15,
    test_ratio: float = 0.15,
    random_seed: int = 42,
    save_preprocessor_path: Optional[PathLike] = None,
) -> DatasetBundle:
    """Run the full preprocessing pipeline from raw CSV to ready-to-train arrays.

    Args:
        filepath: Path to ``SeoulBikeData.csv``.
        train_ratio: Fraction of days per season for training.
        val_ratio: Fraction of days per season for validation.
        test_ratio: Fraction of days per season for testing.
        random_seed: Seed for deterministic whole-day seasonal splitting.
        save_preprocessor_path: Optional JSON output path to persist scalers.

    Returns:
        Populated :class:`DatasetBundle`.
    """
    raw_df = load_raw_data(filepath)
    train_df, val_df, test_df = split_by_day_seasonal(
        raw_df,
        train_ratio=train_ratio,
        val_ratio=val_ratio,
        test_ratio=test_ratio,
        random_seed=random_seed,
    )

    preprocessor = DataPreprocessor().fit(train_df)

    X_train = preprocessor.transform_features(train_df)
    X_val = preprocessor.transform_features(val_df)
    X_test = preprocessor.transform_features(test_df)

    y_train_raw = train_df["rented_bike_count"].to_numpy(dtype=float).reshape(-1, 1)
    y_val_raw = val_df["rented_bike_count"].to_numpy(dtype=float).reshape(-1, 1)
    y_test_raw = test_df["rented_bike_count"].to_numpy(dtype=float).reshape(-1, 1)

    y_train = preprocessor.transform_target(y_train_raw)
    y_val = preprocessor.transform_target(y_val_raw)
    y_test = preprocessor.transform_target(y_test_raw)

    if save_preprocessor_path is not None:
        preprocessor.save(save_preprocessor_path)

    return DatasetBundle(
        X_train=X_train,
        y_train=y_train,
        y_train_raw=y_train_raw,
        X_val=X_val,
        y_val=y_val,
        y_val_raw=y_val_raw,
        X_test=X_test,
        y_test=y_test,
        y_test_raw=y_test_raw,
        feature_names=preprocessor.feature_names,
        preprocessor=preprocessor,
        train_metadata=_extract_metadata(train_df),
        val_metadata=_extract_metadata(val_df),
        test_metadata=_extract_metadata(test_df),
    )


if __name__ == "__main__":
    bundle = prepare_datasets(save_preprocessor_path=DEFAULT_PREPROCESSOR_PATH)
    print("Dataset prepared successfully.")
    print(f"Input dim: {bundle.input_dim} -> {list(bundle.feature_names)}")
    print(json.dumps(bundle.split_summary(), indent=2))
