"""Shared input checks and recency weights for predictors that train on feature columns."""

from __future__ import annotations

import math
from collections.abc import Sequence
from typing import Any

import numpy as np
import pandas as pd


def check_feature_columns(feature_columns: Sequence[str]) -> list[str]:
    """Return the feature columns as a list; an empty or duplicate list is invalid."""
    columns = list(feature_columns)
    if not columns:
        raise ValueError("Give at least one feature column")
    if len(set(columns)) != len(columns):
        raise ValueError("Feature columns must be unique")
    return columns


def feature_matrix(data: pd.DataFrame, feature_columns: list[str], label: str) -> pd.DataFrame:
    """Select the feature columns as float64; missing values stay NaN."""
    missing = set(feature_columns).difference(data.columns)
    if missing:
        raise ValueError(f"{label} lacks feature columns: {sorted(missing)}")
    return data[feature_columns].astype("float64")


def finish_target(train: pd.DataFrame) -> pd.Series:
    """The official finish position as training label; it must be known for every row."""
    if "finish_position" not in train:
        raise ValueError("Training data lacks required column: finish_position")
    if train.empty:
        raise ValueError("Cannot train on empty data")
    target = pd.to_numeric(train["finish_position"], errors="raise")
    if target.isna().any():
        raise ValueError("finish_position must be complete in training data")
    return target


def check_half_life(half_life: Any) -> Any:
    """Return `half_life` (in races) unchanged if it is a finite number above 0."""
    if (
        isinstance(half_life, bool)
        or not isinstance(half_life, int | float)
        or not math.isfinite(half_life)
        or half_life <= 0
    ):
        raise ValueError(f"half_life must be a finite number of races above 0, got {half_life!r}")
    return half_life


def check_threads(value: Any, name: str = "threads") -> int:
    """Return `value` unchanged if it is a whole number of at least 1 (a thread or worker count).

    The thread count is a runtime setting, not a hyperparameter: without `subsample` it does not
    change the predictions (see docs/model.md).
    """
    if isinstance(value, bool) or not isinstance(value, int) or value < 1:
        raise ValueError(f"{name} must be a whole number of at least 1, got {value!r}")
    return value


def race_ordinal(train: pd.DataFrame) -> pd.Series:
    """The chronological race number 0..G-1 per row, from `season` and `round`.

    Only needed for recency weights, so models without a half-life do not require these columns.
    """
    missing = {"season", "round"}.difference(train.columns)
    if missing:
        raise ValueError(f"Training data lacks required columns: {sorted(missing)}")
    if train[["season", "round"]].isna().any().any():
        raise ValueError("season and round must be complete in training data")
    return train.groupby(["season", "round"], sort=True).ngroup()


def recency_weights(ordinal: Sequence[float], half_life: float) -> np.ndarray:
    """Sample weights that halve for every `half_life` races before the latest one.

    `ordinal` is the race number per sample (or per race group). The weights are normalized to
    mean 1, so a regularization strength keeps its scale compared with unweighted training. They
    depend only on the position of a race within the training data: nothing leaks from later races.
    """
    ordinal = np.asarray(ordinal, dtype="float64")
    weights = 0.5 ** ((ordinal.max() - ordinal) / half_life)
    return weights / weights.mean()
