"""Shared input checks for predictors that train on feature columns."""

from __future__ import annotations

from collections.abc import Sequence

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
