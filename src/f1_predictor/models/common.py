"""Shared input checks and recency weights for predictors that train on feature columns."""

from __future__ import annotations

import math
from collections.abc import Sequence
from typing import Any

import numpy as np
import pandas as pd

# A disqualification can still have a number as `position_text` in the source (e.g. 2023
# round 18: hamilton "19", leclerc "20"); such a driver is not classified.
NOT_CLASSIFIED_STATUSES = frozenset({"Disqualified", "Excluded"})

# The only value of the optional `label` hyperparameter; without it models train on the official
# finish position (see `training_rows`).
CLASSIFIED = "classified"


def classified_mask(race: pd.DataFrame) -> pd.Series:
    """True for classified drivers: `position_text` is a number and not a disqualification.

    Not classified are retirements ("R"), non-starters ("W"), disqualifications ("D", or
    status "Disqualified"/"Excluded") and other non-numeric codes. A driver who retired late
    but was still classified has a number and counts. Works for both status vocabularies,
    because only the disqualification statuses are used and those exist in both.
    """
    numeric = race["position_text"].astype("string").str.fullmatch(r"\d+", na=False)
    disqualified = race["status"].isin(NOT_CLASSIFIED_STATUSES)
    return (numeric & ~disqualified).astype(bool)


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


def check_label(value: Any) -> str:
    """Return `value` unchanged if it is a known training label; only "classified" is."""
    if value != CLASSIFIED:
        raise ValueError(f"label must be {CLASSIFIED!r} (or absent), got {value!r}")
    return value


def training_rows(train: pd.DataFrame, label: str | None) -> tuple[pd.DataFrame, pd.Series]:
    """The rows to train on and their target (a finish rank, lower is better).

    Without `label` these are all rows with the official `finish_position`, retirements included
    (`finish_target`). With `label="classified"` only the classified finishers are kept
    (`classified_mask`) and the target is their rank within the race, by `finish_position` and
    then `driver_id`, renumbered to 1..k. Retirements, non-starters and disqualifications
    otherwise teach the model a back-of-field position (a front-row starter who retired gets label
    ~18) that says nothing about pace; this keeps only the drivers that the position score also
    counts.

    Only the labels of the training rows are used, and those are earlier races, so nothing leaks
    from the predicted race. The target has the index of the kept rows.
    """
    if label is None:
        return train, finish_target(train)
    check_label(label)
    required = ["position_text", "status", "season", "round", "driver_id", "finish_position"]
    missing = [column for column in required if column not in train]
    if missing:
        raise ValueError(f"Training data lacks required columns: {missing}")
    if train.empty:
        raise ValueError("Cannot train on empty data")
    finish_target(train)  # finish_position must be known for every row
    rows = train.loc[classified_mask(train)]
    if rows.empty:
        raise ValueError("No classified finishers in the training data")
    if rows[["season", "round", "driver_id"]].isna().any().any():
        raise ValueError("season, round and driver_id must be complete in training data")
    ordered = rows.assign(_finish=pd.to_numeric(rows["finish_position"])).sort_values(
        ["season", "round", "_finish", "driver_id"], kind="stable"
    )
    target = ordered.groupby(["season", "round"], sort=False).cumcount() + 1
    return rows, target.reindex(rows.index).astype("int64")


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
