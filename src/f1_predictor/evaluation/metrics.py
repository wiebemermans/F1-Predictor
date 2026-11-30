"""Metrics for predicted race classifications."""

from __future__ import annotations

import numpy as np
import pandas as pd

METRIC_COLUMNS = [
    "mae_positions",
    "spearman",
    "winner_hit",
    "podium_overlap",
    "top10_overlap",
    "position_score",
]
# A disqualification can still have a number as `position_text` in the source (e.g. 2023
# round 18: hamilton "19", leclerc "20"); such a driver is not classified.
NOT_CLASSIFIED_STATUSES = frozenset({"Disqualified", "Excluded"})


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


def classified_ranks(race: pd.DataFrame, predicted_rank: pd.Series) -> pd.DataFrame:
    """Predicted and official rank within the classified drivers, both renumbered to 1..k.

    Index: the classified rows of `race`. Equal values are sorted on `driver_id`,
    as in `score_race`.
    """
    classified = race.loc[classified_mask(race), ["driver_id", "finish_position"]].assign(
        _predicted=pd.to_numeric(predicted_rank, errors="raise").reindex(race.index)
    )

    def _rank(column: str) -> pd.Series:
        order = classified.sort_values([column, "driver_id"], kind="stable")
        return pd.Series(range(1, len(order) + 1), index=order.index, dtype="int64")

    return pd.DataFrame(
        {"predicted_rank": _rank("_predicted"), "finish_rank": _rank("finish_position")},
        index=classified.index,
    )


def position_score(mae: float, k: int) -> float | None:
    """Position score `100 × (1 − MAE / MAE_random)`; 100 is perfect, 0 is as good as guessing.

    `MAE_random = (k² − 1) / (3k)` is the expected MAE of a random order of k
    drivers. A score below 0 is worse than guessing. With fewer than two drivers there is
    nothing to order: `None`.
    """
    if k < 2:
        return None
    return 100 * (1 - mae / ((k * k - 1) / (3 * k)))


def score_race(race: pd.DataFrame, predicted_rank: pd.Series) -> dict[str, float | int | None]:
    """Score one race; `predicted_rank` contains the unique predicted places 1..n.

    `position_score` counts only the classified drivers (`classified_mask`), renumbered to
    1..k within that group; all other metrics use the official position of everyone, also
    of retirements.
    """
    required = {"driver_id", "finish_position", "position_text", "status"}
    missing = required.difference(race.columns)
    if missing:
        raise ValueError(f"Race lacks required columns: {sorted(missing)}")
    if race.empty:
        raise ValueError("Cannot score an empty race")
    if race["driver_id"].isna().any() or race["driver_id"].duplicated().any():
        raise ValueError("driver_id must be unique and non-empty per race")
    if not predicted_rank.index.equals(race.index):
        raise ValueError("Predicted ranks must have the same index as the race")

    actual_rank = pd.to_numeric(race["finish_position"], errors="raise")
    prediction = pd.to_numeric(predicted_rank, errors="raise")
    if actual_rank.isna().any() or not np.isfinite(actual_rank.to_numpy(dtype=float)).all():
        raise ValueError("finish_position must have a finite value for every driver")
    if (actual_rank <= 0).any():
        raise ValueError("finish_position must be positive")
    if prediction.isna().any() or not np.isfinite(prediction.to_numpy(dtype=float)).all():
        raise ValueError("Predicted ranks must be finite values")
    actual_values = actual_rank.to_numpy(dtype=float)
    prediction_values = prediction.to_numpy(dtype=float)
    expected_ranks = np.arange(1, len(race) + 1, dtype=float)
    if not np.array_equal(np.sort(prediction_values), expected_ranks):
        raise ValueError("Predicted ranks must contain exactly the unique places 1..n")

    predicted_order = (
        pd.DataFrame({"driver_id": race["driver_id"].to_numpy(), "rank": prediction_values})
        .sort_values(["rank", "driver_id"], kind="stable")["driver_id"]
        .tolist()
    )
    actual_order = (
        pd.DataFrame({"driver_id": race["driver_id"].to_numpy(), "rank": actual_values})
        .sort_values(["rank", "driver_id"], kind="stable")["driver_id"]
        .tolist()
    )
    spearman = pd.Series(prediction_values).corr(pd.Series(actual_values), method="spearman")
    ranks = classified_ranks(race, prediction)
    classified_errors = (ranks["finish_rank"] - ranks["predicted_rank"]).abs()

    return {
        "mae_positions": float(np.abs(prediction_values - actual_values).mean()),
        "spearman": None if pd.isna(spearman) else float(spearman),
        "winner_hit": int(predicted_order[0] == actual_order[0]),
        "podium_overlap": len(set(predicted_order[:3]) & set(actual_order[:3])),
        "top10_overlap": len(set(predicted_order[:10]) & set(actual_order[:10])),
        "position_score": position_score(float(classified_errors.mean()), len(ranks)),
    }
