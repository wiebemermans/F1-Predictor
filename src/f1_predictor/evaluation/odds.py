"""Scores for the Monte Carlo odds: Brier score, calibration, a reference forecast and the rule.

Pure functions on small frames; there is no file I/O and no model fitting here. A *probabilities*
frame has one column per event (`PROBABILITY`) and an *outcomes* frame has the boolean columns
`win`, `podium` and `top10`; both share the index of the race rows.

The outcomes come from the official `finish_position` (retirements keep their back-of-field
position, as in all metrics except the position score). The odds are scored per race and pooled
per period into a reliability table, always against the `qualifying_lookup` reference.
"""

from __future__ import annotations

import math
from collections.abc import Iterable, Sequence

import numpy as np
import pandas as pd

from f1_predictor.models.odds import EVENTS

from .model_selection import HOLDOUT_FIRST_SEASON, VALIDATION_LAST_SEASON

PROBABILITY = {event: f"{event}_probability" for event in EVENTS}

REFERENCE = "qualifying_lookup"
# Pseudo-observations that pull the frequency of a qualifying position to the overall rate.
LOOKUP_PRIOR = 2.0
# The winner log loss uses at least this probability, so a winner with p = 0 costs about 9.2.
LOG_LOSS_FLOOR = 1e-4
RELIABILITY_BINS = (0.0, 0.02, 0.05, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0)
RELIABILITY_COLUMNS = [
    "event",
    "bin_lower",
    "bin_upper",
    "forecasts",
    "mean_probability",
    "observed_frequency",
]
# Candidate temperatures are the score spread times these, 21 steps of about 12%.
TEMPERATURE_MULTIPLIERS = tuple(float(m) for m in np.geomspace(0.1, 1.0, 21))
# The simplest first: it wins a tie in `select_odds`.
RETIREMENT_ORDER = ("none", "recent", "position")

RACE_SCORE_COLUMNS = [
    "brier_win",
    "brier_podium",
    "brier_top10",
    "brier_mean",
    "log_loss_win",
    "winner_probability",
]
SUMMARY_COLUMNS = [
    "period",
    "forecast",
    "races",
    *RACE_SCORE_COLUMNS,
    *(f"calibration_error_{event}" for event in EVENTS),
    "delta_brier_mean",
    "delta_brier_mean_se",
]

_PROBABILITY_COLUMNS = list(PROBABILITY.values())
_EVENT_COLUMNS = list(EVENTS)


def event_outcomes(race: pd.DataFrame) -> pd.DataFrame:
    """Boolean outcomes per driver from the official `finish_position`.

    `win` is position 1, `podium` position <= 3 and `top10` position <= 10. Everyone counts,
    also retirements and disqualified drivers, with the position they were given. The column
    must be present, numeric and complete; the index of `race` is kept.
    """
    if "finish_position" not in race.columns:
        raise ValueError("The race lacks the column finish_position")
    position = pd.to_numeric(race["finish_position"], errors="raise")
    if position.isna().any():
        raise ValueError("finish_position is incomplete: every driver needs an official position")
    return pd.DataFrame(
        {event: position <= places for event, places in EVENTS.items()}, index=race.index
    )


def _check_frames(probabilities: pd.DataFrame, outcomes: pd.DataFrame) -> None:
    missing = set(_PROBABILITY_COLUMNS).difference(probabilities.columns)
    if missing:
        raise ValueError(f"Probabilities lack columns: {sorted(missing)}")
    missing = set(_EVENT_COLUMNS).difference(outcomes.columns)
    if missing:
        raise ValueError(f"Outcomes lack columns: {sorted(missing)}")
    if len(probabilities) != len(outcomes) or not probabilities.index.equals(outcomes.index):
        raise ValueError("Probabilities and outcomes must have the same index")
    values = probabilities[_PROBABILITY_COLUMNS].to_numpy(dtype="float64")
    if not np.isfinite(values).all() or (values < 0).any() or (values > 1).any():
        raise ValueError("Probabilities must be finite and between 0 and 1")


def odds_race_scores(probabilities: pd.DataFrame, outcomes: pd.DataFrame) -> dict[str, float | int]:
    """Scores of one race: Brier per event, their mean and the winner log loss.

    - `drivers`: the number of drivers.
    - `brier_<event>`: the mean over the race's drivers of (p − y)², with y = 1 if the event
      happened to the driver and 0 otherwise.
    - `brier_mean`: the mean of the three Brier scores.
    - `winner_probability`: the probability given to the actual winner.
    - `log_loss_win`: `−ln max(winner_probability, LOG_LOSS_FLOOR)`.

    Exactly one driver must have won, and both frames need the same index.
    """
    _check_frames(probabilities, outcomes)
    wins = outcomes["win"].to_numpy(dtype=bool)
    if wins.sum() != 1:
        raise ValueError(f"A race needs exactly one winner, found {int(wins.sum())}")
    scores: dict[str, float | int] = {"drivers": len(outcomes)}
    for event in EVENTS:
        p = probabilities[PROBABILITY[event]].to_numpy(dtype="float64")
        y = outcomes[event].to_numpy(dtype="float64")
        scores[f"brier_{event}"] = float(np.mean((p - y) ** 2))
    scores["brier_mean"] = float(np.mean([scores[f"brier_{event}"] for event in EVENTS]))
    winner = float(probabilities[PROBABILITY["win"]].to_numpy(dtype="float64")[wins][0])
    scores["log_loss_win"] = -math.log(max(winner, LOG_LOSS_FLOOR))
    scores["winner_probability"] = winner
    return scores


def reliability_table(probabilities: pd.DataFrame, outcomes: pd.DataFrame) -> pd.DataFrame:
    """Forecasts, mean predicted probability and observed frequency per event and bin.

    Pooled over all given rows (one or many races). The bins are `RELIABILITY_BINS`, left-closed
    `[lower, upper)`; the last bin also holds 1.0. Every event has every bin, so the shape is
    fixed: an empty bin has `forecasts = 0` and NaN for both means.
    """
    _check_frames(probabilities, outcomes)
    edges = np.asarray(RELIABILITY_BINS, dtype="float64")
    rows = []
    for event in EVENTS:
        p = probabilities[PROBABILITY[event]].to_numpy(dtype="float64")
        y = outcomes[event].to_numpy(dtype="float64")
        # Inner edges only, so 0.0 falls in the first and 1.0 in the last bin.
        bins = np.searchsorted(edges[1:-1], p, side="right")
        for index in range(len(edges) - 1):
            in_bin = bins == index
            count = int(in_bin.sum())
            rows.append(
                {
                    "event": event,
                    "bin_lower": float(edges[index]),
                    "bin_upper": float(edges[index + 1]),
                    "forecasts": count,
                    "mean_probability": float(p[in_bin].mean()) if count else math.nan,
                    "observed_frequency": float(y[in_bin].mean()) if count else math.nan,
                }
            )
    return pd.DataFrame.from_records(rows, columns=RELIABILITY_COLUMNS)


def calibration_error(table: pd.DataFrame) -> dict[str, float]:
    """Per event `Σ_bins (n_b / N) · |observed − mean predicted|` over the non-empty bins.

    `N` is the number of forecasts of the event in the table; an event without forecasts
    gives NaN.
    """
    missing = set(RELIABILITY_COLUMNS).difference(table.columns)
    if missing:
        raise ValueError(f"Reliability table lacks columns: {sorted(missing)}")
    errors = {}
    for event in EVENTS:
        bins = table.loc[(table["event"] == event) & (table["forecasts"] > 0)]
        total = bins["forecasts"].sum()
        if total == 0:
            errors[event] = math.nan
            continue
        gap = (bins["observed_frequency"] - bins["mean_probability"]).abs()
        errors[event] = float((bins["forecasts"] / total * gap).sum())
    return errors


def qualifying_lookup_odds(train: pd.DataFrame, race: pd.DataFrame) -> pd.DataFrame:
    """The reference forecast: how often each qualifying position led to each event.

    From the rows of `train` (earlier races only; `quali_position` and `finish_position`), per
    qualifying position `n` rows and `k` with the event. A missing `quali_position` is a bucket
    of its own. With `b` the share of all train rows that had the event, the probability of a
    position is `(k + LOOKUP_PRIOR·b) / (n + LOOKUP_PRIOR)`; a position that never occurred in
    `train` gets `b`.

    Per race and event the probabilities are then scaled to add up to `min(places, len(race))`
    and capped at 1, in one pass. After capping, the sum can be a bit lower than the target.
    Returns the probabilities frame with the index of `race`.
    """
    for name, frame in (("train", train), ("race", race)):
        if "quali_position" not in frame.columns:
            raise ValueError(f"{name} lacks the column quali_position")
    if train.empty:
        raise ValueError("The lookup needs at least one earlier race in train")
    if race.empty:
        raise ValueError("The race has no drivers")
    train_outcomes = event_outcomes(train)
    train_bucket = pd.to_numeric(train["quali_position"], errors="raise").fillna(-1.0)
    race_bucket = pd.to_numeric(race["quali_position"], errors="raise").fillna(-1.0)

    probabilities = pd.DataFrame(index=race.index, dtype="float64")
    for event, places in EVENTS.items():
        happened = train_outcomes[event].astype("float64").reset_index(drop=True)
        base_rate = float(happened.mean())
        grouped = happened.groupby(train_bucket.reset_index(drop=True))
        rate = (grouped.sum() + LOOKUP_PRIOR * base_rate) / (grouped.count() + LOOKUP_PRIOR)
        raw = race_bucket.map(rate).fillna(base_rate).astype("float64")
        total = float(raw.sum())
        if total <= 0:
            raise ValueError(
                f"The lookup gives no probability for {event}: train has no such event"
            )
        scaled = raw * (min(places, len(race)) / total)
        probabilities[PROBABILITY[event]] = scaled.clip(upper=1.0)
    return probabilities


def _period_masks(season: pd.Series) -> dict[str, pd.Series]:
    return {
        "validation": season <= VALIDATION_LAST_SEASON,
        "holdout": season >= HOLDOUT_FIRST_SEASON,
        "all": pd.Series(True, index=season.index),
    }


def _check_columns(frame: pd.DataFrame, required: Iterable[str], name: str) -> None:
    missing = set(required).difference(frame.columns)
    if missing:
        raise ValueError(f"{name} lacks columns: {sorted(missing)}")


def _forecast_reliability(rows: pd.DataFrame) -> pd.DataFrame:
    return reliability_table(
        rows[_PROBABILITY_COLUMNS].reset_index(drop=True),
        rows[_EVENT_COLUMNS].astype(bool).reset_index(drop=True),
    )


def summarize_odds_backtest(
    per_race: pd.DataFrame, per_driver: pd.DataFrame, reference: str = REFERENCE
) -> pd.DataFrame:
    """Mean scores per period and forecast, plus the paired Brier difference with the reference.

    The periods are `validation` (season <= `VALIDATION_LAST_SEASON`), `holdout` (season >=
    `HOLDOUT_FIRST_SEASON`) and `all`; a period without races is skipped. Per forecast:
    `races`, the means over the races of the Brier scores, the winner log loss and the winner
    probability, and the calibration error per event from the reliability table of the
    forecast's `per_driver` rows. `delta_brier_mean` is the per-race mean of
    (`brier_mean` forecast − reference), negative is better, and `delta_brier_mean_se` its
    standard error `std(ddof=1) / sqrt(races)` (`None` with one race). The reference has
    delta 0. Every forecast must have been scored on exactly the same races as the reference.
    """
    _check_columns(
        per_race, ["forecast", "season", "round", *RACE_SCORE_COLUMNS], "per_race results"
    )
    _check_columns(
        per_driver,
        ["forecast", "season", *_PROBABILITY_COLUMNS, *_EVENT_COLUMNS],
        "per_driver rows",
    )
    if reference not in set(per_race["forecast"]):
        raise ValueError(f"Reference forecast is missing from the results: {reference}")

    keys = ["season", "round"]
    rows = []
    for period, mask in _period_masks(per_race["season"]).items():
        races = per_race.loc[mask]
        if races.empty:
            continue
        driver_rows = per_driver.loc[_period_masks(per_driver["season"])[period]]
        reference_brier = races.loc[races["forecast"] == reference].set_index(keys)["brier_mean"]
        if not reference_brier.index.is_unique:
            raise ValueError(f"{reference} was scored more than once on the same race")
        for forecast, scores in races.groupby("forecast", sort=False):
            brier = scores.set_index(keys)["brier_mean"]
            if not brier.index.is_unique or set(brier.index) != set(reference_brier.index):
                raise ValueError(
                    f"{forecast} was not scored on exactly the same races as {reference}"
                )
            difference = brier - reference_brier.reindex(brier.index)
            count = len(difference)
            errors = calibration_error(
                _forecast_reliability(driver_rows.loc[driver_rows["forecast"] == forecast])
            )
            rows.append(
                {
                    "period": period,
                    "forecast": forecast,
                    "races": count,
                    **scores[RACE_SCORE_COLUMNS].astype("float64").mean().to_dict(),
                    **{f"calibration_error_{event}": error for event, error in errors.items()},
                    "delta_brier_mean": float(difference.mean()),
                    "delta_brier_mean_se": (
                        float(difference.std(ddof=1) / math.sqrt(count)) if count > 1 else None
                    ),
                }
            )
    return pd.DataFrame.from_records(rows, columns=SUMMARY_COLUMNS)


def reliability_by_period(per_driver: pd.DataFrame) -> pd.DataFrame:
    """The reliability table per period and forecast (periods as in `summarize_odds_backtest`).

    Columns: `period, forecast, event, bin_lower, bin_upper, forecasts, mean_probability,
    observed_frequency`. A period without rows is skipped.
    """
    _check_columns(
        per_driver,
        ["forecast", "season", *_PROBABILITY_COLUMNS, *_EVENT_COLUMNS],
        "per_driver rows",
    )
    frames = []
    for period, mask in _period_masks(per_driver["season"]).items():
        rows = per_driver.loc[mask]
        for forecast, forecast_rows in rows.groupby("forecast", sort=False):
            table = _forecast_reliability(forecast_rows)
            frames.append(table.assign(period=period, forecast=forecast))
    columns = ["period", "forecast", *RELIABILITY_COLUMNS]
    if not frames:
        return pd.DataFrame(columns=columns)
    return pd.concat(frames, ignore_index=True)[columns]


def score_spread(scores_per_race: Iterable[Sequence[float]]) -> float:
    """The mean over races of the within-race standard deviation (ddof=0) of the scores.

    This is the scale σ of the model scores; the candidate temperatures are multiples of it.
    The result must be finite and above 0.
    """
    with np.errstate(invalid="ignore"):  # infinite scores give NaN, rejected below
        spreads = [
            float(np.std(np.asarray(scores, dtype="float64"), ddof=0)) for scores in scores_per_race
        ]
    if not spreads:
        raise ValueError("score_spread needs the scores of at least one race")
    spread = float(np.mean(spreads))
    if not math.isfinite(spread) or spread <= 0:
        raise ValueError(f"The score spread must be finite and above 0, got {spread}")
    return spread


def temperature_candidates(spread: float) -> list[tuple[float, float]]:
    """`(multiplier, temperature)` for every multiplier in `TEMPERATURE_MULTIPLIERS`.

    The temperature is `spread × multiplier` rounded to 4 significant digits, so the config, the
    CSV and the JSON carry the same number.
    """
    if not math.isfinite(spread) or spread <= 0:
        raise ValueError(f"The score spread must be finite and above 0, got {spread}")
    return [(m, float(f"{spread * m:.4g}")) for m in TEMPERATURE_MULTIPLIERS]


def select_odds(tuning_summary: pd.DataFrame) -> tuple[float, str]:
    """The rule, fixed in advance: `(temperature, retirement)` with the lowest `brier_mean`.

    `brier_mean` is the validation mean over the three events, rounded to 9 decimals. On a tie
    the larger temperature wins, then the simpler retirement option (`RETIREMENT_ORDER`).
    """
    required = {"retirement", "multiplier", "temperature", "brier_mean"}
    missing = required.difference(tuning_summary.columns)
    if missing:
        raise ValueError(f"Odds tuning summary lacks columns: {sorted(missing)}")
    if tuning_summary.empty:
        raise ValueError("Odds tuning summary is empty")
    unknown = set(tuning_summary["retirement"]) - set(RETIREMENT_ORDER)
    if unknown:
        raise ValueError(f"Unknown retirement option(s): {sorted(unknown)}")
    if tuning_summary["brier_mean"].isna().any() or tuning_summary["temperature"].isna().any():
        raise ValueError("Odds tuning summary has missing brier_mean or temperature values")

    def key(row: pd.Series) -> tuple[float, float, int]:
        return (
            round(float(row["brier_mean"]), 9),
            -float(row["temperature"]),
            RETIREMENT_ORDER.index(row["retirement"]),
        )

    best = min((row for _, row in tuning_summary.iterrows()), key=key)
    return float(best["temperature"]), str(best["retirement"])


def is_edge_multiplier(multiplier: float) -> bool:
    """Whether `multiplier` is the first or last of `TEMPERATURE_MULTIPLIERS` (a grid edge)."""
    edges = (TEMPERATURE_MULTIPLIERS[0], TEMPERATURE_MULTIPLIERS[-1])
    return any(math.isclose(multiplier, edge, rel_tol=1e-6) for edge in edges)
