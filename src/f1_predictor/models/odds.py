"""Monte Carlo odds after qualifying: Plackett-Luce with retirements.

A race is simulated many times from the model scores (`score(race)` of a fitted model). In every
simulation each driver is not classified with a fixed probability (a retirement, non-starter or
disqualification), and the others finish in the order of their score plus Gumbel noise. The share
of simulations in which a driver wins, reaches the podium or the top 10 is the odds. The settings
(simulations, seed, temperature) make the output reproducible; the method and the choice of the
temperature are described in docs/model.md.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from numbers import Real

import numpy as np
import pandas as pd

from .common import classified_mask

SIMULATIONS = 20_000
SEED = 0
RETIREMENT_WINDOW = 40  # races
RETIREMENTS = ("recent", "none")
EVENTS = {"win": 1, "podium": 3, "top10": 10}  # event -> number of places
PROBABILITY_COLUMNS = [
    "win_probability",
    "podium_probability",
    "top10_probability",
    "not_classified_probability",
]


def _is_real(value: object) -> bool:
    return isinstance(value, Real) and not isinstance(value, bool | np.bool_)


def _check_temperature(temperature: object) -> float:
    if not _is_real(temperature) or not np.isfinite(temperature) or temperature <= 0:
        raise ValueError(f"temperature must be a finite number above 0, got {temperature!r}")
    return float(temperature)


@dataclass(frozen=True)
class OddsConfig:
    """Settings of the odds: the temperature and how the retirement chance is determined.

    The CLI reads it from the `odds` section of `config/config.yaml`. The temperature is chosen
    on the validation races by `f1 tune` (docs/model.md). `retirement` is `recent` (the share of
    not-classified drivers in the last `RETIREMENT_WINDOW` races, see
    `recent_not_classified_rate`) or `none` (nobody retires).
    """

    temperature: float
    retirement: str = "recent"

    def __post_init__(self) -> None:
        _check_temperature(self.temperature)
        if self.retirement not in RETIREMENTS:
            raise ValueError(
                f"retirement must be one of {list(RETIREMENTS)}, got {self.retirement!r}"
            )


def recent_not_classified_rate(train: pd.DataFrame, window: int = RETIREMENT_WINDOW) -> float:
    """Share of rows that are not classified over the last `window` races of `train`.

    Not classified is `classified_mask` false: a retirement, non-starter or disqualification
    (a late retirement with a numeric `position_text` still counts as classified). Races are
    ordered by (season, round); with fewer races than `window` all of them are used.

    `train` holds only races before the predicted race, so their labels are known at the
    prediction moment and nothing leaks.
    """
    if not isinstance(window, int) or isinstance(window, bool) or window < 1:
        raise ValueError(f"window must be a positive integer, got {window!r}")
    missing = {"season", "round", "position_text", "status"}.difference(train.columns)
    if missing:
        raise ValueError(f"Training data lacks required columns: {sorted(missing)}")
    if train.empty:
        raise ValueError("Training data is empty: no races to estimate the retirement rate from")
    if train[["season", "round"]].isna().any().any():
        raise ValueError("season and round must be complete in training data")

    races = (
        train[["season", "round"]].drop_duplicates().sort_values(["season", "round"]).tail(window)
    )
    in_window = pd.MultiIndex.from_frame(train[["season", "round"]]).isin(
        pd.MultiIndex.from_frame(races)
    )
    rows = train[in_window]
    return float((~classified_mask(rows)).mean())


def simulate_odds(
    driver_ids: Sequence[object],
    scores: Sequence[float],
    not_classified: Sequence[float],
    temperature: float,
    seed: Sequence[int],
    simulations: int = SIMULATIONS,
) -> pd.DataFrame:
    """Simulate a race and return each driver's chance of a win, a podium and the top 10.

    Per simulation a driver finishes by the key `score / temperature + Gumbel(0, 1)`, highest
    first, and with probability `not_classified[i]` the driver is not classified and finishes
    behind every classified driver (in the order of the same key among themselves). Gumbel noise
    gives the Plackett-Luce model: the chance that driver i finishes ahead of driver j is
    `sigma((s_i - s_j) / T)`, the logistic pairwise model that the `rank:pairwise` objective
    trains. The temperature T calibrates it. Only the order and the differences of the scores
    matter.

    All three probabilities come from the same simulations, so per driver
    win <= podium <= top 10, and the identities hold exactly: the win probabilities add up to 1,
    the podium probabilities to 3 and the top-10 probabilities to min(10, n). The Monte Carlo
    error is at most about 0.7 percentage points (2 standard errors at 50%) with 20,000
    simulations.

    The drivers are sorted by `driver_id` before drawing and the random stream is fixed by
    `seed`, so the row order cannot change the result and the same inputs give the same output.
    Returns the probabilities, unrounded, in the order of the input.
    """
    n = len(driver_ids)
    if n < 1:
        raise ValueError("Give at least one driver")
    if len(scores) != n or len(not_classified) != n:
        raise ValueError(
            "driver_ids, scores and not_classified must have the same length "
            f"(got {n}, {len(scores)} and {len(not_classified)})"
        )
    ids = [str(driver) for driver in driver_ids]
    if any(not driver for driver in ids):
        raise ValueError("driver_ids must not be empty")
    if len(set(ids)) != n:
        raise ValueError("driver_ids must be unique")
    score_array = np.asarray(scores, dtype=float)
    if not np.isfinite(score_array).all():
        raise ValueError("scores must be finite")
    p_array = np.asarray(not_classified, dtype=float)
    if not ((p_array >= 0) & (p_array <= 1)).all():  # also False for NaN
        raise ValueError("not_classified probabilities must be in [0, 1]")
    temperature = _check_temperature(temperature)
    with np.errstate(over="ignore"):
        scaled_scores = score_array / temperature
    if not np.isfinite(scaled_scores).all():
        raise ValueError("scores / temperature overflow: the temperature is too small")
    if not isinstance(simulations, int) or isinstance(simulations, bool) or simulations < 1:
        raise ValueError(f"simulations must be a positive integer, got {simulations!r}")
    seed_list = [int(value) for value in seed]
    if not seed_list:
        raise ValueError("seed must not be empty")

    order = np.argsort(np.asarray(ids), kind="stable")
    scores_sorted = scaled_scores[order]
    p_sorted = p_array[order]

    # Draw in a fixed order: the noise first, then the retirements.
    rng = np.random.default_rng(seed_list)
    u_noise = rng.random((simulations, n))
    u_retire = rng.random((simulations, n))
    # A uniform of exactly 0 would give -log(0); raise it to the smallest positive double.
    gumbel = -np.log(-np.log(np.maximum(u_noise, np.finfo(float).tiny)))
    key = scores_sorted + gumbel
    retired = u_retire < p_sorted

    # Retired drivers go behind every classified driver, whatever the scale of the keys: sort on
    # (retired, -key) instead of subtracting an offset, which loses precision for huge keys.
    finish_order = np.lexsort((-key, retired.astype(np.int8)), axis=1)
    places = np.argsort(finish_order, axis=1)  # 0-based place of every driver

    probabilities = np.empty((n, 3))
    for column, count in enumerate(EVENTS.values()):
        probabilities[order, column] = (places < count).mean(axis=0)
    return pd.DataFrame(
        {
            "driver_id": list(driver_ids),
            "win_probability": probabilities[:, 0],
            "podium_probability": probabilities[:, 1],
            "top10_probability": probabilities[:, 2],
        }
    )


def race_odds(
    scores: pd.Series, train: pd.DataFrame, race: pd.DataFrame, odds: OddsConfig
) -> pd.DataFrame:
    """The odds of one race: the four `PROBABILITY_COLUMNS` with the index of `race`.

    `scores` comes from `score(race)` of a model fitted on `train` (the races before `race`).
    The retirement chance is the same for every driver: `recent_not_classified_rate(train)` for
    `retirement="recent"`, 0 for `"none"`. The random stream is fixed by the season and round of
    the race (with `SEED`), so the same race gets the same odds in the backtest, in a
    retrospective prediction and in a re-run. Probabilities are unrounded.
    """
    if not scores.index.equals(race.index):
        raise ValueError("scores must have the same index as race")
    missing = {"season", "round", "driver_id"}.difference(race.columns)
    if missing:
        raise ValueError(f"Race lacks required columns: {sorted(missing)}")
    races = race[["season", "round"]].drop_duplicates()
    if len(races) != 1:
        raise ValueError(f"race must contain exactly one (season, round), got {len(races)}")
    season, round_number = (int(value) for value in races.iloc[0])

    rate = recent_not_classified_rate(train) if odds.retirement == "recent" else 0.0
    simulated = simulate_odds(
        race["driver_id"].tolist(),
        scores.to_numpy(dtype=float),
        [rate] * len(race),
        odds.temperature,
        (SEED, season, round_number),
    )
    result = simulated.drop(columns="driver_id").set_axis(race.index)
    result["not_classified_probability"] = rate
    return result[PROBABILITY_COLUMNS]
