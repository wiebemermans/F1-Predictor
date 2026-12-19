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
RETIREMENTS = ("recent", "none", "position")
# Qualifying bands (first, last place, inclusive; None = open) of the `position` retirement
# chance, and the pseudo-rows of the overall rate that each band rate starts from. Fixed in code,
# not tuned: the bands follow the observed rates (about 9%, 15% and 21%) and 20 rows is about one
# race field.
QUALI_BANDS: tuple[tuple[int, int | None], ...] = ((1, 3), (4, 10), (11, None))
RETIREMENT_PRIOR = 20.0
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
    not-classified drivers in the last `RETIREMENT_WINDOW` races, the same for every driver, see
    `recent_not_classified_rate`), `none` (nobody retires) or `position` (a chance per driver
    that depends on the qualifying slot, see `position_not_classified_rates`).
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


def _quali_buckets(quali_position: pd.Series, label: str) -> np.ndarray:
    """The bucket of every qualifying position: a band of `QUALI_BANDS`, or the last one if missing.

    Returns integers 0..len(QUALI_BANDS): the index of the first band whose last place is not
    below the position, and `len(QUALI_BANDS)` for a missing position. A position below 1 is
    invalid.
    """
    values = pd.to_numeric(quali_position, errors="raise").to_numpy(dtype=float)
    present = ~np.isnan(values)
    if (values[present] < 1).any():
        raise ValueError(f"{label} quali_position must be at least 1 where it is known")
    buckets = np.full(len(values), len(QUALI_BANDS), dtype=int)
    # Inclusive upper bounds in order; an open band has no bound and takes the rest.
    unassigned = present.copy()
    for index, (_, last) in enumerate(QUALI_BANDS):
        in_band = unassigned if last is None else unassigned & (values <= last)
        buckets[in_band] = index
        unassigned &= ~in_band
    return buckets


def position_not_classified_rates(
    train: pd.DataFrame, race: pd.DataFrame, window: int = RETIREMENT_WINDOW
) -> pd.Series:
    """The chance of not being classified per driver of `race`, from the qualifying slot.

    `p_i = clip(level * RR(bucket_i), 0, 1)`:

    - `level` is `recent_not_classified_rate(train, window)`, the current overall level.
    - The bucket of a driver is a band of `QUALI_BANDS` on `quali_position` (never `grid`), or a
      bucket of its own when the qualifying position is missing.
    - `RR(bucket) = band_rate / overall`, the relative risk of the bucket. `overall` is the share
      of not-classified rows over all rows of `train` and `band_rate = (k + RETIREMENT_PRIOR *
      overall) / (n + RETIREMENT_PRIOR)` with `k` not-classified rows out of `n` rows in the
      bucket. The prior shrinks small buckets towards the overall rate; a bucket without rows
      gets relative risk 1, and so does everybody when `overall` is 0.

    The level is recent because the reliability of the field changes over the years, while the
    shape (who is at risk) is slow and needs many rows, so it uses all of `train`. Frequency
    weighted over the rows of `train`, the relative risks average to about 1, so on a typical
    field the mean chance stays close to `level`.

    Nothing leaks: `train` holds only races before the predicted race, so its labels are known,
    and of `race` only `quali_position` is read, which is known after qualifying. The labels of
    `race` itself are never used. Returns floats with the index of `race`.
    """
    missing = {"season", "round", "position_text", "status", "quali_position"}.difference(
        train.columns
    )
    if missing:
        raise ValueError(f"Training data lacks required columns: {sorted(missing)}")
    if "quali_position" not in race.columns:
        raise ValueError("Race lacks required columns: ['quali_position']")
    level = recent_not_classified_rate(train, window)  # also checks that train is usable

    not_classified = (~classified_mask(train)).to_numpy(dtype=float)
    overall = float(not_classified.mean())
    buckets = len(QUALI_BANDS) + 1
    train_bucket = _quali_buckets(train["quali_position"], "Training data")
    rows = np.bincount(train_bucket, minlength=buckets).astype(float)
    failures = np.bincount(train_bucket, weights=not_classified, minlength=buckets)
    if overall == 0:
        relative_risk = np.ones(buckets)
    else:
        band_rate = (failures + RETIREMENT_PRIOR * overall) / (rows + RETIREMENT_PRIOR)
        relative_risk = band_rate / overall

    race_bucket = _quali_buckets(race["quali_position"], "Race")
    rates = np.clip(level * relative_risk[race_bucket], 0.0, 1.0)
    return pd.Series(rates, index=race.index, dtype="float64")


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


def not_classified_rates(train: pd.DataFrame, race: pd.DataFrame, retirement: str) -> pd.Series:
    """The chance of not being classified per driver of `race` for a retirement option.

    `recent`: `recent_not_classified_rate(train)` for every driver; `none`: 0; `position`:
    `position_not_classified_rates(train, race)`. Floats with the index of `race`. The rates do
    not depend on the temperature, so the tuning computes them once per race and option.
    """
    if retirement not in RETIREMENTS:
        raise ValueError(f"retirement must be one of {list(RETIREMENTS)}, got {retirement!r}")
    if retirement == "position":
        return position_not_classified_rates(train, race)
    rate = recent_not_classified_rate(train) if retirement == "recent" else 0.0
    return pd.Series(rate, index=race.index, dtype="float64")


def odds_from_rates(
    scores: pd.Series, race: pd.DataFrame, rates: pd.Series, temperature: float
) -> pd.DataFrame:
    """The odds of one race for given per-driver rates: the four `PROBABILITY_COLUMNS`.

    The part of `race_odds` after the rates are known; `rates` has the index of `race`. The
    random stream is fixed by the season and round of the race (with `SEED`). Probabilities are
    unrounded and `not_classified_probability` is `rates`.
    """
    if not scores.index.equals(race.index) or not rates.index.equals(race.index):
        raise ValueError("scores and rates must have the same index as race")
    missing = {"season", "round", "driver_id"}.difference(race.columns)
    if missing:
        raise ValueError(f"Race lacks required columns: {sorted(missing)}")
    races = race[["season", "round"]].drop_duplicates()
    if len(races) != 1:
        raise ValueError(f"race must contain exactly one (season, round), got {len(races)}")
    season, round_number = (int(value) for value in races.iloc[0])

    simulated = simulate_odds(
        race["driver_id"].tolist(),
        scores.to_numpy(dtype=float),
        rates.to_numpy(dtype=float),
        temperature,
        (SEED, season, round_number),
    )
    result = simulated.drop(columns="driver_id").set_axis(race.index)
    result["not_classified_probability"] = rates.to_numpy(dtype=float)
    return result[PROBABILITY_COLUMNS]


def race_odds(
    scores: pd.Series, train: pd.DataFrame, race: pd.DataFrame, odds: OddsConfig
) -> pd.DataFrame:
    """The odds of one race: the four `PROBABILITY_COLUMNS` with the index of `race`.

    `scores` comes from `score(race)` of a model fitted on `train` (the races before `race`).
    The retirement chance follows `odds.retirement` (`not_classified_rates`): the same for every
    driver, `recent_not_classified_rate(train)`, for `"recent"`; 0 for `"none"`; and a chance per
    driver from the qualifying slot, `position_not_classified_rates(train, race)`, for
    `"position"`. The random stream is fixed by the season and round of the race (with `SEED`),
    so the same race gets the same odds in the backtest, in a retrospective prediction and in a
    re-run. Probabilities are unrounded.
    """
    if not scores.index.equals(race.index):
        raise ValueError("scores must have the same index as race")
    return odds_from_rates(
        scores, race, not_classified_rates(train, race, odds.retirement), odds.temperature
    )
