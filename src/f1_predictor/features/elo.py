"""Combined driver + team Elo rating, as a feature group (`elo`) and as the state of `EloPredictor`.

Every driver has a rating `D` and every team (lineage, see `team_lineage`) a rating `T`; both
start at `ELO_INITIAL`. The strength of a driver in a race is `s = D + T`: the car and the driver
together. After a race all classified drivers duel pairwise on their finishing order. Driver `i`
earns `wins_i` (the number of classified drivers behind) against `expected_i` (the sum of the Elo
win probabilities against every other classified driver, with the strengths from before the
race). The normalized surprise `(wins_i - expected_i) / (m - 1)` of the `m` classified drivers
moves the driver rating by `k_driver * surprise_i` and the rating of the team by `k_team` times
the summed surprise of its classified drivers. The update is simultaneous (all surprises use the
strengths from before the race) and zero-sum, so the mean rating stays `ELO_INITIAL`. Drivers
that are not classified (retired, not started, disqualified) keep their rating: a retirement
says little about pace. At a season start every rating moves a fraction `reversion` back to
`ELO_INITIAL` (cars and line-ups change over the winter).

A race only enters the ratings after it was run, so the ratings of race N use only the races
before N; of race N itself only the entry list and the teams are used (known after
qualifying). The meaning of the features is described in `docs/features.md`.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any

import numpy as np
import pandas as pd

from f1_predictor.models.common import classified_mask

from .groups import _as_float, team_lineage

if TYPE_CHECKING:
    from .build import FeatureConfig

ELO_INITIAL = 1500.0
# A strength difference of `ELO_SCALE` points is a win probability of 10 to 1 (the chess scale).
ELO_SCALE = 400.0

ELO_COLUMNS = ["elo_driver", "elo_team", "elo_expected_share"]
# Raw columns of the results table that the rating needs.
ELO_REQUIRED_COLUMNS = (
    "season",
    "round",
    "driver_id",
    "constructor_id",
    "finish_position",
    "position_text",
    "status",
)


def check_k_factor(value: Any, name: str) -> None:
    """Raise a `ValueError` unless `value` is a finite number above 0 (a K-factor)."""
    if (
        isinstance(value, bool)
        or not isinstance(value, int | float)
        or not math.isfinite(value)
        or value <= 0
    ):
        raise ValueError(f"{name} must be a finite number above 0, got {value!r}")


def check_reversion(value: Any, name: str) -> None:
    """Raise a `ValueError` unless `value` is a finite number from 0 to 1 (a fraction)."""
    if (
        isinstance(value, bool)
        or not isinstance(value, int | float)
        or not math.isfinite(value)
        or not 0 <= value <= 1
    ):
        raise ValueError(f"{name} must be a finite number from 0 to 1, got {value!r}")


@dataclass(frozen=True)
class EloParams:
    """The four tunable numbers of the rating.

    `k_driver` and `k_team` scale how far one race moves a driver and a team rating.
    `reversion_driver` and `reversion_team` are the fraction of the distance to `ELO_INITIAL`
    that is lost at a season start (0 = keep everything, 1 = start again from `ELO_INITIAL`).
    """

    k_driver: float
    k_team: float
    reversion_driver: float
    reversion_team: float

    def __post_init__(self) -> None:
        check_k_factor(self.k_driver, "k_driver")
        check_k_factor(self.k_team, "k_team")
        check_reversion(self.reversion_driver, "reversion_driver")
        check_reversion(self.reversion_team, "reversion_team")


def _revert(ratings: dict[str, float], reversion: float) -> None:
    for key, rating in ratings.items():
        ratings[key] = ELO_INITIAL + (1.0 - reversion) * (rating - ELO_INITIAL)


def _win_probabilities(strength: np.ndarray) -> np.ndarray:
    """Matrix `p[i, j]`: the Elo probability that `i` beats `j`; the diagonal is 0."""
    probabilities = 1.0 / (1.0 + 10.0 ** ((strength[None, :] - strength[:, None]) / ELO_SCALE))
    np.fill_diagonal(probabilities, 0.0)
    return probabilities


def _expected_share(strength: np.ndarray) -> np.ndarray:
    """Mean win probability of every driver against the other drivers; 0.5 for a field of one."""
    if len(strength) < 2:
        return np.full(len(strength), 0.5)
    return _win_probabilities(strength).sum(axis=1) / (len(strength) - 1)


@dataclass
class EloState:
    """The ratings after some races: `drivers` and `teams` (lineages) by id, and the last season.

    Drivers and teams that are not in the dicts have `ELO_INITIAL`. `season` is the season of
    the last race that was processed (`None` before any race).
    """

    drivers: dict[str, float] = field(default_factory=dict)
    teams: dict[str, float] = field(default_factory=dict)
    season: int | None = None

    def copy(self) -> EloState:
        return EloState(dict(self.drivers), dict(self.teams), self.season)

    def start_race(self, season: int, params: EloParams) -> None:
        """Move every rating back towards `ELO_INITIAL` if `season` is a new season (once)."""
        if self.season is not None and season != self.season:
            _revert(self.drivers, params.reversion_driver)
            _revert(self.teams, params.reversion_team)
        self.season = season

    def ratings(
        self, driver_ids: np.ndarray, lineages: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray]:
        """The driver ratings `D` and the team ratings `T` of the given drivers (default 1500)."""
        driver = np.array([self.drivers.get(key, ELO_INITIAL) for key in driver_ids], dtype=float)
        team = np.array([self.teams.get(key, ELO_INITIAL) for key in lineages], dtype=float)
        return driver, team

    def update(
        self,
        driver_ids: np.ndarray,
        lineages: np.ndarray,
        finish: np.ndarray,
        classified: np.ndarray,
        driver_rating: np.ndarray,
        team_rating: np.ndarray,
        params: EloParams,
    ) -> None:
        """Process the result of one race; all arrays have one entry per participant.

        `driver_rating` and `team_rating` are the ratings from before the race (`ratings`).
        Only the classified drivers duel, ordered by `finish` and then `driver_ids`. A race with
        fewer than two classified drivers (also a race without results yet) changes nothing.
        """
        drivers = np.flatnonzero(classified)
        count = len(drivers)
        if count < 2:
            return
        strength = driver_rating[drivers] + team_rating[drivers]
        order = np.lexsort((driver_ids[drivers], finish[drivers]))
        wins = np.empty(count)
        wins[order] = np.arange(count - 1, -1, -1)
        expected = _win_probabilities(strength).sum(axis=1)
        surprise = (wins - expected) / (count - 1)

        # Plain Python ids and floats in the state; every change uses the pre-race ratings.
        team_surprise: dict[str, float] = {}
        for team, value in zip(lineages[drivers].tolist(), surprise.tolist(), strict=True):
            team_surprise[team] = team_surprise.get(team, 0.0) + value
        for driver, value, rating in zip(
            driver_ids[drivers].tolist(),
            surprise.tolist(),
            driver_rating[drivers].tolist(),
            strict=True,
        ):
            self.drivers[driver] = rating + params.k_driver * value
        for team, value in team_surprise.items():
            self.teams[team] = self.teams.get(team, ELO_INITIAL) + params.k_team * value


def _text(values: pd.Series) -> np.ndarray:
    """Ids as a numpy string array (also for sorting)."""
    return np.asarray(values.astype(str), dtype=str)


def _process(df: pd.DataFrame, params: EloParams, pre_race: np.ndarray | None = None) -> EloState:
    """Walk through the races of `df` in chronological order and return the final state.

    With `pre_race` (an array of `len(df)` rows and the three `ELO_COLUMNS`) the pre-race values
    of every row are filled in, in the row order of `df`.
    """
    missing = [column for column in ELO_REQUIRED_COLUMNS if column not in df.columns]
    if missing:
        raise ValueError(f"Data lacks required columns for the Elo rating: {missing}")
    key_columns = ["season", "round", "driver_id", "constructor_id"]
    if df[key_columns].isna().any().any():
        raise ValueError("season, round, driver_id and constructor_id must be complete")
    if df.duplicated(["season", "round", "driver_id"]).any():
        raise ValueError("(season, round, driver_id) must be unique")

    state = EloState()
    if df.empty:
        return state
    table = df.reset_index(drop=True)
    race_number = table.groupby(["season", "round"], sort=True).ngroup()
    lineage = _text(team_lineage(table["constructor_id"], race_number))
    drivers = _text(table["driver_id"])
    finish = _as_float(table["finish_position"]).to_numpy()
    classified = classified_mask(table).to_numpy()
    seasons = table["season"].to_numpy()

    order = np.argsort(race_number.to_numpy(), kind="stable")
    sorted_race = race_number.to_numpy()[order]
    starts = np.flatnonzero(np.r_[True, sorted_race[1:] != sorted_race[:-1]])
    for start, end in zip(starts, np.r_[starts[1:], len(order)], strict=True):
        rows = order[start:end]
        state.start_race(int(seasons[rows[0]]), params)
        driver_rating, team_rating = state.ratings(drivers[rows], lineage[rows])
        if pre_race is not None:
            pre_race[rows, 0] = driver_rating
            pre_race[rows, 1] = team_rating
            pre_race[rows, 2] = _expected_share(driver_rating + team_rating)
        state.update(
            drivers[rows],
            lineage[rows],
            finish[rows],
            classified[rows],
            driver_rating,
            team_rating,
            params,
        )
    return state


def elo_pre_race(df: pd.DataFrame, params: EloParams) -> pd.DataFrame:
    """The ratings before every race, per row of `df` (same index and row order).

    `elo_driver` and `elo_team` are `D` and `T` of the driver and of the team's lineage;
    `elo_expected_share` is the mean probability that the driver beats each of the other
    participants of the race, from their strengths `D + T`. All participants count, classified
    or not: the entry list is known after qualifying. A field of one gives 0.5. Unknown drivers
    and teams start at `ELO_INITIAL`. Of race N only data of the races before N is used.
    """
    pre_race = np.empty((len(df), len(ELO_COLUMNS)))
    _process(df, params, pre_race)
    return pd.DataFrame(pre_race, index=df.index, columns=ELO_COLUMNS, dtype="float64")


def elo_state(df: pd.DataFrame, params: EloParams) -> EloState:
    """The ratings after the last race in `df`; the reversion of a later season is not applied."""
    return _process(df, params)


def race_strength(state: EloState, race: pd.DataFrame, params: EloParams) -> pd.Series:
    """The strength `D + T` before one race, per row of `race`; `state` is not changed.

    `race` has exactly one season, and its season (a new season applies the reversion to a copy
    of the state), `driver_id` and `constructor_id`; the results of the race are not used.
    """
    season = int(race["season"].iloc[0])
    state = state.copy()
    state.start_race(season, params)
    lineage = team_lineage(race["constructor_id"], pd.Series(0, index=race.index))
    driver_rating, team_rating = state.ratings(_text(race["driver_id"]), _text(lineage))
    return pd.Series(driver_rating + team_rating, index=race.index, dtype="float64")


def elo(df: pd.DataFrame, config: FeatureConfig) -> pd.DataFrame:
    """Feature group `elo`: the pre-race ratings, with the parameters of the feature config."""
    return elo_pre_race(df, config.elo_params)
