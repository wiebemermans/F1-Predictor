"""Elo predictor: rank the drivers by their combined driver + team Elo rating."""

from __future__ import annotations

from typing import Self

import pandas as pd

from f1_predictor.features.build import FeatureConfig
from f1_predictor.features.elo import EloParams, EloState, elo_state, race_strength

from .baselines import _rank_by, _validate_drivers


class EloPredictor:
    """Rank by the strength `D + T` (driver rating plus team rating) before the race.

    `fit` runs the ratings over all races of the training data (see `features/elo.py`); it reads
    raw columns only (`season`, `round`, `driver_id`, `constructor_id`, `finish_position`,
    `position_text`, `status`), so it works on the raw results and on the feature table. A race
    in a new season first applies the season reversion to a copy of the fitted ratings, exactly
    as the `elo` feature group does, so the prediction is the order of `elo_driver + elo_team`
    of that race. Equal strengths are sorted alphabetically on `driver_id`. The labels of the
    predicted race are not used. Default `params` are the configured defaults
    (`FeatureConfig().elo_params`).
    """

    def __init__(self, params: EloParams | None = None) -> None:
        self.params = params if params is not None else FeatureConfig().elo_params
        self._state: EloState | None = None

    def fit(self, train: pd.DataFrame) -> Self:
        self._state = elo_state(train, self.params)
        return self

    def _fitted_state(self) -> EloState:
        if self._state is None:
            raise RuntimeError("Call fit before predict")
        return self._state

    def _strength(self, race: pd.DataFrame) -> pd.Series:
        _validate_drivers(race)
        state = self._fitted_state()
        for column in ("season", "constructor_id"):
            if column not in race or race[column].isna().any():
                raise ValueError(f"Race lacks a valid column: {column}")
        if race["season"].nunique() != 1:
            raise ValueError("A prediction must contain exactly one season")
        return race_strength(state, race, self.params)

    def predict(self, race: pd.DataFrame) -> pd.Series:
        strength = self._strength(race)
        return _rank_by(
            race.assign(_strength=strength), ["_strength", "driver_id"], ascending=[False, True]
        )

    def score(self, race: pd.DataFrame) -> pd.Series:
        """The strength `D + T` per driver, in Elo points: higher is better.

        Only the order and the differences between drivers mean something; the odds simulation
        (`models/odds.py`) divides them by a temperature. Same input checks as `predict`.
        """
        return self._strength(race)
