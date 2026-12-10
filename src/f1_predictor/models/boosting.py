"""Gradient boosting (XGBoost) behind the same `fit`/`predict` interface as the baselines."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any, Self

import numpy as np
import pandas as pd
import xgboost as xgb

from .baselines import _rank_by, _validate_drivers
from .common import (
    check_feature_columns,
    check_half_life,
    check_label,
    check_threads,
    feature_matrix,
    race_ordinal,
    recency_weights,
    training_rows,
)

# Conservative defaults. Deliberately no `subsample`: row sampling in XGBoost depends on the
# number of threads, so the same code gives different predictions per machine.
# Column sampling (`colsample_bytree`) does not have that problem.
DEFAULT_XGB_PARAMS: dict[str, Any] = {
    "max_depth": 3,
    "n_estimators": 300,
    "learning_rate": 0.05,
    "colsample_bytree": 0.8,
    "tree_method": "hist",
    "random_state": 0,
}

# XGBoost threads per model. On training sets this small (at most about 5,000 rows) 4 threads are
# faster than the default of all threads (docs/model.md); the count does not change predictions.
DEFAULT_XGB_THREADS = 4


class _XGBoostPredictor:
    """Common base: feature columns, parameters and interpretation.

    Missing feature values (NaN) are not imputed; XGBoost learns per split itself
    which side missing values go to.

    The optional parameter `half_life` (in races) is not an XGBoost parameter: it stays in
    `params`, but is only used for the recency weights in `fit` (see `recency_weights`).
    The optional parameter `label="classified"` is not an XGBoost parameter either: it trains on the
    classified finishers only, with their rank among the classified drivers as target (see
    `training_rows`); prediction is unchanged.

    `threads` is the number of XGBoost threads for fit and predict. It is a runtime setting, not a
    hyperparameter: it stays out of `params`, so model names, metadata and prediction JSON do not
    depend on it.
    """

    objective: str
    # Class default, so that a predictor pickled before `threads` existed still loads.
    threads: int = DEFAULT_XGB_THREADS

    def __init__(
        self, feature_columns: Sequence[str], *, threads: int = DEFAULT_XGB_THREADS, **params: Any
    ) -> None:
        self.feature_columns = check_feature_columns(feature_columns)
        if "objective" in params:
            raise ValueError(f"The objective is fixed at {self.objective}")
        if "n_jobs" in params:
            raise ValueError("Set the number of XGBoost threads with threads=, not n_jobs")
        if "half_life" in params:
            check_half_life(params["half_life"])
        if "label" in params:
            check_label(params["label"])
        self.threads = check_threads(threads)
        self.params: dict[str, Any] = {**DEFAULT_XGB_PARAMS, **params}
        self._model: xgb.XGBModel | None = None

    @property
    def _xgb_params(self) -> dict[str, Any]:
        params = {
            key: value for key, value in self.params.items() if key not in ("half_life", "label")
        }
        return {**params, "n_jobs": self.threads}

    def _fitted_model(self) -> xgb.XGBModel:
        if self._model is None:
            raise RuntimeError("Call fit before predict")
        return self._model

    def _race_scores(self, race: pd.DataFrame) -> np.ndarray:
        _validate_drivers(race)
        model = self._fitted_model()
        return model.predict(feature_matrix(race, self.feature_columns, "Race"))

    def feature_importance(self, data: pd.DataFrame) -> pd.DataFrame:
        """Share of the total gain and mean absolute SHAP value per feature over `data`.

        SHAP values come from XGBoost itself (`pred_contribs`, exact TreeSHAP) and are on the
        scale of the model output: predicted finish for the regressor, rank score for the ranker.
        """
        booster = self._fitted_model().get_booster()
        gain = booster.get_score(importance_type="total_gain")
        total_gain = sum(gain.values())
        features = feature_matrix(data, self.feature_columns, "Data")
        contributions = booster.predict(xgb.DMatrix(features), pred_contribs=True)[:, :-1]
        return pd.DataFrame(
            {
                "feature": self.feature_columns,
                "gain_share": [
                    gain.get(column, 0.0) / total_gain if total_gain > 0 else 0.0
                    for column in self.feature_columns
                ],
                "mean_abs_shap": np.abs(contributions).mean(axis=0),
            }
        )


class XGBRegressorPredictor(_XGBoostPredictor):
    """XGBoost regression on `finish_position`; a lower predicted finish gives a better rank.

    Equal predictions are sorted alphabetically on `driver_id`.
    """

    objective = "reg:squarederror"

    def fit(self, train: pd.DataFrame) -> Self:
        rows, target = training_rows(train, self.params.get("label"))
        features = feature_matrix(rows, self.feature_columns, "Training data")
        fit_params = {}
        if "half_life" in self.params:
            fit_params["sample_weight"] = recency_weights(
                race_ordinal(rows), self.params["half_life"]
            )
        self._model = xgb.XGBRegressor(objective=self.objective, **self._xgb_params).fit(
            features, target, **fit_params
        )
        return self

    def predict(self, race: pd.DataFrame) -> pd.Series:
        predicted_finish = self._race_scores(race)
        return _rank_by(
            race.assign(_predicted_finish=predicted_finish), ["_predicted_finish", "driver_id"]
        )

    def score(self, race: pd.DataFrame) -> pd.Series:
        """Minus the predicted finish per driver: higher is better.

        Only the order and the differences between drivers mean something; the odds simulation
        (`models/odds.py`) divides them by a temperature. Same input checks as `predict`.
        """
        predicted_finish = self._race_scores(race)
        return pd.Series(-np.asarray(predicted_finish, dtype=float), index=race.index)


class XGBRankerPredictor(_XGBoostPredictor):
    """XGBoost learning-to-rank (`rank:pairwise`) with one group per race.

    Label per race: number of participants minus `finish_position` (the winner gets the highest
    label, the last 0). A higher score gives a better rank; equal scores are sorted
    alphabetically on `driver_id`. With `label="classified"` the label is the number of classified
    finishers minus their rank among them.
    """

    objective = "rank:pairwise"

    def fit(self, train: pd.DataFrame) -> Self:
        rows, target = training_rows(train, self.params.get("label"))
        missing = {"season", "round", "driver_id"}.difference(rows.columns)
        if missing:
            raise ValueError(f"Training data lacks required columns: {sorted(missing)}")
        if rows[["season", "round", "driver_id"]].isna().any().any():
            raise ValueError("season, round and driver_id must be complete in training data")

        race_id = rows.groupby(["season", "round"], sort=True).ngroup()
        label = race_id.map(race_id.value_counts()) - target
        if (label < 0).any():
            raise ValueError("finish_position must not exceed the number of participants")
        # XGBoost requires rows sorted per group; within a race on driver_id, so that the
        # order of the input rows does not influence the model.
        order = np.lexsort((rows["driver_id"].astype(str).to_numpy(), race_id.to_numpy()))
        features = feature_matrix(rows.iloc[order], self.feature_columns, "Training data")
        fit_params = {}
        if "half_life" in self.params:
            # One weight per query group; after the sort above the groups run 0..G-1.
            fit_params["sample_weight"] = recency_weights(
                np.arange(race_id.nunique()), self.params["half_life"]
            )
        self._model = xgb.XGBRanker(objective=self.objective, **self._xgb_params).fit(
            features,
            label.iloc[order].astype("int64"),
            qid=race_id.iloc[order].to_numpy(),
            **fit_params,
        )
        return self

    def predict(self, race: pd.DataFrame) -> pd.Series:
        scores = self._race_scores(race)
        return _rank_by(
            race.assign(_score=scores), ["_score", "driver_id"], ascending=[False, True]
        )

    def score(self, race: pd.DataFrame) -> pd.Series:
        """The raw ranker score per driver: higher is better.

        Only the order and the differences between drivers mean something (the scale is
        arbitrary, and a score is not comparable between races); the odds simulation
        (`models/odds.py`) divides them by a temperature. Same input checks as `predict`.
        """
        return pd.Series(np.asarray(self._race_scores(race), dtype=float), index=race.index)


class XGBNDCGRankerPredictor(XGBRankerPredictor):
    """Like `XGBRankerPredictor`, but with `rank:ndcg`: errors at the top of the field weigh more.

    XGBoost uses an exponential gain (2^label − 1) by default, so the winner (label
    n − 1) counts far more than the back of the field. Labels must be smaller than 32; with
    at most 22 participants per race that is amply satisfied.
    """

    objective = "rank:ndcg"
