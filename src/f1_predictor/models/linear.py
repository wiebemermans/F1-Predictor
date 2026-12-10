"""Linear predictor: measuring instrument for feature groups and a linear model."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Self

import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.linear_model import Ridge
from sklearn.pipeline import Pipeline, make_pipeline
from sklearn.preprocessing import StandardScaler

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


class RidgeFeaturePredictor:
    """Ridge regression on `finish_position`; a lower predicted finish gives a better rank.

    Missing feature values are imputed with the median of the training data of the
    same fold, so the test race never influences the imputation or scaling.
    Equal predictions are sorted alphabetically on `driver_id`.

    With `half_life` (in races) recent races weigh more in the Ridge fit (see `recency_weights`);
    the imputer and the scaler stay unweighted.

    With `label="classified"` the model trains on the classified finishers only, with their rank
    among the classified drivers as target (see `training_rows`); prediction is unchanged.

    `threads` is accepted for the same call as with XGBoost, but not used: scikit-learn's Ridge
    has no thread setting (`f1 tune` caps the math-library threads per worker process).
    """

    def __init__(
        self,
        feature_columns: Sequence[str],
        alpha: float = 1.0,
        half_life: float | None = None,
        label: str | None = None,
        *,
        threads: int | None = None,
    ) -> None:
        self.feature_columns = check_feature_columns(feature_columns)
        self.alpha = alpha
        self.half_life = None if half_life is None else check_half_life(half_life)
        self.label = None if label is None else check_label(label)
        if threads is not None:
            check_threads(threads)
        self._pipeline: Pipeline | None = None

    def fit(self, train: pd.DataFrame) -> Self:
        rows, target = training_rows(train, self.label)
        fit_params = {}
        if self.half_life is not None:
            fit_params["ridge__sample_weight"] = recency_weights(race_ordinal(rows), self.half_life)
        self._pipeline = make_pipeline(
            SimpleImputer(strategy="median", keep_empty_features=True),
            StandardScaler(),
            Ridge(alpha=self.alpha),
        ).fit(feature_matrix(rows, self.feature_columns, "Training data"), target, **fit_params)
        return self

    def _fitted_pipeline(self) -> Pipeline:
        if self._pipeline is None:
            raise RuntimeError("Call fit before predict")
        return self._pipeline

    def predict(self, race: pd.DataFrame) -> pd.Series:
        _validate_drivers(race)
        pipeline = self._fitted_pipeline()
        predicted_finish = pipeline.predict(feature_matrix(race, self.feature_columns, "Race"))
        return _rank_by(
            race.assign(_predicted_finish=predicted_finish), ["_predicted_finish", "driver_id"]
        )

    def score(self, race: pd.DataFrame) -> pd.Series:
        """Minus the predicted finish per driver: higher is better.

        Only the order and the differences between drivers mean something; the odds simulation
        (`models/odds.py`) divides them by a temperature. Same input checks as `predict`.
        """
        _validate_drivers(race)
        pipeline = self._fitted_pipeline()
        predicted_finish = pipeline.predict(feature_matrix(race, self.feature_columns, "Race"))
        return pd.Series(-np.asarray(predicted_finish, dtype=float), index=race.index)

    def feature_importance(self, data: pd.DataFrame | None = None) -> pd.DataFrame:
        """Standardized coefficients (predicted finish per standard deviation).

        Positive means that a higher feature value predicts a worse (higher) finish.
        `data` is not used; the parameter exists for the same call as with XGBoost.
        """
        coefficients = self._fitted_pipeline()[-1].coef_
        return pd.DataFrame({"feature": self.feature_columns, "coefficient": coefficients})
