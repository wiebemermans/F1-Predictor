"""Model specifications and training of the final model.

Which configuration is chosen per family and which model is the final model is recorded in
`config/config.yaml` (see `f1_predictor.config`).
"""

from __future__ import annotations

import logging
from collections.abc import Callable, Mapping
from dataclasses import asdict, dataclass, field, replace
from functools import cache, partial
from pathlib import Path
from typing import Any

import joblib
import pandas as pd
import xgboost as xgb

from f1_predictor.data.load import load_all_results
from f1_predictor.features.build import FeatureConfig, build_features
from f1_predictor.features.build import feature_columns as config_feature_columns
from f1_predictor.output import write_atomic, write_json
from f1_predictor.paths import BACKTESTS_DIR, OUTPUT_DIR, RAW_DIR
from f1_predictor.runinfo import git_revision, library_versions, utc_now

from .baselines import RacePredictor
from .boosting import XGBNDCGRankerPredictor, XGBRankerPredictor, XGBRegressorPredictor
from .common import check_half_life, check_label
from .linear import RidgeFeaturePredictor

log = logging.getLogger(__name__)

MODEL_FAMILIES: dict[str, Callable[..., RacePredictor]] = {
    "ridge": RidgeFeaturePredictor,
    "xgb_regressor": XGBRegressorPredictor,
    "xgb_ranker": XGBRankerPredictor,
    "xgb_ranker_ndcg": XGBNDCGRankerPredictor,
}

# The six groups of the first tuning runs. `all` keeps this meaning, so that a model name such as
# `xgb_ranker_d2_n50_all` means the same in earlier predictions, tuning runs and the history.
BASE_GROUPS = (
    "starting_position",
    "driver_form",
    "team_form",
    "championship",
    "circuit_history",
    "teammate",
)
# The groups that improved the Ridge backtest in the feature backtest (see docs/features.md).
UPTO_CHAMPIONSHIP = ("starting_position", "driver_form", "team_form", "championship")

# Feature sets that are compared in the tuning: both sets above, also with the gap to pole and
# with the Elo rating.
FEATURE_SETS: dict[str, tuple[str, ...]] = {
    "all": BASE_GROUPS,
    "upto_championship": UPTO_CHAMPIONSHIP,
    "all_quali_pace": (*BASE_GROUPS, "quali_pace"),
    "upto_championship_quali_pace": (*UPTO_CHAMPIONSHIP, "quali_pace"),
    "all_elo": (*BASE_GROUPS, "elo"),
    "upto_championship_elo": (*UPTO_CHAMPIONSHIP, "elo"),
}

_NAME_ABBREVIATIONS = {"alpha": "a", "half_life": "h", "max_depth": "d", "n_estimators": "n"}
# Parameters at the end of a model name, in this order (the others keep their insertion order).
_NAME_LAST = {"label": 1, "half_life": 2}

# Parameters that are deliberately not configurable, with the reason for the error message.
_FORBIDDEN_XGB_PARAMS = {
    "objective": "the objective is fixed per model family",
    "subsample": "row sampling depends on the number of threads and is therefore not reproducible",
    "n_jobs": "the thread count is a runtime setting (`f1 tune --threads`), not a hyperparameter",
}


@cache
def _xgb_parameter_names() -> frozenset[str]:
    """All parameters that XGBoost knows (regressor and ranker have the same set)."""
    return frozenset(xgb.XGBRegressor().get_params()) | frozenset(xgb.XGBRanker().get_params())


def _check_params(family: str, params: Mapping[str, Any]) -> None:
    """Reject unknown parameters (e.g. typos), so they are not silently ignored."""
    for name, value in params.items():
        if name == "half_life":
            check_half_life(value)
            continue
        if name == "label":
            check_label(value)
            continue
        if family == "ridge":
            if name != "alpha":
                raise ValueError(
                    f"Unknown parameter for ridge: {name}; "
                    "only alpha, half_life and label are allowed"
                )
        elif name in _FORBIDDEN_XGB_PARAMS:
            raise ValueError(f"Parameter {name} is not allowed: {_FORBIDDEN_XGB_PARAMS[name]}")
        elif name not in _xgb_parameter_names():
            raise ValueError(f"Unknown XGBoost parameter for {family}: {name}")
        if not isinstance(value, bool | int | float | str):
            raise ValueError(f"Parameter {name} must be a single number or word")


@dataclass(frozen=True)
class ModelSpec:
    """A model family with parameters and feature set; supplies fresh predictors per fold."""

    family: str
    feature_set: str = "all"
    params: Mapping[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if self.family not in MODEL_FAMILIES:
            raise ValueError(
                f"Unknown model family: {self.family}; choose from {list(MODEL_FAMILIES)}"
            )
        if self.feature_set not in FEATURE_SETS:
            raise ValueError(
                f"Unknown feature set: {self.feature_set}; choose from {list(FEATURE_SETS)}"
            )
        object.__setattr__(self, "params", dict(self.params))
        _check_params(self.family, self.params)

    @property
    def name(self) -> str:
        """Readable, unique name, e.g. `xgb_ranker_d3_n300_all` or `ridge_a10_classified_h24_all`.

        `label` (written as its value, e.g. `classified`) and then `half_life` (`h`) always come
        last among the parameters.
        """
        params = sorted(self.params.items(), key=lambda item: _NAME_LAST.get(item[0], 0))
        settings = [
            value
            if key == "label"
            else f"{_NAME_ABBREVIATIONS.get(key, key)}{value:g}"
            if isinstance(value, int | float)
            else f"{key}{value}"
            for key, value in params
        ]
        return "_".join([self.family, *settings, self.feature_set])

    def feature_columns(self, config: FeatureConfig) -> list[str]:
        return config_feature_columns(replace(config, groups=FEATURE_SETS[self.feature_set]))

    def predictor(
        self, config: FeatureConfig | None = None, threads: int | None = None
    ) -> RacePredictor:
        """A fresh predictor; `threads` (XGBoost threads) is a runtime setting outside `params`.

        Without `threads` the family's default applies (`DEFAULT_XGB_THREADS` for XGBoost).
        """
        columns = self.feature_columns(config or FeatureConfig())
        runtime = {} if threads is None else {"threads": threads}
        return MODEL_FAMILIES[self.family](columns, **self.params, **runtime)

    def factory(
        self, config: FeatureConfig | None = None, threads: int | None = None
    ) -> Callable[[], RacePredictor]:
        return partial(self.predictor, config or FeatureConfig(), threads)


def effective_params(spec: ModelSpec, predictor: RacePredictor) -> dict[str, Any]:
    """The parameters the model really trains with, including the XGBoost defaults."""
    return dict(getattr(predictor, "params", spec.params))


def training_range(train: pd.DataFrame) -> dict[str, Any]:
    """First and last training race, number of races and number of rows (chronological data)."""
    races = train[["season", "round"]].drop_duplicates()
    first, last = races.iloc[0], races.iloc[-1]
    return {
        "first_race": {"season": int(first["season"]), "round": int(first["round"])},
        "last_race": {"season": int(last["season"]), "round": int(last["round"])},
        "races": len(races),
        "rows": len(train),
    }


def _model_metadata(
    spec: ModelSpec, predictor: RacePredictor, train: pd.DataFrame, config: FeatureConfig
) -> dict[str, Any]:
    return {
        "model": spec.name,
        "family": spec.family,
        "class": type(predictor).__name__,
        "params": effective_params(spec, predictor),
        "feature_set": spec.feature_set,
        "feature_columns": spec.feature_columns(config),
        "feature_config": asdict(config),
        "training": training_range(train),
        "versions": library_versions(),
        "git": git_revision(),
        "created": utc_now(),
    }


def train_final_model(
    data_dir: Path = RAW_DIR,
    model_dir: Path = OUTPUT_DIR / "models",
    importance_path: Path = BACKTESTS_DIR / "model_feature_importance.csv",
    *,
    spec: ModelSpec,
    config: FeatureConfig | None = None,
) -> RacePredictor:
    """Train the final model `spec` on all races with a result; save model and interpretation.

    Writes `<name>.joblib` (the trained predictor object) and `<name>.json` (metadata with
    git commit) in `model_dir`, plus the feature importance on the training data to
    `importance_path`. The CLI (`f1 train`) takes `spec` from `config/config.yaml`.
    """
    config = config or FeatureConfig()
    table = build_features(load_all_results(data_dir), config)
    train = table.dropna(subset=["finish_position"]).sort_values(["season", "round"], kind="stable")
    predictor = spec.predictor(config).fit(train)

    model_path = model_dir / f"{spec.name}.joblib"
    write_atomic(model_path, partial(joblib.dump, predictor))
    write_json(model_path.with_suffix(".json"), _model_metadata(spec, predictor, train, config))

    importance = predictor.feature_importance(train)
    importance.insert(0, "model", spec.name)
    write_atomic(importance_path, partial(importance.to_csv, index=False))
    log.info("Final model %s trained on %d rows -> %s", spec.name, len(train), model_path)
    return predictor
