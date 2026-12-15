from collections.abc import Callable
from functools import partial

import numpy as np
import pandas as pd
import pytest
import xgboost as xgb
from sklearn.pipeline import Pipeline

from f1_predictor.models.baselines import (
    ChampionshipPointsBaseline,
    QualifyingPositionBaseline,
    RacePredictor,
)
from f1_predictor.models.boosting import (
    DEFAULT_XGB_THREADS,
    XGBNDCGRankerPredictor,
    XGBRankerPredictor,
    XGBRegressorPredictor,
)
from f1_predictor.models.common import (
    CLASSIFIED,
    check_label,
    race_ordinal,
    recency_weights,
    training_rows,
)
from f1_predictor.models.elo import EloPredictor
from f1_predictor.models.linear import RidgeFeaturePredictor
from f1_predictor.models.train import MODEL_FAMILIES

POINTS = {1: 25.0, 2: 18.0, 3: 15.0, 4: 12.0, 5: 10.0, 6: 8.0}
FEATURES = ["start_position", "noise"]
LABEL_COLUMNS = ["finish_position", "position_text", "status", "points", "laps", "sprint_points"]
XGB_PREDICTORS = [XGBRegressorPredictor, XGBRankerPredictor, XGBNDCGRankerPredictor]
# Small and fast enough for tests, but deep enough to separate six positions.
FAST = {"n_estimators": 30, "max_depth": 3, "learning_rate": 0.3}


def _table(n_races: int = 8, n_drivers: int = 6, seed: int = 0) -> pd.DataFrame:
    """Synthetic feature table in which the finish exactly follows the start position.

    With qualifying position, points and teams, so the baselines can also run on it.
    """
    rng = np.random.default_rng(seed)
    frames = []
    for number in range(n_races):
        start = rng.permutation(n_drivers) + 1
        frames.append(
            pd.DataFrame(
                {
                    "season": 2020 + number // 4,
                    "round": number % 4 + 1,
                    "race_name": f"Race {number}",
                    "driver_id": [f"d{index}" for index in range(n_drivers)],
                    "constructor_id": [f"team_{index // 2}" for index in range(n_drivers)],
                    "quali_position": pd.array(start, dtype="Int64"),
                    "start_position": start.astype(float),
                    "noise": rng.normal(size=n_drivers),
                    "finish_position": start,
                    "position_text": [str(position) for position in start],
                    "status": "Finished",
                    "points": [POINTS.get(position, 0.0) for position in start],
                    "laps": 50,
                    "sprint_points": 0.0,
                }
            )
        )
    return pd.concat(frames, ignore_index=True)


def _split(data: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    last = data["race_name"] == data["race_name"].iloc[-1]
    return data[~last], data[last]


# --- Contract for every RacePredictor ---


def _model_factory(family: str, **extra) -> Callable[[], RacePredictor]:
    params = {} if family == "ridge" else FAST
    return partial(MODEL_FAMILIES[family], FEATURES, **params, **extra)


# The baselines plus every family from MODEL_FAMILIES: a new model automatically falls under
# this contract (see `RacePredictor` in models/baselines.py).
ALL_PREDICTORS: dict[str, Callable[[], RacePredictor]] = {
    "qualifying_position": QualifyingPositionBaseline,
    "championship_points": ChampionshipPointsBaseline,
    "elo": EloPredictor,
    **{family: _model_factory(family) for family in MODEL_FAMILIES},
    **{f"{family}_half_life": _model_factory(family, half_life=3) for family in MODEL_FAMILIES},
    **{
        f"{family}_classified": _model_factory(family, label=CLASSIFIED)
        for family in MODEL_FAMILIES
    },
    **{
        f"{family}_classified_half_life": _model_factory(family, label=CLASSIFIED, half_life=3)
        for family in MODEL_FAMILIES
    },
}


@pytest.mark.parametrize("make_predictor", ALL_PREDICTORS.values(), ids=list(ALL_PREDICTORS))
def test_every_predictor_returns_unique_ranks_without_race_labels(make_predictor):
    train, race = _split(_table())
    race = race.set_index(pd.Index([30, 10, 20, 50, 40, 60]))
    train_before, race_before = train.copy(), race.copy()

    predictor = make_predictor().fit(train)
    with_labels = predictor.predict(race)
    # The result of the predicted race is a label: without those columns the same prediction.
    without_labels = predictor.predict(race.drop(columns=LABEL_COLUMNS))

    assert with_labels.index.equals(race.index)
    assert sorted(with_labels.tolist()) == list(range(1, len(race) + 1))
    pd.testing.assert_series_equal(with_labels, without_labels)
    # `fit` and `predict` do not modify their input.
    pd.testing.assert_frame_equal(train, train_before)
    pd.testing.assert_frame_equal(race, race_before)


# The position and points baselines have no `score`; every model family and Elo do (the odds
# simulation uses it).
MODEL_PREDICTORS = {
    name: make
    for name, make in ALL_PREDICTORS.items()
    if name not in ("qualifying_position", "championship_points")
}


@pytest.mark.parametrize("make_predictor", MODEL_PREDICTORS.values(), ids=list(MODEL_PREDICTORS))
def test_every_model_score_follows_predict_without_race_labels(make_predictor):
    train, race = _split(_table())
    race = race.set_index(pd.Index([30, 10, 20, 50, 40, 60]))
    train_before, race_before = train.copy(), race.copy()

    predictor = make_predictor().fit(train)
    score = predictor.score(race)
    without_labels = predictor.score(race.drop(columns=LABEL_COLUMNS))

    assert score.index.equals(race.index)
    assert score.dtype == np.float64
    assert np.isfinite(score).all()
    # Higher is better: ranking by score (ties by driver_id) is the prediction.
    ranked = race.assign(_score=score).sort_values(["_score", "driver_id"], ascending=[False, True])
    expected = pd.Series(range(1, len(race) + 1), index=ranked.index).reindex(race.index)
    pd.testing.assert_series_equal(predictor.predict(race), expected, check_dtype=False)
    pd.testing.assert_series_equal(score, without_labels)
    pd.testing.assert_frame_equal(race, race_before)
    pd.testing.assert_frame_equal(train, train_before)


@pytest.mark.parametrize("make_predictor", MODEL_PREDICTORS.values(), ids=list(MODEL_PREDICTORS))
def test_score_needs_a_fitted_model_and_valid_drivers(make_predictor):
    train, race = _split(_table())

    with pytest.raises(RuntimeError, match="fit"):
        make_predictor().score(race)
    with pytest.raises(ValueError, match="driver_id"):
        make_predictor().fit(train).score(pd.concat([race, race]))


# --- XGBoost predictors ---


@pytest.mark.parametrize("predictor_class", [XGBRegressorPredictor, XGBRankerPredictor])
def test_xgboost_predictors_follow_strong_signal(predictor_class):
    train, race = _split(_table())

    predicted = predictor_class(FEATURES, colsample_bytree=1.0, **FAST).fit(train).predict(race)

    assert predicted.index.equals(race.index)
    assert predicted.tolist() == race["finish_position"].tolist()


def test_ndcg_ranker_gets_top_of_field_right():
    # NDCG hardly weighs the back of the field (gain 2^label − 1), so only the top has to be right.
    train, race = _split(_table())

    predicted = (
        XGBNDCGRankerPredictor(FEATURES, colsample_bytree=1.0, **FAST).fit(train).predict(race)
    )

    top = race["finish_position"] <= 3
    assert predicted[top].tolist() == race.loc[top, "finish_position"].tolist()


@pytest.mark.parametrize("predictor_class", XGB_PREDICTORS)
def test_xgboost_predictors_are_deterministic(predictor_class):
    train, race = _split(_table())

    first = predictor_class(FEATURES, **FAST).fit(train)._race_scores(race)
    second = predictor_class(FEATURES, **FAST).fit(train)._race_scores(race)

    np.testing.assert_array_equal(first, second)


def test_ranker_ignores_order_of_training_rows():
    train, race = _split(_table())
    shuffled = train.sample(frac=1.0, random_state=1)

    original = XGBRankerPredictor(FEATURES, **FAST).fit(train)._race_scores(race)
    reordered = XGBRankerPredictor(FEATURES, **FAST).fit(shuffled)._race_scores(race)

    np.testing.assert_array_equal(original, reordered)


def test_ranker_trains_on_reversed_finish_grouped_per_race(monkeypatch):
    captured = {}

    def fake_fit(self, features, label, qid=None, **kwargs):
        captured.update(features=features, label=np.asarray(label), qid=np.asarray(qid))
        return self

    monkeypatch.setattr(xgb.XGBRanker, "fit", fake_fit)
    train = pd.DataFrame(
        {
            "season": [2021, 2020, 2021, 2020, 2020],
            "round": [1, 2, 1, 2, 2],
            "driver_id": ["b", "c", "a", "a", "b"],
            "x": [1.0, 2.0, 3.0, 4.0, 5.0],
            "finish_position": [1, 3, 2, 1, 2],
        }
    )

    XGBRankerPredictor(["x"]).fit(train)

    # Sorted per race (2020-2 before 2021-1) and within a race on driver_id.
    assert captured["qid"].tolist() == [0, 0, 0, 1, 1]
    assert captured["features"]["x"].tolist() == [4.0, 5.0, 2.0, 3.0, 1.0]
    assert captured["label"].tolist() == [2, 1, 0, 0, 1]


@pytest.mark.parametrize("predictor_class", XGB_PREDICTORS)
def test_xgboost_predictors_accept_missing_feature_values(predictor_class):
    data = _table()
    data.loc[data.index % 4 == 0, "noise"] = np.nan
    data.loc[data.index[-1], "start_position"] = np.nan
    train, race = _split(data)

    predicted = predictor_class(FEATURES, **FAST).fit(train).predict(race)

    assert sorted(predicted.tolist()) == list(range(1, len(race) + 1))


@pytest.mark.parametrize("predictor_class", XGB_PREDICTORS)
def test_xgboost_predictors_validate_input(predictor_class):
    train, race = _split(_table())

    with pytest.raises(RuntimeError, match="fit"):
        predictor_class(FEATURES).predict(race)
    with pytest.raises(ValueError, match="feature columns"):
        predictor_class(["missing"], **FAST).fit(train)
    with pytest.raises(ValueError, match="at least one"):
        predictor_class([])
    with pytest.raises(ValueError, match="unique"):
        predictor_class(["noise", "noise"])
    with pytest.raises(ValueError, match="objective"):
        predictor_class(FEATURES, objective="reg:absoluteerror")
    with pytest.raises(ValueError, match="finish_position"):
        predictor_class(FEATURES).fit(train.drop(columns="finish_position"))


def test_ranker_requires_race_keys_and_valid_finish_positions():
    train, _ = _split(_table())

    with pytest.raises(ValueError, match="season"):
        XGBRankerPredictor(FEATURES).fit(train.drop(columns="season"))
    with pytest.raises(ValueError, match="number of participants"):
        XGBRankerPredictor(FEATURES).fit(train.assign(finish_position=train["finish_position"] + 1))
    with pytest.raises(ValueError, match="must be complete"):
        XGBRankerPredictor(FEATURES).fit(
            train.assign(driver_id=train["driver_id"].mask(train.index == 3))
        )


def test_xgboost_parameters_override_defaults():
    predictor = XGBRegressorPredictor(FEATURES, max_depth=2)

    assert predictor.params["max_depth"] == 2
    assert predictor.params["learning_rate"] == 0.05
    assert "subsample" not in predictor.params


# --- Thread count (runtime setting) ---


@pytest.mark.parametrize("predictor_class", XGB_PREDICTORS)
def test_xgboost_uses_four_threads_by_default_and_threads_overrides_it(predictor_class):
    train, race = _split(_table())

    default = predictor_class(FEATURES, **FAST).fit(train)
    single = predictor_class(FEATURES, threads=1, **FAST).fit(train)

    assert DEFAULT_XGB_THREADS == 4
    assert default._fitted_model().get_params()["n_jobs"] == 4
    assert single._fitted_model().get_params()["n_jobs"] == 1
    # A runtime setting: not part of the parameters that end up in metadata and prediction JSON,
    # and without `subsample` the thread count does not change the prediction.
    assert {"threads", "n_jobs"}.isdisjoint(default.params)
    assert default.params == single.params
    pd.testing.assert_series_equal(default.predict(race), single.predict(race))


@pytest.mark.parametrize("predictor_class", XGB_PREDICTORS)
@pytest.mark.parametrize("threads", [0, -1, True, 1.5, "4"])
def test_xgboost_rejects_invalid_thread_counts(predictor_class, threads):
    with pytest.raises(ValueError, match="threads must be a whole number"):
        predictor_class(FEATURES, threads=threads)


@pytest.mark.parametrize("predictor_class", XGB_PREDICTORS)
def test_xgboost_rejects_n_jobs_as_parameter(predictor_class):
    with pytest.raises(ValueError, match="threads="):
        predictor_class(FEATURES, n_jobs=2)


def test_ridge_accepts_and_checks_threads_without_using_them():
    train, race = _split(_table())

    with_threads = RidgeFeaturePredictor(FEATURES, threads=2).fit(train)
    without = RidgeFeaturePredictor(FEATURES).fit(train)

    pd.testing.assert_series_equal(with_threads.predict(race), without.predict(race))
    with pytest.raises(ValueError, match="threads must be a whole number"):
        RidgeFeaturePredictor(FEATURES, threads=0)


def test_predictor_pickled_without_threads_attribute_falls_back_to_the_default():
    predictor = XGBRegressorPredictor(FEATURES, **FAST)
    del predictor.__dict__["threads"]

    assert predictor._xgb_params["n_jobs"] == DEFAULT_XGB_THREADS


# --- Interpretation ---


@pytest.mark.parametrize("predictor_class", XGB_PREDICTORS)
def test_xgboost_feature_importance_highlights_strong_signal(predictor_class):
    train, _ = _split(_table())
    predictor = predictor_class(FEATURES, **FAST).fit(train)

    importance = predictor.feature_importance(train)

    assert importance["feature"].tolist() == FEATURES
    assert importance["gain_share"].sum() == pytest.approx(1.0)
    assert (importance["mean_abs_shap"] >= 0).all()
    signal, noise = importance.set_index("feature").loc[["start_position", "noise"]].to_numpy()
    assert (signal > noise).all()


def test_ridge_feature_importance_returns_standardised_coefficients():
    train, _ = _split(_table())
    predictor = RidgeFeaturePredictor(FEATURES).fit(train)

    importance = predictor.feature_importance(train).set_index("feature")["coefficient"]

    assert importance.index.tolist() == FEATURES
    # A higher start position (further back) predicts a higher finish.
    assert importance["start_position"] > abs(importance["noise"]) >= 0


def test_ndcg_ranker_uses_ndcg_objective_with_same_race_groups(monkeypatch):
    captured = {}

    def fake_init(self, **kwargs):
        captured.update(kwargs)
        raise RuntimeError("stopped after init")

    monkeypatch.setattr(xgb.XGBRanker, "__init__", fake_init)
    train, _ = _split(_table())

    with pytest.raises(RuntimeError, match="stopped"):
        XGBNDCGRankerPredictor(FEATURES).fit(train)

    assert captured["objective"] == "rank:ndcg"


# --- Recency weights (half-life) ---

WEIGHTED_FAMILIES = ["ridge", "xgb_regressor", "xgb_ranker", "xgb_ranker_ndcg"]


def _regime_change_table() -> pd.DataFrame:
    """Twelve races; the first eight have a reversed signal (the finish is the start reversed)."""
    data = _table(n_races=12)
    old = data["race_name"].isin([f"Race {number}" for number in range(8)])
    data.loc[old, "finish_position"] = 7 - data.loc[old, "start_position"].astype(int)
    return data


def test_recency_weights_halve_per_half_life_and_have_mean_one():
    weights = recency_weights(np.arange(10), half_life=2)

    assert weights.mean() == pytest.approx(1.0)
    assert weights[-1] == pytest.approx(2 * weights[-3])
    assert weights[-3] == pytest.approx(2 * weights[-5])
    assert (np.diff(weights) > 0).all()


def test_recency_weights_do_not_depend_on_row_order():
    data = _table()
    shuffled = data.sample(frac=1.0, random_state=1)

    original = pd.Series(recency_weights(race_ordinal(data), 3), index=data.index)
    reordered = pd.Series(recency_weights(race_ordinal(shuffled), 3), index=shuffled.index)

    pd.testing.assert_series_equal(original, reordered.sort_index())


def test_recency_weights_are_all_one_for_a_single_race():
    race = _table(n_races=1)

    assert race_ordinal(race).tolist() == [0] * len(race)
    np.testing.assert_array_equal(recency_weights(race_ordinal(race), 3), np.ones(len(race)))


def test_race_ordinal_numbers_races_chronologically_and_rejects_missing_keys():
    data = _table()

    assert race_ordinal(data.sample(frac=1.0, random_state=1)).sort_index().tolist() == (
        np.repeat(np.arange(8), 6).tolist()
    )
    with pytest.raises(ValueError, match="season"):
        race_ordinal(data.drop(columns="season"))
    with pytest.raises(ValueError, match="complete"):
        race_ordinal(data.assign(round=data["round"].where(data.index != 3)))


@pytest.mark.parametrize("family", ["ridge", "xgb_regressor"])
def test_season_and_round_are_only_required_with_a_half_life(family):
    train, race = _split(_table())
    train = train.drop(columns=["season", "round"])
    params = {} if family == "ridge" else FAST

    unweighted = MODEL_FAMILIES[family](FEATURES, **params).fit(train).predict(race)

    assert sorted(unweighted.tolist()) == list(range(1, len(race) + 1))
    with pytest.raises(ValueError, match="season"):
        MODEL_FAMILIES[family](FEATURES, half_life=3, **params).fit(train)


@pytest.mark.parametrize("family", WEIGHTED_FAMILIES)
def test_huge_half_life_gives_the_same_ranking_as_unweighted(family):
    train, race = _split(_table())
    race = race.set_index(pd.Index([30, 10, 20, 50, 40, 60]))

    unweighted = _model_factory(family)().fit(train).predict(race)
    weighted = _model_factory(family, half_life=1e9)().fit(train).predict(race)

    pd.testing.assert_series_equal(unweighted, weighted)


@pytest.mark.parametrize("family", WEIGHTED_FAMILIES)
def test_short_half_life_follows_the_recent_races(family):
    train, race = _split(_regime_change_table())
    # The recent races (finish = start) are the minority, but they weigh more.
    params = {} if family == "ridge" else {**FAST, "colsample_bytree": 1.0}

    unweighted = MODEL_FAMILIES[family](FEATURES, **params).fit(train).predict(race)
    weighted = MODEL_FAMILIES[family](FEATURES, half_life=1, **params).fit(train).predict(race)

    # Without weights the old, reversed races dominate (MAE 3.0 for a fully reversed order).
    unweighted_mae = (unweighted - race["finish_position"]).abs().mean()
    weighted_mae = (weighted - race["finish_position"]).abs().mean()
    assert unweighted_mae > 2
    assert weighted_mae < 1


@pytest.mark.parametrize("make_predictor", [RidgeFeaturePredictor, XGBRegressorPredictor])
@pytest.mark.parametrize("half_life", [0, -3, True, "24", float("nan"), float("inf")])
def test_predictors_reject_an_invalid_half_life(make_predictor, half_life):
    with pytest.raises(ValueError, match="half_life"):
        make_predictor(FEATURES, half_life=half_life)


def test_ranker_gets_one_recency_weight_per_race_independent_of_row_order(monkeypatch):
    captured = []

    def fake_fit(self, features, label, qid=None, sample_weight=None, **kwargs):
        captured.append(np.asarray(sample_weight))
        return self

    monkeypatch.setattr(xgb.XGBRanker, "fit", fake_fit)
    train, _ = _split(_table())  # seven races

    XGBRankerPredictor(FEATURES, half_life=2).fit(train)
    XGBRankerPredictor(FEATURES, half_life=2).fit(train.sample(frac=1.0, random_state=1))

    assert len(captured[0]) == 7
    np.testing.assert_allclose(captured[0], recency_weights(np.arange(7), 2))
    np.testing.assert_array_equal(captured[0], captured[1])


def test_weighted_ranker_ignores_order_of_training_rows():
    train, race = _split(_table())
    shuffled = train.sample(frac=1.0, random_state=1)

    original = XGBRankerPredictor(FEATURES, half_life=3, **FAST).fit(train)._race_scores(race)
    reordered = XGBRankerPredictor(FEATURES, half_life=3, **FAST).fit(shuffled)._race_scores(race)

    np.testing.assert_array_equal(original, reordered)


@pytest.mark.parametrize("predictor_class", XGB_PREDICTORS)
def test_half_life_stays_in_params_but_is_not_an_xgboost_parameter(predictor_class):
    train, _ = _split(_table())

    weighted = predictor_class(FEATURES, half_life=3, **FAST).fit(train)
    unweighted = predictor_class(FEATURES, **FAST).fit(train)

    assert weighted.params["half_life"] == 3
    assert "half_life" not in weighted._fitted_model().get_params()
    assert "half_life" not in unweighted.params


def test_unweighted_models_pass_no_sample_weight(monkeypatch):
    captured = {}

    def recording_fit(name):
        def fit(self, *args, **kwargs):
            captured[name] = kwargs
            return self

        return fit

    monkeypatch.setattr(xgb.XGBRegressor, "fit", recording_fit("regressor"))
    monkeypatch.setattr(xgb.XGBRanker, "fit", recording_fit("ranker"))
    monkeypatch.setattr(Pipeline, "fit", recording_fit("ridge"))
    train, _ = _split(_table())

    XGBRegressorPredictor(FEATURES).fit(train)
    XGBRankerPredictor(FEATURES).fit(train)
    RidgeFeaturePredictor(FEATURES).fit(train)

    assert "sample_weight" not in captured["regressor"]
    assert "sample_weight" not in captured["ranker"]
    assert captured["ridge"] == {}


# --- Training on the classified finishers only (label="classified") ---

LABELLED_FAMILIES = list(MODEL_FAMILIES)
RANKER_FAMILIES = ("xgb_ranker", "xgb_ranker_ndcg")


def _retirement_table(n_races: int = 8, n_drivers: int = 6) -> pd.DataFrame:
    """Like `_table`, but the driver on pole retires in every race and is last (not classified).

    The five others finish in start order: finish rank among the classified = start - 1.
    """
    data = _table(n_races=n_races, n_drivers=n_drivers)
    retired = data["start_position"] == 1
    data["finish_position"] = np.where(retired, n_drivers, data["start_position"] - 1).astype(int)
    data["position_text"] = np.where(retired, "R", data["finish_position"].astype(str))
    data["status"] = np.where(retired, "Retired", "Finished")
    return data


def _retire_race(data: pd.DataFrame, race_name: str) -> pd.DataFrame:
    """Everybody in one race retires, so that none of its rows is classified."""
    mask = data["race_name"] == race_name
    return data.assign(
        position_text=data["position_text"].mask(mask, "R"),
        status=data["status"].mask(mask, "Retired"),
    )


class _Spy:
    """What `fit` of the underlying model receives: features, target and the keyword arguments."""

    def __init__(self, monkeypatch, family: str):
        self.calls: list[dict] = []
        self.family = family

        def fit(model, features, target, *args, **kwargs):
            self.calls.append({"features": features, "target": np.asarray(target), **kwargs})
            return model

        owner = {
            "ridge": Pipeline,
            "xgb_regressor": xgb.XGBRegressor,
            "xgb_ranker": xgb.XGBRanker,
            "xgb_ranker_ndcg": xgb.XGBRanker,
        }[family]
        monkeypatch.setattr(owner, "fit", fit)

    @property
    def call(self) -> dict:
        assert len(self.calls) == 1
        return self.calls[0]

    @property
    def ranks(self) -> np.ndarray:
        """The target as finish rank, whatever the family's own label looks like."""
        target = self.call["target"]
        if self.family in RANKER_FAMILIES:
            group_size = pd.Series(self.call["qid"]).map(pd.Series(self.call["qid"]).value_counts())
            return group_size.to_numpy() - target
        return target

    @property
    def weights(self) -> np.ndarray:
        key = "ridge__sample_weight" if self.family == "ridge" else "sample_weight"
        return np.asarray(self.call[key])


@pytest.mark.parametrize("family", LABELLED_FAMILIES)
def test_classified_label_trains_only_on_the_classified_rows_with_a_renumbered_target(
    monkeypatch, family
):
    spy = _Spy(monkeypatch, family)
    train, _ = _split(_retirement_table())  # seven races, five classified drivers each

    _model_factory(family, label=CLASSIFIED)().fit(train)

    assert len(spy.call["features"]) == 7 * 5
    assert (spy.call["features"]["start_position"] > 1).all()
    # The target is the rank among the classified drivers, not the official position 6 of the
    # retired driver; with the signal start - 1 it is the start position minus one.
    assert sorted(spy.ranks.tolist()) == sorted([1, 2, 3, 4, 5] * 7)
    assert (spy.ranks == spy.call["features"]["start_position"].to_numpy() - 1).all()


@pytest.mark.parametrize("family", LABELLED_FAMILIES)
def test_official_label_still_trains_on_every_row(monkeypatch, family):
    spy = _Spy(monkeypatch, family)
    train, _ = _split(_retirement_table())

    _model_factory(family)().fit(train)

    assert len(spy.call["features"]) == 7 * 6
    assert sorted(spy.ranks.tolist()) == sorted([1, 2, 3, 4, 5, 6] * 7)


@pytest.mark.parametrize("family", LABELLED_FAMILIES)
def test_classified_label_still_ranks_every_driver_including_the_one_who_retires(family):
    train, race = _split(_retirement_table())
    race = race.set_index(pd.Index([30, 10, 20, 50, 40, 60]))

    predictor = _model_factory(family, label=CLASSIFIED)().fit(train)
    predicted = predictor.predict(race.drop(columns=LABEL_COLUMNS))

    assert predicted.index.equals(race.index)
    assert sorted(predicted.tolist()) == [1, 2, 3, 4, 5, 6]
    # The driver on pole retires in this race, but the race frame has no labels: also that driver
    # gets a place.
    assert predicted[race["start_position"].eq(1).to_numpy()].notna().all()


@pytest.mark.parametrize("family", LABELLED_FAMILIES)
def test_classified_label_requires_position_text_and_status(family):
    train, _ = _split(_retirement_table())

    for column in ("position_text", "status"):
        with pytest.raises(ValueError, match=column):
            _model_factory(family, label=CLASSIFIED)().fit(train.drop(columns=column))
    # Without the label these columns are not needed.
    _model_factory(family)().fit(train.drop(columns=["position_text", "status"]))


@pytest.mark.parametrize("family", LABELLED_FAMILIES)
def test_classified_label_fails_without_any_classified_finisher(family):
    train, _ = _split(_retirement_table())
    train = train.assign(position_text="R", status="Retired")

    with pytest.raises(ValueError, match="No classified finishers"):
        _model_factory(family, label=CLASSIFIED)().fit(train)


@pytest.mark.parametrize("family", LABELLED_FAMILIES)
@pytest.mark.parametrize("label", ["official", "", True, 1])
def test_predictors_reject_an_unknown_label(family, label):
    with pytest.raises(ValueError, match="label must be 'classified'"):
        _model_factory(family, label=label)()


@pytest.mark.parametrize("family", LABELLED_FAMILIES)
def test_recency_weights_with_a_label_are_computed_on_the_kept_rows(monkeypatch, family):
    spy = _Spy(monkeypatch, family)
    # Race 3 and the last training race (6) have no classified driver: they leave the data,
    # so the remaining five races are numbered 0..4 for the weights.
    train, _ = _split(_retirement_table())
    train = _retire_race(_retire_race(train, "Race 3"), "Race 6")
    kept, _ = training_rows(train, CLASSIFIED)

    _model_factory(family, label=CLASSIFIED, half_life=2)().fit(train)

    ordinal = race_ordinal(kept)
    assert ordinal.max() == 4
    if family in RANKER_FAMILIES:
        # One weight per query group.
        np.testing.assert_allclose(spy.weights, recency_weights(np.arange(5), 2))
    else:
        assert len(spy.weights) == len(kept) == 5 * 5
        np.testing.assert_allclose(spy.weights, recency_weights(ordinal, 2))


def test_ranker_label_with_classified_rows_runs_from_k_minus_one_down_to_zero(monkeypatch):
    spy = _Spy(monkeypatch, "xgb_ranker")
    train = pd.DataFrame(
        {
            "season": [2020] * 4 + [2021] * 3,
            "round": 1,
            "driver_id": ["a", "b", "c", "d", "a", "b", "c"],
            "x": np.arange(7.0),
            "finish_position": [1, 2, 3, 4, 1, 2, 3],
            "position_text": ["1", "R", "3", "4", "1", "2", "D"],
            "status": ["Finished", "Retired", "+1 Lap", "Finished"]
            + ["Finished", "Finished", "Disqualified"],
        }
    )

    XGBRankerPredictor(["x"], label=CLASSIFIED).fit(train)

    # 2020: a, c, d are classified (k=3); 2021: a, b (k=2).
    assert spy.call["qid"].tolist() == [0, 0, 0, 1, 1]
    assert spy.call["target"].tolist() == [2, 1, 0, 1, 0]


def test_label_stays_in_params_but_is_not_an_xgboost_parameter():
    train, _ = _split(_retirement_table())

    labelled = XGBRegressorPredictor(FEATURES, label=CLASSIFIED, **FAST).fit(train)
    official = XGBRegressorPredictor(FEATURES, **FAST).fit(train)

    assert labelled.params["label"] == CLASSIFIED
    assert "label" not in labelled._fitted_model().get_params()
    assert "label" not in official.params


@pytest.mark.parametrize("predictor_class", XGB_PREDICTORS)
def test_classified_label_changes_the_model_when_there_are_retirements(predictor_class):
    train, race = _split(_retirement_table())

    official = predictor_class(FEATURES, **FAST).fit(train)._race_scores(race)
    classified = predictor_class(FEATURES, label=CLASSIFIED, **FAST).fit(train)._race_scores(race)

    assert not np.array_equal(official, classified)


@pytest.mark.parametrize("family", LABELLED_FAMILIES)
def test_classified_label_without_retirements_equals_the_official_label(family):
    train, race = _split(_table())  # everybody is classified

    official = _model_factory(family)().fit(train).predict(race)
    classified = _model_factory(family, label=CLASSIFIED)().fit(train).predict(race)

    pd.testing.assert_series_equal(official, classified)


def test_classified_ridge_is_independent_of_the_order_of_the_training_rows():
    train, race = _split(_retirement_table())
    shuffled = train.sample(frac=1.0, random_state=1)

    original = RidgeFeaturePredictor(FEATURES, label=CLASSIFIED).fit(train).predict(race)
    reordered = RidgeFeaturePredictor(FEATURES, label=CLASSIFIED).fit(shuffled).predict(race)

    pd.testing.assert_series_equal(original, reordered)


# --- training_rows ---


def _labelled(
    positions: list[int], texts: list[str], statuses: list[str], race: int = 1
) -> pd.DataFrame:
    return pd.DataFrame(
        {
            "season": 2023,
            "round": race,
            "driver_id": [f"d{index}" for index in range(len(positions))],
            "finish_position": positions,
            "position_text": texts,
            "status": statuses,
        }
    )


def test_training_rows_without_a_label_is_the_official_order_of_all_rows():
    train = _labelled([1, 2, 3], ["1", "R", "3"], ["Finished", "Retired", "Lapped"])

    rows, target = training_rows(train, None)

    assert rows is train
    assert target.tolist() == [1, 2, 3]


def test_training_rows_drops_a_disqualification_with_a_numeric_position_text():
    # 2023 round 18 style: the disqualified drivers still have a number in the source.
    train = _labelled(
        [1, 2, 3, 4], ["1", "2", "3", "4"], ["Finished", "Disqualified", "Excluded", "Lapped"]
    )

    rows, target = training_rows(train, CLASSIFIED)

    assert rows["driver_id"].tolist() == ["d0", "d3"]
    assert target.tolist() == [1, 2]


def test_training_rows_keeps_a_late_retirement_that_was_classified():
    # d2 retired late but has a number as position_text: classified. d3 has "R": not.
    train = _labelled(
        [1, 2, 3, 4],
        ["1", "2", "3", "R"],
        ["Finished", "Finished", "Retired", "Retired"],
    )

    rows, target = training_rows(train, CLASSIFIED)

    assert rows["driver_id"].tolist() == ["d0", "d1", "d2"]
    assert target.tolist() == [1, 2, 3]


def test_training_rows_renumbers_a_gap_in_the_finish_positions():
    # Positions 3, 4 and 6 are not classified (a retirement and two non-starters): 1, 2, 5, 7.
    train = _labelled(
        [7, 1, 5, 2, 3, 4, 6],
        ["7", "1", "5", "2", "R", "W", "R"],
        ["Finished", "Finished", "Finished", "Finished", "Retired", "Did not start", "Engine"],
    )

    rows, target = training_rows(train, CLASSIFIED)

    # The index is that of the kept rows, in the order of the input.
    assert rows.index.tolist() == [0, 1, 2, 3]
    assert target.index.tolist() == [0, 1, 2, 3]
    assert target.tolist() == [4, 1, 3, 2]
    assert target.dtype == "int64"


@pytest.mark.parametrize(
    "statuses",
    [
        # Old vocabulary (until 2023) ...
        ["Finished", "+1 Lap", "Engine", "Disqualified", "Did not qualify"],
        # ... and new vocabulary (from 2024).
        ["Finished", "Lapped", "Retired", "Disqualified", "Did not start"],
    ],
    ids=["old_statuses", "new_statuses"],
)
def test_training_rows_handles_both_status_vocabularies(statuses):
    train = _labelled([1, 2, 3, 4, 5], ["1", "2", "R", "D", "W"], statuses)

    rows, target = training_rows(train, CLASSIFIED)

    assert rows["driver_id"].tolist() == ["d0", "d1"]
    assert target.tolist() == [1, 2]


def test_training_rows_renumbers_per_race_and_breaks_ties_on_driver_id():
    first = _labelled([1, 2, 3], ["1", "R", "3"], ["Finished", "Retired", "Finished"], race=1)
    second = _labelled([2, 2, 1], ["2", "2", "1"], ["Finished"] * 3, race=2)
    second["driver_id"] = ["z", "a", "m"]
    train = pd.concat([second, first], ignore_index=True)  # not chronological

    rows, target = training_rows(train, CLASSIFIED)

    by_driver = dict(zip(rows["round"].astype(str) + rows["driver_id"], target, strict=True))
    assert by_driver == {"1d0": 1, "1d2": 2, "2m": 1, "2a": 2, "2z": 3}


def test_training_rows_validates_its_input():
    train = _labelled([1, 2], ["1", "2"], ["Finished", "Finished"])

    for column in ("position_text", "status", "season", "round", "driver_id", "finish_position"):
        with pytest.raises(ValueError, match=f"lacks required columns.*{column}"):
            training_rows(train.drop(columns=column), CLASSIFIED)
    with pytest.raises(ValueError, match="empty"):
        training_rows(train.iloc[:0], CLASSIFIED)
    with pytest.raises(ValueError, match="finish_position must be complete"):
        training_rows(train.assign(finish_position=[1.0, np.nan]), CLASSIFIED)
    with pytest.raises(ValueError, match="No classified finishers"):
        training_rows(train.assign(position_text=["R", "R"]), CLASSIFIED)
    with pytest.raises(ValueError, match="complete"):
        training_rows(train.assign(driver_id=["a", None]), CLASSIFIED)
    with pytest.raises(ValueError, match="label must be"):
        training_rows(train, "official")
    with pytest.raises(ValueError, match="finish_position"):
        training_rows(train.drop(columns="finish_position"), None)
    with pytest.raises(ValueError, match="empty"):
        training_rows(train.iloc[:0], None)


def test_check_label_only_accepts_classified():
    assert check_label("classified") == "classified"
    for value in (None, "official", "", True, 1):
        with pytest.raises(ValueError, match="label must be 'classified'"):
            check_label(value)
