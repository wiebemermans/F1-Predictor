from itertools import permutations

import pandas as pd
import pytest

from f1_predictor.evaluation.backtest import run_backtest, run_baseline_backtest
from f1_predictor.evaluation.metrics import (
    METRIC_COLUMNS,
    classified_mask,
    position_score,
    score_race,
)
from f1_predictor.models.baselines import (
    ChampionshipPointsBaseline,
    QualifyingPositionBaseline,
)
from f1_predictor.models.linear import RidgeFeaturePredictor


def _race(season: int, round_: int, positions: list[int]) -> pd.DataFrame:
    drivers = [f"driver_{index}" for index in range(len(positions))]
    return pd.DataFrame(
        {
            "season": season,
            "round": round_,
            "race_name": f"Race {round_}",
            "driver_id": drivers,
            "quali_position": positions,
            "finish_position": positions,
            "points": [25.0 if position == 1 else 0.0 for position in positions],
            "sprint_points": 0.0,
            "position_text": [str(position) for position in positions],
            "status": "Finished",
        }
    )


def _finished(race: pd.DataFrame) -> pd.DataFrame:
    """Iedereen geklasseerd: `position_text` is de finishpositie, status "Finished"."""
    return race.assign(position_text=race["finish_position"].astype(str), status="Finished")


def test_score_race_returns_expected_metrics():
    race = _finished(
        pd.DataFrame({"driver_id": ["a", "b", "c", "d"], "finish_position": [1, 2, 3, 4]})
    )
    predicted = pd.Series([1, 3, 2, 4], index=race.index)

    scores = score_race(race, predicted)

    assert scores["mae_positions"] == pytest.approx(0.5)
    assert scores["spearman"] == pytest.approx(0.8)
    assert scores["winner_hit"] == 1
    assert scores["podium_overlap"] == 3
    assert scores["top10_overlap"] == 4


def test_score_race_handles_ties_in_actual_positions_deterministically():
    race = _finished(pd.DataFrame({"driver_id": ["b", "a", "c"], "finish_position": [1, 1, 3]}))
    predicted = pd.Series([2, 1, 3], index=race.index)

    scores = score_race(race, predicted)

    assert scores["winner_hit"] == 1
    assert scores["mae_positions"] == pytest.approx(1 / 3)


def test_score_race_rejects_non_permutation_predictions():
    race = _finished(pd.DataFrame({"driver_id": ["a", "b"], "finish_position": [1, 2]}))

    with pytest.raises(ValueError, match="unieke plaatsen"):
        score_race(race, pd.Series([1, 1], index=race.index))


def test_score_race_returns_no_spearman_for_single_driver():
    race = _finished(pd.DataFrame({"driver_id": ["a"], "finish_position": [1]}))

    scores = score_race(race, pd.Series([1], index=race.index))

    assert scores["spearman"] is None
    assert scores["top10_overlap"] == 1
    assert scores["position_score"] is None


def _score(finish: list[int], predicted: list[int]) -> dict:
    race = pd.DataFrame(
        {"driver_id": [f"d{index:02d}" for index in range(len(finish))], "finish_position": finish}
    )
    return score_race(_finished(race), pd.Series(predicted, index=race.index))


def test_score_race_perfect_and_reversed_prediction():
    perfect = _score([1, 2, 3, 4, 5], [1, 2, 3, 4, 5])
    reversed_ = _score([1, 2, 3, 4, 5], [5, 4, 3, 2, 1])

    assert perfect == {
        "mae_positions": 0.0,
        "spearman": pytest.approx(1.0),
        "winner_hit": 1,
        "podium_overlap": 3,
        "top10_overlap": 5,
        "position_score": pytest.approx(100.0),
    }
    # Afwijkingen 4, 2, 0, 2, 4; alleen d02 staat in beide top-3's. Positiescore:
    # 100 × (1 − 2.4 / MAE_willekeurig), met MAE_willekeurig = (25 − 1) / 15 = 1.6.
    assert reversed_ == {
        "mae_positions": pytest.approx(2.4),
        "spearman": pytest.approx(-1.0),
        "winner_hit": 0,
        "podium_overlap": 1,
        "top10_overlap": 5,
        "position_score": pytest.approx(-50.0),
    }


def test_score_race_top10_overlap_uses_only_the_first_ten_places():
    finish = list(range(1, 21))
    predicted = finish.copy()
    predicted[2], predicted[3] = 4, 3  # P3 en P4 verwisseld: podium mist één coureur
    predicted[9], predicted[10] = 11, 10  # P10 en P11 verwisseld: top 10 mist één coureur

    scores = _score(finish, predicted)

    assert scores["mae_positions"] == pytest.approx(4 / 20)
    assert scores["winner_hit"] == 1
    assert scores["podium_overlap"] == 2
    assert scores["top10_overlap"] == 9


def test_position_score_is_100_when_perfect_and_0_on_average_for_a_random_order():
    finish = [1, 2, 3, 4]
    mean_score = sum(
        _score(finish, list(order))["position_score"] for order in permutations(finish)
    ) / len(list(permutations(finish)))

    assert position_score(0.0, 20) == pytest.approx(100.0)
    # MAE_willekeurig is de verwachte MAE van een willekeurige volgorde: gemiddeld 0 punten.
    assert mean_score == pytest.approx(0.0)


def test_position_score_edge_cases():
    assert position_score(float("nan"), 0) is None
    assert position_score(0.0, 1) is None
    # k = 2: MAE_willekeurig = 0.5; omgewisseld is MAE 1.
    assert _score([1, 2], [1, 2])["position_score"] == pytest.approx(100.0)
    assert _score([1, 2], [2, 1])["position_score"] == pytest.approx(-100.0)


def _race_with_labels(position_text: list[str], status: list[str]) -> pd.DataFrame:
    return pd.DataFrame(
        {
            "driver_id": [f"d{index}" for index in range(len(position_text))],
            "finish_position": range(1, len(position_text) + 1),
            "position_text": position_text,
            "status": status,
        }
    )


def test_score_race_position_score_ignores_a_retired_leader():
    # d5 is als winnaar voorspeld, maar viel uit en staat als laatste (6e) geklasseerd: "R".
    race = _race_with_labels(["1", "2", "3", "4", "5", "R"], ["Finished"] * 5 + ["Engine"])
    predicted = pd.Series([2, 3, 4, 5, 6, 1], index=race.index)

    scores = score_race(race, predicted)

    # De overige vijf staan perfect; de uitvaller telt alleen in de gewone metrics.
    assert scores["position_score"] == pytest.approx(100.0)
    assert scores["mae_positions"] == pytest.approx(10 / 6)


def test_score_race_counts_classified_retirements_but_not_disqualifications():
    race = _race_with_labels(
        ["1", "2", "3", "4", "5", "D", "W", "R"],
        ["Finished", "Lapped", "+1 Lap", "Retired", "Disqualified", "Disqualified",
         "Did not start", "Retired"],
    )  # fmt: skip

    assert classified_mask(race).tolist() == [True, True, True, True, False, False, False, False]
    # Geklasseerd: d0..d3. Voorspeld in volgorde d1, d0, d3, d2 -> afwijkingen 1, 1, 1, 1.
    predicted = pd.Series([2, 1, 4, 3, 5, 6, 7, 8], index=race.index)
    expected = 100 * (1 - 1.0 / ((16 - 1) / 12))

    assert score_race(race, predicted)["position_score"] == pytest.approx(expected)


def test_classified_mask_treats_missing_position_text_as_not_classified():
    race = pd.DataFrame(
        {"position_text": [None, None], "status": ["Finished", "Finished"]}, dtype=object
    )

    assert classified_mask(race).tolist() == [False, False]


def test_score_race_has_no_position_score_with_fewer_than_two_classified_drivers():
    race = _race_with_labels(["1", "R", "R"], ["Finished", "Retired", "Retired"])

    scores = score_race(race, pd.Series([1, 2, 3], index=race.index))

    assert scores["position_score"] is None
    assert scores["mae_positions"] == 0.0


def test_score_race_returns_every_metric_column():
    assert list(_score([1, 2, 3], [1, 2, 3])) == METRIC_COLUMNS


VALID_RACE = _finished(pd.DataFrame({"driver_id": ["a", "b"], "finish_position": [1, 2]}))


@pytest.mark.parametrize(
    ("race", "predicted", "message"),
    [
        (VALID_RACE.drop(columns="finish_position"), [1, 2], "vereiste kolommen"),
        (VALID_RACE.drop(columns="position_text"), [1, 2], "vereiste kolommen"),
        (VALID_RACE.drop(columns="status"), [1, 2], "vereiste kolommen"),
        (VALID_RACE.iloc[0:0], [], "lege race"),
        (VALID_RACE.assign(driver_id=["a", "a"]), [1, 2], "uniek en niet-leeg"),
        (VALID_RACE.assign(driver_id=["a", None]), [1, 2], "uniek en niet-leeg"),
        (VALID_RACE.assign(finish_position=[1, None]), [1, 2], "eindige waarde"),
        (VALID_RACE.assign(finish_position=[1, float("inf")]), [1, 2], "eindige waarde"),
        (VALID_RACE.assign(finish_position=[0, 2]), [1, 2], "positief"),
        (VALID_RACE, [1, None], "Voorspelde rangen moeten eindige"),
    ],
)
def test_score_race_rejects_invalid_input(race, predicted, message):
    with pytest.raises(ValueError, match=message):
        score_race(race, pd.Series(predicted, index=race.index, dtype="float64"))


def test_score_race_requires_prediction_with_the_race_index():
    with pytest.raises(ValueError, match="dezelfde index"):
        score_race(VALID_RACE, pd.Series([1, 2], index=[5, 6]))


def test_qualifying_baseline_puts_missing_positions_last():
    race = pd.DataFrame({"driver_id": ["b", "a", "c"], "quali_position": [1, 1, pd.NA]})

    predicted = QualifyingPositionBaseline().fit(pd.DataFrame()).predict(race)

    assert predicted.tolist() == [2, 1, 3]


def test_championship_baseline_uses_prior_race_and_sprint_points():
    history = pd.DataFrame(
        {
            "season": [2023, 2023, 2023, 2023],
            "driver_id": ["a", "b", "a", "b"],
            "points": [8.0, 10.0, 0.0, 0.0],
            "sprint_points": [0.0, 0.0, 5.0, 0.0],
        }
    )
    race = pd.DataFrame({"season": [2023] * 3, "driver_id": ["a", "b", "rookie"]})

    predicted = ChampionshipPointsBaseline().fit(history).predict(race)

    assert predicted.tolist() == [1, 2, 3]


def test_championship_baseline_resets_points_for_new_season():
    history = pd.DataFrame(
        {
            "season": [2022],
            "driver_id": ["a"],
            "points": [100.0],
            "sprint_points": [10.0],
        }
    )
    race = pd.DataFrame({"season": [2023, 2023], "driver_id": ["b", "a"]})

    predicted = ChampionshipPointsBaseline().fit(history).predict(race)

    assert predicted.tolist() == [2, 1]


def test_championship_baseline_uses_driver_id_for_points_ties():
    history = pd.DataFrame(
        {
            "season": [2023, 2023],
            "driver_id": ["b", "a"],
            "points": [5.0, 5.0],
            "sprint_points": [0.0, 0.0],
        }
    )
    race = pd.DataFrame({"season": [2023, 2023], "driver_id": ["b", "a"]})

    predicted = ChampionshipPointsBaseline().fit(history).predict(race)

    assert predicted.tolist() == [2, 1]


@pytest.mark.parametrize(
    ("race", "message"),
    [
        (pd.DataFrame({"quali_position": [1]}), "driver_id"),
        (pd.DataFrame({"driver_id": [], "quali_position": []}), "lege race"),
        (pd.DataFrame({"driver_id": ["a", "a"], "quali_position": [1, 2]}), "uniek"),
        (pd.DataFrame({"driver_id": ["a", None], "quali_position": [1, 2]}), "niet-leeg"),
        (pd.DataFrame({"driver_id": ["a"]}), "quali_position"),
    ],
)
def test_qualifying_baseline_rejects_invalid_race(race, message):
    with pytest.raises(ValueError, match=message):
        QualifyingPositionBaseline().predict(race)


HISTORY = pd.DataFrame(
    {"season": [2023], "driver_id": ["a"], "points": [10.0], "sprint_points": [0.0]}
)


@pytest.mark.parametrize(
    ("train", "message"),
    [
        (HISTORY.drop(columns="sprint_points"), "vereiste kolommen"),
        (HISTORY.assign(season=[None]), "niet-leeg"),
        (HISTORY.assign(driver_id=[None]), "niet-leeg"),
        (HISTORY.assign(points=[None]), "volledig"),
        (HISTORY.assign(sprint_points=[None]), "volledig"),
    ],
)
def test_championship_baseline_rejects_incomplete_history(train, message):
    with pytest.raises(ValueError, match=message):
        ChampionshipPointsBaseline().fit(train)


@pytest.mark.parametrize(
    ("race", "message"),
    [
        (pd.DataFrame({"driver_id": ["a"]}), "season"),
        (pd.DataFrame({"season": [None], "driver_id": ["a"]}), "season"),
        (pd.DataFrame({"season": [2023, 2024], "driver_id": ["a", "b"]}), "één seizoen"),
    ],
)
def test_championship_baseline_rejects_race_without_one_season(race, message):
    predictor = ChampionshipPointsBaseline().fit(HISTORY)

    with pytest.raises(ValueError, match=message):
        predictor.predict(race)


def test_backtest_uses_same_chronological_races_for_each_baseline():
    data = pd.concat([_race(2023, round_, [1, 2, 3]) for round_ in range(1, 4)])

    results = run_backtest(
        data,
        {
            "quali": QualifyingPositionBaseline,
            "points": ChampionshipPointsBaseline,
        },
        min_train_races=1,
    )

    assert results[["season", "round"]].drop_duplicates().values.tolist() == [
        [2023, 2],
        [2023, 3],
    ]
    assert results.groupby(["season", "round"])["model"].nunique().tolist() == [2, 2]
    assert results["spearman"].notna().all()


def test_backtest_rejects_duplicate_driver_in_race():
    data = pd.concat([_race(2023, 1, [1, 2]), _race(2023, 2, [1, 2])])
    data.loc[data.index[-1], "round"] = 1

    with pytest.raises(ValueError, match="moet uniek zijn"):
        run_backtest(data, {"quali": QualifyingPositionBaseline}, min_train_races=0)


def test_backtest_orders_races_across_seasons():
    data = pd.concat(
        [
            _race(2023, 1, [1, 2]),
            _race(2023, 2, [1, 2]),
            _race(2024, 1, [1, 2]),
        ],
        ignore_index=True,
    )

    results = run_backtest(
        data,
        {"quali": QualifyingPositionBaseline},
        min_train_races=2,
    )

    assert results[["season", "round"]].values.tolist() == [[2024, 1]]


def test_backtest_fits_only_on_strictly_prior_races():
    data = pd.concat([_race(2023, round_, [1, 2]) for round_ in range(1, 4)])
    training_races = []

    class RecordingPredictor:
        def fit(self, train):
            training_races.append(set(zip(train["season"], train["round"], strict=True)))
            return self

        def predict(self, race):
            return pd.Series(range(1, len(race) + 1), index=race.index)

    run_backtest(data, {"recording": RecordingPredictor}, min_train_races=1)

    assert training_races == [
        {(2023, 1)},
        {(2023, 1), (2023, 2)},
    ]


def test_backtest_requires_one_test_race_after_training_history():
    with pytest.raises(ValueError, match="Onvoldoende races"):
        run_backtest(
            _race(2023, 1, [1, 2]),
            {"quali": QualifyingPositionBaseline},
            min_train_races=1,
        )


QUALI_ONLY = {"quali": QualifyingPositionBaseline}


@pytest.mark.parametrize(
    ("data", "min_train_races", "predictors", "message"),
    [
        (_race(2023, 1, [1, 2]).drop(columns="points"), 0, QUALI_ONLY, "vereiste kolommen"),
        (_race(2023, 1, [1, 2]), -1, QUALI_ONLY, "niet-negatief geheel getal"),
        (_race(2023, 1, [1, 2]), True, QUALI_ONLY, "niet-negatief geheel getal"),
        (_race(2023, 1, [1, 2]), 1.0, QUALI_ONLY, "niet-negatief geheel getal"),
        (_race(2023, 1, [1, 2]), 0, {}, "minstens één predictor"),
        (_race(2023, 1, [1, 2]), 0, {"": QualifyingPositionBaseline}, "minstens één predictor"),
        (_race(2023, 1, [1, 2]).iloc[0:0], 0, QUALI_ONLY, "lege data"),
        (_race(2023, 1, [1, 2]).assign(round=[1, None]), 0, QUALI_ONLY, "volledig"),
    ],
)
def test_backtest_rejects_invalid_input(data, min_train_races, predictors, message):
    with pytest.raises(ValueError, match=message):
        run_backtest(data, predictors, min_train_races=min_train_races)


def test_run_baseline_backtest_writes_csv(tmp_path):
    data_dir = tmp_path / "raw"
    data_dir.mkdir()
    pd.concat(
        [_race(2023, round_, [1, 2, 3]) for round_ in range(1, 3)],
        ignore_index=True,
    ).to_parquet(data_dir / "results_2023.parquet", index=False)
    output_path = tmp_path / "output" / "backtest_baselines.csv"

    results = run_baseline_backtest(data_dir, output_path, min_train_races=1)

    assert len(results) == 2
    saved = pd.read_csv(output_path)
    assert saved["model"].tolist() == ["qualifying_position", "championship_points"]
    assert saved["round"].tolist() == [2, 2]
    assert saved.columns[-1] == "position_score"
    # De kwalificatie is in deze synthetische races de uitslag: perfect.
    assert saved.loc[0, "position_score"] == pytest.approx(100.0)


def test_ridge_predictor_ranks_lowest_predicted_finish_first():
    train = pd.DataFrame(
        {"x": [1.0, 2.0, 3.0, 4.0, 1.0, 2.0, 3.0, 4.0], "finish_position": [1, 2, 3, 4] * 2}
    )
    race = pd.DataFrame({"driver_id": ["a", "b", "c"], "x": [3.0, 1.0, 2.0]}, index=[10, 11, 12])

    predicted = RidgeFeaturePredictor(["x"]).fit(train).predict(race)

    assert predicted.index.equals(race.index)
    assert predicted.tolist() == [3, 1, 2]


def test_ridge_predictor_imputes_missing_features_from_training_data():
    train = pd.DataFrame(
        {
            "x": [1.0, 2.0, None, 4.0],
            "empty": [None] * 4,
            "finish_position": [1, 2, 3, 4],
        }
    )
    race = pd.DataFrame({"driver_id": ["a", "b"], "x": [None, 1.0], "empty": [None, None]})

    predicted = RidgeFeaturePredictor(["x", "empty"]).fit(train).predict(race)

    assert sorted(predicted.tolist()) == [1, 2]


def test_ridge_predictor_requires_fit_and_feature_columns():
    race = pd.DataFrame({"driver_id": ["a"], "x": [1.0]})

    with pytest.raises(RuntimeError, match="fit"):
        RidgeFeaturePredictor(["x"]).predict(race)
    with pytest.raises(ValueError, match="featurekolommen"):
        RidgeFeaturePredictor(["y"]).fit(pd.DataFrame({"x": [1.0], "finish_position": [1]}))
    with pytest.raises(ValueError, match="minstens één"):
        RidgeFeaturePredictor([])
