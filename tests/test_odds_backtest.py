"""Walk-forward odds: the folds, the temperature tuning, the odds backtest and the JSON block."""

import json
from functools import partial

import pandas as pd
import pytest
from helpers import write_raw_dir

from f1_predictor.data.load import load_all_results
from f1_predictor.evaluation.backtest import run_backtest, walk_forward_folds
from f1_predictor.evaluation.model_selection import (
    BASELINE_FACTORIES,
    half_life_candidates,
    stage_one_winners,
    tuning_candidates,
)
from f1_predictor.evaluation.odds import (
    RACE_SCORE_COLUMNS,
    REFERENCE,
    RELIABILITY_COLUMNS,
    SUMMARY_COLUMNS,
    TEMPERATURE_MULTIPLIERS,
    event_outcomes,
    odds_race_scores,
    select_odds,
)
from f1_predictor.evaluation.odds_backtest import (
    _EVENT_PROBABILITIES as _PROBABILITIES,
)
from f1_predictor.evaluation.odds_backtest import (
    RACE_COLUMNS,
    TUNING_COLUMNS,
    _log_choice,
    brier_not_classified_race,
    odds_payload,
    run_odds_backtest,
    run_odds_tuning,
)
from f1_predictor.features.build import FeatureConfig, build_features
from f1_predictor.models.baselines import QualifyingPositionBaseline
from f1_predictor.models.common import classified_mask
from f1_predictor.models.odds import RETIREMENTS, SEED, SIMULATIONS, OddsConfig, race_odds
from f1_predictor.models.train import ModelSpec
from f1_predictor.output import write_json

MIN_TRAIN_RACES = 5
N_DRIVERS = 6
FINAL = ModelSpec("ridge", "all", {"alpha": 100.0})


_raw_dir = partial(write_raw_dir, seasons=range(2019, 2023), rounds=5, retirements=True)


def _tuning_summaries() -> tuple[pd.DataFrame, pd.DataFrame]:
    """A grid and half-life summary whose rules give `FINAL` (a cheap Ridge) as the final model."""
    models = [*BASELINE_FACTORIES, *(spec.name for spec in tuning_candidates())]
    grid = pd.DataFrame(
        {
            "model": models,
            "mae_positions": [3.0 if model == FINAL.name else 3.5 for model in models],
            "podium_overlap": [2.5 if model == FINAL.name else 2.0 for model in models],
            "winner_hit": 0.5,
        }
    )
    scores = grid.set_index("model")
    rows = [scores.loc[[*BASELINE_FACTORIES]].reset_index()]
    for spec in half_life_candidates(stage_one_winners(grid)):
        plain = {key: value for key, value in spec.params.items() if key != "half_life"}
        row = scores.loc[[ModelSpec(spec.family, spec.feature_set, plain).name]].copy()
        row.index = [spec.name]
        if "half_life" in spec.params:  # weighted models are worse, so the grid winner stays
            row["mae_positions"] += 0.1
        rows.append(row.rename_axis("model").reset_index())
    return grid, pd.concat(rows, ignore_index=True)


class _Recorder:
    """A predictor that records its folds and ranks by the qualifying order."""

    def __init__(self, seen: list) -> None:
        self.seen = seen
        self.train: pd.DataFrame | None = None

    def fit(self, train: pd.DataFrame):
        self.train = train
        return self

    def predict(self, race: pd.DataFrame) -> pd.Series:
        self.seen.append((self.train, race))
        return QualifyingPositionBaseline().fit(self.train).predict(race)


# --- Folds ---


def test_walk_forward_folds_are_the_folds_of_run_backtest(tmp_path):
    data = load_all_results(_raw_dir(tmp_path))
    seen: list = []

    run_backtest(data, {"recorder": lambda: _Recorder(seen)}, MIN_TRAIN_RACES)
    folds = list(walk_forward_folds(data, MIN_TRAIN_RACES))

    assert len(folds) == len(seen) == 15  # 20 races, the first five only train
    for (season, round_number, train, race), (seen_train, seen_race) in zip(
        folds, seen, strict=True
    ):
        pd.testing.assert_frame_equal(train, seen_train)
        pd.testing.assert_frame_equal(race, seen_race)
        assert race[["season", "round"]].drop_duplicates().values.tolist() == [
            [season, round_number]
        ]
        # Strictly earlier races only.
        assert (
            (train["season"] < season)
            | ((train["season"] == season) & (train["round"] < round_number))
        ).all()
    assert folds[0][:2] == (2020, 1)  # the five races of 2019 only train


def test_walk_forward_folds_stay_in_order_for_unsorted_input(tmp_path):
    data = load_all_results(_raw_dir(tmp_path)).sample(frac=1, random_state=1)

    keys = [(season, round_number) for season, round_number, _, _ in walk_forward_folds(data, 5)]

    assert keys == sorted(keys)
    assert len(keys) == 15


def test_walk_forward_folds_need_a_race_to_test(tmp_path):
    data = load_all_results(_raw_dir(tmp_path, seasons=[2019], rounds=3))

    with pytest.raises(ValueError, match="Insufficient races"):
        next(walk_forward_folds(data, 3))


# --- Tuning ---


def test_run_odds_tuning_scores_every_candidate_on_the_validation_races(tmp_path, caplog):
    caplog.set_level("INFO")
    grid, half_life = _tuning_summaries()
    output = tmp_path / "odds_tuning.csv"

    tuning = run_odds_tuning(
        grid,
        half_life,
        _raw_dir(tmp_path),
        output,
        MIN_TRAIN_RACES,
        config=FeatureConfig(),
    )

    assert list(tuning.columns) == TUNING_COLUMNS
    assert len(tuning) == 3 * len(TEMPERATURE_MULTIPLIERS) == 63
    assert set(tuning["model"]) == {FINAL.name}  # the final model of the selection rules
    assert set(tuning["retirement"]) == {"recent", "none", "position"}
    assert tuning.groupby("temperature").size().eq(3).all()  # three options per candidate
    assert tuning["races"].eq(10).all()  # validation 2019-2021: 15 races, five only train
    assert tuning["score_spread"].nunique() == 1
    assert tuning["score_spread"].iloc[0] > 0
    assert tuning["temperature"].is_monotonic_increasing
    recent, none, position = (tuning.loc[tuning["retirement"] == name] for name in RETIREMENTS)
    assert recent["multiplier"].tolist() == none["multiplier"].tolist()
    assert position["multiplier"].tolist() == none["multiplier"].tolist()
    assert (tuning["brier_mean"] > 0).all()
    # The synthetic data has retirements, so the retirement chance changes the odds.
    by_choice = tuning.set_index(["temperature", "retirement"])["brier_podium"]
    first = tuning["temperature"].iloc[0]
    assert by_choice[(first, "recent")] != by_choice[(first, "none")]
    assert by_choice[(first, "position")] != by_choice[(first, "recent")]
    assert tuning["brier_not_classified"].between(0, 1).all()
    pd.testing.assert_frame_equal(pd.read_csv(output), tuning, check_dtype=False)
    assert not output.with_suffix(".csv.tmp").exists()
    temperature, retirement = select_odds(tuning)  # the rule runs on the output
    assert "score spread" in caplog.text
    assert f"temperature {temperature:g}" in caplog.text
    assert f"retirement {retirement}" in caplog.text


def test_run_odds_tuning_rows_are_the_scores_of_race_odds(tmp_path):
    grid, half_life = _tuning_summaries()
    raw_dir = _raw_dir(tmp_path)
    tuning = run_odds_tuning(grid, half_life, raw_dir, tmp_path / "t.csv", MIN_TRAIN_RACES)
    data = load_all_results(raw_dir)
    data = build_features(data.loc[data["season"] <= 2021], FeatureConfig())
    multiplier, temperature = tuning["multiplier"].iloc[0], tuning["temperature"].iloc[0]
    folds = list(walk_forward_folds(data, MIN_TRAIN_RACES))
    fitted = [
        FINAL.predictor(FeatureConfig(), None).fit(train.copy()).score(race.copy())
        for _, _, train, race in folds
    ]

    for retirement in RETIREMENTS:
        scored, chances = [], []
        for (_, _, train, race), scores in zip(folds, fitted, strict=True):
            odds = race_odds(scores, train, race, OddsConfig(temperature, retirement))
            scored.append(odds_race_scores(odds[_PROBABILITIES], event_outcomes(race)))
            chances.append(brier_not_classified_race(odds["not_classified_probability"], race))
        row = tuning.loc[
            (tuning["multiplier"] == multiplier) & (tuning["retirement"] == retirement)
        ].iloc[0]
        expected = pd.DataFrame(scored).astype("float64").mean()
        for column in RACE_SCORE_COLUMNS:
            assert row[column] == pytest.approx(expected[column], abs=1e-12)
        assert row["brier_not_classified"] == pytest.approx(sum(chances) / len(chances))

    # With a chance of zero the Brier score is the share not classified, whatever the temperature.
    shares = [(~classified_mask(race)).mean() for _, _, _, race in folds]
    none = tuning.loc[tuning["retirement"] == "none", "brier_not_classified"]
    assert none.nunique() == 1
    assert none.iloc[0] == pytest.approx(sum(shares) / len(shares))
    assert 0 < none.iloc[0] < 1
    # Options that know about retirements beat a chance of zero on this data.
    for retirement in ("recent", "position"):
        other = tuning.loc[tuning["retirement"] == retirement, "brier_not_classified"]
        assert other.iloc[0] < none.iloc[0]


def test_brier_not_classified_race_by_hand():
    race = pd.DataFrame(
        {
            "position_text": ["1", "R", "W", "D", "4"],
            "status": ["Finished", "Engine"] * 2 + ["Disqualified"],
        }
    )
    rates = pd.Series([0.5, 0.2, 0.0, 1.0, 0.1])

    # Outcomes 0, 1, 1, 1, 1 (the last has a number but was disqualified).
    expected = (0.25 + 0.64 + 1.0 + 0.0 + 0.81) / 5
    assert brier_not_classified_race(rates, race) == pytest.approx(expected)


def test_run_odds_tuning_ignores_the_holdout_seasons(tmp_path):
    grid, half_life = _tuning_summaries()
    with_holdout = _raw_dir(tmp_path, seasons=range(2019, 2024), name="all")
    validation_only = _raw_dir(tmp_path, seasons=range(2019, 2022), name="validation")

    full = run_odds_tuning(grid, half_life, with_holdout, tmp_path / "a.csv", MIN_TRAIN_RACES)
    only = run_odds_tuning(grid, half_life, validation_only, tmp_path / "b.csv", MIN_TRAIN_RACES)

    pd.testing.assert_frame_equal(full, only)


def test_an_edge_multiplier_as_the_choice_gives_a_warning(caplog):
    tuning = pd.DataFrame(
        {
            "retirement": ["recent", "recent"],
            "multiplier": [TEMPERATURE_MULTIPLIERS[0], TEMPERATURE_MULTIPLIERS[1]],
            "temperature": [0.01, 0.0112],
            "brier_mean": [0.08, 0.09],
        }
    )

    _log_choice(tuning)
    assert "edge of the grid" in caplog.text

    caplog.clear()
    _log_choice(tuning.assign(brier_mean=[0.09, 0.08]))
    assert "edge of the grid" not in caplog.text


# --- Backtest ---


@pytest.fixture(scope="module")
def odds_run(tmp_path_factory):
    tmp_path = tmp_path_factory.mktemp("odds")
    raw_dir = _raw_dir(tmp_path)
    grid, half_life = _tuning_summaries()
    tuning = run_odds_tuning(grid, half_life, raw_dir, tmp_path / "tuning.csv", MIN_TRAIN_RACES)
    temperature, retirement = select_odds(tuning)
    odds = OddsConfig(temperature, retirement)
    paths = {
        "output_path": tmp_path / "backtest_odds.csv",
        "summary_path": tmp_path / "odds_comparison.csv",
        "reliability_path": tmp_path / "odds_reliability.csv",
    }
    frames = run_odds_backtest(
        raw_dir, **paths, min_train_races=MIN_TRAIN_RACES, spec=FINAL, odds=odds
    )
    return raw_dir, tuning, odds, paths, frames


def test_run_odds_backtest_scores_both_forecasts_on_the_races_of_run_backtest(odds_run):
    raw_dir, _, _, _, (per_race, _, _) = odds_run
    data = build_features(load_all_results(raw_dir), FeatureConfig())
    expected = run_backtest(data, {"q": QualifyingPositionBaseline}, MIN_TRAIN_RACES)

    assert list(per_race.columns) == RACE_COLUMNS
    assert set(per_race["forecast"]) == {FINAL.name, REFERENCE}
    for forecast, rows in per_race.groupby("forecast"):
        assert (
            rows[["season", "round"]].values.tolist()
            == expected[["season", "round"]].values.tolist()
        )
        assert rows["race_name"].tolist() == expected["race_name"].tolist()
        assert rows["drivers"].eq(N_DRIVERS).all(), forecast


def test_run_odds_backtest_odds_follow_race_odds_and_keep_the_identities(odds_run):
    raw_dir, _, odds, _, (per_race, _, _) = odds_run
    data = build_features(load_all_results(raw_dir), FeatureConfig())
    model_rows = per_race.loc[per_race["forecast"] == FINAL.name].reset_index(drop=True)

    for index, (_, _, train, race) in enumerate(walk_forward_folds(data, MIN_TRAIN_RACES)):
        predictor = FINAL.predictor(FeatureConfig()).fit(train.copy())
        frame = race_odds(predictor.score(race.copy()), train, race, odds)
        assert frame["win_probability"].sum() == pytest.approx(1.0)
        assert frame["podium_probability"].sum() == pytest.approx(3.0)
        assert frame["top10_probability"].sum() == pytest.approx(min(10, len(race)))
        # The winner's probability in the CSV is the one of this same simulation.
        winner = race["finish_position"].to_numpy().argmin()
        assert model_rows.loc[index, "winner_probability"] == pytest.approx(
            frame["win_probability"].iloc[winner]
        )


def test_run_odds_backtest_writes_the_three_csvs(odds_run):
    _, _, _, paths, (per_race, summary, reliability) = odds_run

    pd.testing.assert_frame_equal(pd.read_csv(paths["output_path"]), per_race, check_dtype=False)
    saved_summary = pd.read_csv(paths["summary_path"])
    assert list(saved_summary.columns) == SUMMARY_COLUMNS
    assert len(saved_summary) == len(summary) == 6  # validation, holdout, all x two forecasts
    saved_reliability = pd.read_csv(paths["reliability_path"])
    assert list(saved_reliability.columns) == ["period", "forecast", *RELIABILITY_COLUMNS]
    assert len(saved_reliability) == len(reliability)
    assert set(summary["period"]) == {"validation", "holdout", "all"}
    reference = summary.loc[summary["forecast"] == REFERENCE]
    assert reference["delta_brier_mean"].eq(0).all()
    for path in paths.values():
        assert not path.with_suffix(".csv.tmp").exists()


def test_validation_summary_of_the_odds_backtest_equals_the_tuning_row_of_the_choice(odds_run):
    _, tuning, odds, _, (_, summary, _) = odds_run

    chosen = tuning.loc[
        (tuning["temperature"] == odds.temperature) & (tuning["retirement"] == odds.retirement)
    ].iloc[0]
    validation = summary.loc[
        (summary["period"] == "validation") & (summary["forecast"] == FINAL.name)
    ].iloc[0]

    assert validation["races"] == chosen["races"]
    for column in RACE_SCORE_COLUMNS:
        assert validation[column] == pytest.approx(chosen[column], rel=1e-12, abs=1e-15), column


def test_run_odds_backtest_is_reproducible(odds_run, tmp_path):
    raw_dir, _, odds, paths, (per_race, summary, reliability) = odds_run

    again = run_odds_backtest(
        raw_dir,
        tmp_path / "a.csv",
        tmp_path / "b.csv",
        tmp_path / "c.csv",
        MIN_TRAIN_RACES,
        spec=FINAL,
        odds=odds,
    )

    for first, second in zip((per_race, summary, reliability), again, strict=True):
        pd.testing.assert_frame_equal(first, second)


# --- JSON block ---


def test_odds_payload_groups_the_summary_and_the_reliability_per_period(odds_run, tmp_path):
    _, _, odds, _, (_, summary, reliability) = odds_run

    payload = odds_payload(summary, reliability, FINAL.name, odds)

    assert list(payload)[:7] == [
        "model",
        "reference",
        "temperature",
        "retirement",
        "simulations",
        "seed",
        "periods",
    ]
    assert payload["model"] == FINAL.name
    assert payload["reference"] == REFERENCE
    assert payload["temperature"] == odds.temperature
    assert payload["retirement"] == odds.retirement
    assert (payload["simulations"], payload["seed"]) == (SIMULATIONS, SEED)
    assert list(payload["periods"]) == ["validation", "holdout", "all"]
    for period, block in payload["periods"].items():
        assert set(block) == {"forecasts", "reliability"}
        assert [row["forecast"] for row in block["forecasts"]] == [FINAL.name, REFERENCE]
        assert all("period" not in row for row in block["forecasts"] + block["reliability"])
        # Two forecasts x three events x twelve bins.
        assert len(block["reliability"]) == 2 * 3 * 12, period
    holdout = payload["periods"]["holdout"]["forecasts"][0]
    assert set(holdout) == set(SUMMARY_COLUMNS) - {"period"}
    # NaN (empty bins) become null in the JSON file, so it stays valid JSON.
    path = tmp_path / "odds.json"
    write_json(path, payload)
    assert json.loads(path.read_text(encoding="utf-8"))["model"] == FINAL.name
