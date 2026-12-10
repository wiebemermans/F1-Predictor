"""Walk-forward odds: the folds, the temperature tuning, the odds backtest and the JSON block."""

import json

import numpy as np
import pandas as pd
import pytest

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
    select_odds,
)
from f1_predictor.evaluation.odds_backtest import (
    RACE_COLUMNS,
    TUNING_COLUMNS,
    _log_choice,
    odds_payload,
    run_odds_backtest,
    run_odds_tuning,
)
from f1_predictor.features.build import FeatureConfig, build_features
from f1_predictor.models.baselines import QualifyingPositionBaseline
from f1_predictor.models.odds import SEED, SIMULATIONS, OddsConfig, race_odds
from f1_predictor.models.train import ModelSpec
from f1_predictor.output import write_json

POINTS = {1: 25.0, 2: 18.0, 3: 15.0, 4: 12.0, 5: 10.0}
MIN_TRAIN_RACES = 5
N_DRIVERS = 6
FINAL = ModelSpec("ridge", "all", {"alpha": 100.0})


def _raw_dir(tmp_path, seasons=range(2019, 2023), rounds: int = 5, name: str = "raw"):
    """Raw season files with a swap in every finish and a retirement in about every other race."""
    rng = np.random.default_rng(0)
    raw_dir = tmp_path / name
    raw_dir.mkdir()
    for season in seasons:
        frames = []
        for round_ in range(1, rounds + 1):
            quali = rng.permutation(N_DRIVERS) + 1
            finish = quali.copy()
            first, second = rng.choice(N_DRIVERS, 2, replace=False)
            finish[[first, second]] = finish[[second, first]]
            retired = finish == N_DRIVERS if rng.random() < 0.5 else np.zeros(N_DRIVERS, bool)
            frames.append(
                pd.DataFrame(
                    {
                        "season": season,
                        "round": round_,
                        "race_name": f"Race {season}-{round_}",
                        "circuit_id": f"circuit_{round_}",
                        "driver_id": [f"d{index}" for index in range(N_DRIVERS)],
                        "constructor_id": [f"team_{index // 2}" for index in range(N_DRIVERS)],
                        "grid": quali,
                        "quali_position": pd.array(quali, dtype="Int64"),
                        "q1_seconds": 81.0 + 0.3 * quali,
                        "q2_seconds": 80.5 + 0.2 * quali,
                        "q3_seconds": 80.0 + 0.1 * quali,
                        "finish_position": finish,
                        "position_text": np.where(retired, "R", finish.astype(str)),
                        "status": np.where(retired, "Retired", "Finished"),
                        "points": [POINTS.get(position, 0.0) for position in finish],
                        "laps": 50,
                        "sprint_points": 0.0,
                    }
                )
            )
        pd.concat(frames, ignore_index=True).to_parquet(
            raw_dir / f"results_{season}.parquet", index=False
        )
    return raw_dir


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
    assert len(tuning) == 2 * len(TEMPERATURE_MULTIPLIERS) == 42
    assert set(tuning["model"]) == {FINAL.name}  # the final model of the selection rules
    assert set(tuning["retirement"]) == {"recent", "none"}
    assert tuning["races"].eq(10).all()  # validation 2019-2021: 15 races, five only train
    assert tuning["score_spread"].nunique() == 1
    assert tuning["score_spread"].iloc[0] > 0
    assert tuning["temperature"].is_monotonic_increasing
    recent, none = (tuning.loc[tuning["retirement"] == name] for name in ("recent", "none"))
    assert recent["multiplier"].tolist() == none["multiplier"].tolist()
    assert (tuning["brier_mean"] > 0).all()
    # The synthetic data has retirements, so the retirement chance changes the odds.
    by_choice = tuning.set_index(["temperature", "retirement"])["brier_podium"]
    first = tuning["temperature"].iloc[0]
    assert by_choice[(first, "recent")] != by_choice[(first, "none")]
    pd.testing.assert_frame_equal(pd.read_csv(output), tuning, check_dtype=False)
    assert not output.with_suffix(".csv.tmp").exists()
    temperature, retirement = select_odds(tuning)  # the rule runs on the output
    assert "score spread" in caplog.text
    assert f"temperature {temperature:g}" in caplog.text
    assert f"retirement {retirement}" in caplog.text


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
