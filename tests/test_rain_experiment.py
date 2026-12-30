"""The rain experiment: labels, no leakage, leave one out, the holdout filter and the rule."""

import logging

import numpy as np
import pandas as pd
import pytest
from helpers import write_raw_dir

from f1_predictor.config import load_config
from f1_predictor.data.load import load_all_results
from f1_predictor.evaluation import rain_experiment as experiment
from f1_predictor.evaluation.odds import event_outcomes, odds_race_scores
from f1_predictor.evaluation.rain_experiment import (
    best_temperature,
    continue_with_forecasts,
    leave_one_out,
    load_rain_labels,
    run_rain_experiment,
    score_races,
    summarize_rain,
)
from f1_predictor.features.build import build_features
from f1_predictor.models.odds import race_odds

FLAGS = ["wet", "rain_tyres", "excluded"]


def _labels(wet, rain_tyres=(), excluded=()) -> pd.DataFrame:
    """Labels for 2020 and 2021, six rounds each; the arguments are (season, round) keys."""
    keys = [(season, round_) for season in (2020, 2021) for round_ in range(1, 7)]
    rows = [[*key, *(int(key in chosen) for chosen in (wet, rain_tyres, excluded))] for key in keys]
    return pd.DataFrame(rows, columns=["season", "round", *FLAGS])


# Test races are 2020 round 5 and later (`min_train_races` 4).
LABELS = _labels(
    wet=[(2020, 5), (2020, 6), (2021, 2), (2021, 4), (2021, 6)],
    rain_tyres=[(2020, 6), (2021, 2), (2021, 6)],
    excluded=[(2021, 6)],
)


@pytest.fixture(scope="module")
def config():
    project = load_config()
    object.__setattr__(project.backtest, "min_train_races", 4)
    return project


@pytest.fixture(scope="module")
def data(tmp_path_factory) -> pd.DataFrame:
    raw_dir = write_raw_dir(
        tmp_path_factory.mktemp("rain"), [2020, 2021], rounds=6, retirements=True
    )
    return load_all_results(raw_dir)


@pytest.fixture(scope="module")
def labels() -> pd.DataFrame:
    return LABELS.set_index(["season", "round"]).astype(bool)


@pytest.fixture(scope="module")
def scored(data, labels, config):
    return score_races(data, labels, config)


# --- The labels ---


def test_the_recorded_labels_cover_the_validation_races():
    labels = load_rain_labels()

    assert len(labels) == 140
    assert labels.index.min() == (2015, 2)
    assert labels.index.max() == (2021, 22)
    counted = labels[~labels["excluded"]]
    assert (counted["wet"].sum(), counted["rain_tyres"].sum()) == (17, 15)
    assert labels.index[labels["excluded"]].tolist() == [(2021, 12)]
    # Rain tyres imply a wet race.
    assert labels.loc[labels["rain_tyres"], "wet"].all()


@pytest.mark.parametrize(
    ("change", "message"),
    [
        (lambda frame: frame.drop(columns="wet"), "lack columns"),
        (lambda frame: pd.concat([frame, frame.head(1)]), "one row per race"),
        (lambda frame: frame.assign(wet=2), "0 or 1"),
        (lambda frame: frame.assign(wet=np.nan), "0 or 1"),
    ],
)
def test_unusable_labels_are_rejected(tmp_path, change, message):
    path = tmp_path / "labels.csv"
    change(LABELS).to_csv(path, index=False)

    with pytest.raises(ValueError, match=message):
        load_rain_labels(path)


def test_a_race_without_a_label_is_an_error(data, labels, config):
    with pytest.raises(ValueError, match="No rain label for 2021 round 6"):
        score_races(data, labels.drop(index=(2021, 6)), config)


# --- The scores ---


def test_the_reference_is_the_current_odds(data, config, scored):
    table = build_features(data, config.features)
    is_race = (table["season"] == 2021) & (table["round"] == 6)
    train, race = table[~is_race], table[is_race]
    predictor = config.final_spec.predictor(config.features).fit(train)
    odds = race_odds(predictor.score(race), train, race, config.odds)

    row = scored[0].iloc[-1]
    assert (row["season"], row["round"]) == (2021, 6)
    expected = odds_race_scores(odds, event_outcomes(race))
    assert row["brier_mean"] == pytest.approx(expected["brier_mean"], abs=1e-12)
    assert row["log_loss_win"] == pytest.approx(expected["log_loss_win"], abs=1e-12)


def test_the_labels_do_not_change_the_reference(data, labels, config, scored):
    again, _ = score_races(data, ~labels, config)

    columns = ["season", "round", *experiment.MEASURES]
    pd.testing.assert_frame_equal(again[columns], scored[0][columns], check_exact=True)


def test_later_results_do_not_change_earlier_scores(data, labels, config, scored):
    changed = data.copy()
    last = (changed["season"] == 2021) & (changed["round"] == 6)
    field = changed.loc[last, "finish_position"].max()
    changed.loc[last, "finish_position"] = field + 1 - changed.loc[last, "finish_position"]

    again, _ = score_races(changed, labels, config)

    pd.testing.assert_frame_equal(again.iloc[:-1], scored[0].iloc[:-1], check_exact=True)
    assert again.iloc[-1]["brier_mean"] != scored[0].iloc[-1]["brier_mean"]


def test_the_grid_has_the_wet_races_that_count_at_21_temperatures(scored):
    per_race, grid = scored

    assert grid.shape == (4, 21)
    keys = per_race.loc[grid.index, ["season", "round"]].itertuples(index=False, name=None)
    assert list(keys) == [(2020, 5), (2020, 6), (2021, 2), (2021, 4)]


def test_the_experiment_needs_the_odds_section(data, labels):
    class NoOdds:
        odds = None

    with pytest.raises(ValueError, match="odds section"):
        score_races(data, labels, NoOdds())


# --- The wet temperature ---


def test_leave_one_out_never_uses_the_race_itself():
    # Race 0 alone prefers 0.1; the other two prefer 0.2, so race 0 gets 0.2 and pays for it.
    grid = pd.DataFrame({0.1: [0.0, 0.5, 0.5], 0.2: [0.9, 0.4, 0.4]})

    result = leave_one_out(grid)

    assert result["wet_temperature"].tolist() == [0.2, 0.1, 0.1]
    assert result["brier_mean_wet_temperature"].tolist() == [0.9, 0.5, 0.5]


def test_a_tie_goes_to_the_larger_temperature():
    grid = pd.DataFrame({0.1: [0.5, 0.5], 0.3: [0.5, 0.5 + 1e-12], 0.2: [0.5, 0.5]})

    assert best_temperature(grid) == 0.3


def test_leave_one_out_needs_two_races():
    with pytest.raises(ValueError, match="at least two"):
        leave_one_out(pd.DataFrame({0.1: [0.5]}))


# --- Summary and rule ---


def test_the_summary_leaves_out_the_excluded_race(scored):
    per_race, grid = scored
    summary = summarize_rain(per_race, grid).set_index("label")

    assert summary["wet_races"].to_dict() == {"wet": 4, "rain_tyres": 2}
    assert summary["dry_races"].to_dict() == {"wet": 3, "rain_tyres": 5}

    row, counted = summary.loc["wet"], per_race[~per_race["excluded"]]
    wet, dry = counted[counted["wet"]], counted[~counted["wet"]]
    gap = wet["mae_positions"].mean() - dry["mae_positions"].mean()
    assert row["mae_positions_gap"] == pytest.approx(gap)
    variance = wet["mae_positions"].var() / 4 + dry["mae_positions"].var() / 3
    assert row["mae_positions_gap_se"] == pytest.approx(variance**0.5)

    delta = leave_one_out(grid)["brier_mean_wet_temperature"] - wet["brier_mean"]
    assert row["delta_brier_mean"] == pytest.approx(delta.mean())
    assert row["delta_brier_mean_se"] == pytest.approx(delta.std(ddof=1) / 2.0)
    in_sample = grid[row["best_temperature"]] - wet["brier_mean"]
    assert row["delta_in_sample"] == pytest.approx(in_sample.mean())
    # Chosen and scored on the same races is at least as good as every fixed temperature.
    assert row["delta_in_sample"] <= (grid.mean() - wet["brier_mean"].mean()).min() + 1e-9


@pytest.mark.parametrize(
    ("delta", "expected"), [(-0.21, True), (-0.2, False), (-0.15, False), (0.5, False)]
)
def test_continue_needs_more_than_two_standard_errors(delta, expected):
    assert continue_with_forecasts(delta, 0.1) is expected


# --- The run ---


def test_the_run_never_reads_the_holdout_and_is_deterministic(tmp_path, config, caplog):
    caplog.set_level(logging.INFO)
    raw_dir = write_raw_dir(tmp_path, [2020, 2021], rounds=6)
    (raw_dir / "results_2022.parquet").write_bytes(b"not parquet: reading this would fail")
    labels_path = tmp_path / "labels.csv"
    LABELS.to_csv(labels_path, index=False)
    first, second = tmp_path / "first", tmp_path / "second"

    summary = run_rain_experiment(raw_dir, first, labels_path, config=config)
    run_rain_experiment(raw_dir, second, labels_path, config=config)

    names = ["rain_experiment.csv", "rain_experiment_summary.csv"]
    assert sorted(path.name for path in first.iterdir()) == names
    for name in names:
        assert (first / name).read_bytes() == (second / name).read_bytes()
    per_race = pd.read_csv(first / names[0])
    assert per_race["wet_temperature"].notna().sum() == 4
    row = summary.iloc[0]
    verdict = continue_with_forecasts(row["delta_brier_mean"], row["delta_brier_mean_se"])
    assert caplog.messages[-1].endswith("continue" if verdict else "stop")


@pytest.mark.parametrize(("argv", "expected"), [(["x"], {"output_dir"}), ([], set())])
def test_main_passes_the_configuration_and_an_optional_output(monkeypatch, argv, expected):
    calls = []
    monkeypatch.setattr(experiment, "run_rain_experiment", lambda **kw: calls.append(kw))

    experiment.main(argv)

    assert set(calls[0]) == {"config", *expected}
