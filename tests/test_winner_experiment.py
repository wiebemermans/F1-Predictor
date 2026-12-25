"""The winner experiment: pole margin, no leakage, chances, holdout filter and the rule."""

import logging

import numpy as np
import pandas as pd
import pytest
from helpers import write_raw_dir

from f1_predictor.config import load_config
from f1_predictor.data.load import load_all_results
from f1_predictor.evaluation import winner_experiment as experiment
from f1_predictor.evaluation.winner_experiment import (
    POLE_SITTER,
    REFERENCE,
    SUMMARY_COLUMNS,
    WINNER_FEATURE_SETS,
    adopt,
    pole_margin,
    run_winner_experiment,
    score_races,
    select_best,
    summarize_winner,
    win_probabilities,
)
from f1_predictor.features.build import build_features, feature_columns


def _qualifying(q1, q2=None, q3=None, positions=None, round_=1) -> pd.DataFrame:
    size = len(q1)
    empty = [np.nan] * size
    return pd.DataFrame(
        {
            "season": 2020,
            "round": round_,
            "driver_id": [f"d{index}" for index in range(size)],
            "quali_position": pd.array(positions or range(1, size + 1), dtype="Int64"),
            "q1_seconds": q1,
            "q2_seconds": q2 or empty,
            "q3_seconds": q3 or empty,
        }
    )


@pytest.fixture(scope="module")
def data(tmp_path_factory) -> pd.DataFrame:
    raw_dir = write_raw_dir(
        tmp_path_factory.mktemp("winner"), [2020, 2021], rounds=6, retirements=True
    )
    return load_all_results(raw_dir)


@pytest.fixture(scope="module")
def config():
    project = load_config()
    object.__setattr__(project.backtest, "min_train_races", 8)
    return project


@pytest.fixture(scope="module")
def per_race(data, config) -> pd.DataFrame:
    return score_races(data, config)


# --- The pole margin ---


def test_pole_margin_uses_the_last_common_session_on_the_pole_row_only():
    race = _qualifying([90.0, 90.0, 90.0], q2=[85.0, 85.0, 85.0], q3=[80.0, 80.4, 81.0])

    assert pole_margin(race).tolist() == pytest.approx([0.5, 0.0, 0.0])
    # P2 has no Q3 time: the margin comes from Q2.
    race.loc[1, "q3_seconds"] = np.nan
    race.loc[1, "q2_seconds"] = 85.85
    assert pole_margin(race).tolist() == pytest.approx([1.0, 0.0, 0.0])


@pytest.mark.parametrize(
    "race",
    [
        _qualifying([np.nan, 90.0, 91.0]),  # pole sitter without a time
        _qualifying([90.0, np.nan, 91.0]),  # P2 without a time
        _qualifying([90.0, 91.0, 92.0], positions=[1, 1, 3]),  # shared first place
        _qualifying([90.0, 91.0, 92.0], positions=[2, 3, 4]),  # no pole sitter
        _qualifying([90.0, 91.0, 92.0], positions=[1, None, 3]),  # nobody on P2
    ],
)
def test_pole_margin_is_zero_without_a_measured_lead(race):
    assert pole_margin(race).tolist() == [0.0, 0.0, 0.0]


def test_pole_margin_reads_only_the_qualifying_of_its_own_race():
    first = _qualifying([80.0, 80.8], round_=1)
    later = _qualifying([80.0, 82.0], round_=2)
    both = pd.concat([first, later], ignore_index=True).assign(finish_position=1)

    assert pole_margin(both).tolist() == pytest.approx([1.0, 0.0, 2.5, 0.0])
    changed = both.assign(q1_seconds=[80.0, 80.8, 80.0, 90.0], finish_position=2)
    assert pole_margin(changed).iloc[:2].tolist() == pytest.approx([1.0, 0.0])


def test_the_configured_features_are_unchanged_by_the_experiment(config):
    assert "pole_margin_pct" not in feature_columns(config.features)


# --- The forecasts ---


def test_the_model_chances_add_up_to_one_per_race(data, config):
    table = build_features(data, config.features)
    table = table.assign(pole_margin_pct=pole_margin(table))
    is_test = (table["season"] == 2021) & (table["round"] == 6)

    for columns in WINNER_FEATURE_SETS.values():
        probability = win_probabilities(table[~is_test], table[is_test], columns, 1.0)
        assert probability.sum() == pytest.approx(1.0)
        assert (probability >= 0).all()
        assert probability.index.equals(table[is_test].index)


def test_every_forecast_is_scored_on_the_same_races(per_race):
    counts = per_race.groupby("candidate").size()

    assert len(counts) == 2 + 9 + 3
    assert (counts == 12 - 8).all()
    without_chances = per_race["candidate"].str.startswith("pole_")
    assert per_race.loc[without_chances, "log_loss_win"].isna().all()
    assert per_race.loc[~without_chances, "log_loss_win"].notna().all()


def test_later_results_do_not_change_earlier_forecasts(data, config, per_race):
    changed = data.copy()
    later = (changed["season"] == 2021) & (changed["round"] >= 5)
    field = changed.loc[later].groupby("round")["finish_position"].transform("max")
    changed.loc[later, "finish_position"] = field + 1 - changed.loc[later, "finish_position"]
    changed.loc[later, ["points", "position_text", "status"]] = [0.0, "R", "Retired"]
    changed.loc[later, "position_text"] = changed.loc[later, "finish_position"].astype(str)
    changed.loc[(changed["season"] == 2021) & (changed["round"] == 6), "q3_seconds"] += 5.0

    again = score_races(changed, config)

    def earlier(frame):
        return frame.loc[(frame["season"] < 2021) | (frame["round"] < 5)]

    pd.testing.assert_frame_equal(earlier(again), earlier(per_race), check_exact=True)
    # The forecast of a race itself does not read its result either.
    columns = ["candidate", "predicted_driver", "predicted_probability"]
    at_five = (per_race["season"] == 2021) & (per_race["round"] == 5)
    pd.testing.assert_frame_equal(
        again.loc[at_five, columns], per_race.loc[at_five, columns], check_exact=True
    )


def test_the_override_rule_follows_the_favourite_only_beyond_the_margin(data, config, monkeypatch):
    # Odds that favour the last qualifier: 6/21 against 1/21 for the pole sitter, a lead of 0.238.
    def reversed_odds(scores, train, race, odds):
        quali = race["quali_position"].astype("float64")
        return pd.DataFrame({"win_probability": quali / quali.sum()})

    monkeypatch.setattr(experiment, "race_odds", reversed_odds)

    scored = score_races(data, config).set_index(["candidate", "season", "round"])

    drivers = scored["predicted_driver"]
    pole, favourite = drivers.loc[POLE_SITTER], drivers.loc[REFERENCE]
    assert (favourite != pole).all()
    for margin, expected in ((0.10, favourite), (0.20, favourite), (0.30, pole)):
        name = f"pole_unless_margin_{margin:g}"
        pd.testing.assert_series_equal(drivers.loc[name], expected, check_names=False)


def test_the_override_margin_is_the_lead_over_the_pole_sitter(data, config, monkeypatch):
    # The favourite has 0.35, above every margin, but leads the pole sitter by only 0.15.
    def close_odds(scores, train, race, odds):
        quali = race["quali_position"].astype("float64")
        chance = quali.map({1.0: 0.20, 2.0: 0.35}).fillna(0.45 / (len(race) - 2))
        return pd.DataFrame({"win_probability": chance})

    monkeypatch.setattr(experiment, "race_odds", close_odds)

    drivers = score_races(data, config).set_index(["candidate", "season", "round"])[
        "predicted_driver"
    ]
    for margin, expected in ((0.10, REFERENCE), (0.20, POLE_SITTER), (0.30, POLE_SITTER)):
        name = f"pole_unless_margin_{margin:g}"
        pd.testing.assert_series_equal(drivers.loc[name], drivers.loc[expected], check_names=False)


def _races(count: int) -> pd.DataFrame:
    """Races of four in which the driver on position n finishes n-th."""
    position = np.tile([1.0, 2.0, 3.0, 4.0], count)
    return pd.DataFrame({"start_position": position, "finish_position": position})


def test_the_label_is_the_win_and_not_a_good_finish():
    probability = win_probabilities(_races(50), _races(1), ["start_position"], 1.0)

    # With "in the first three" as the label, the first three would get about a third each.
    assert probability.iloc[0] > 0.5


def test_the_scaling_comes_from_the_training_rows_only():
    train, race = _races(20), _races(1)
    outlier = race.assign(start_position=[1.0, 2.0, 3.0, 500.0])

    usual = win_probabilities(train, race, ["start_position"], 1.0)
    changed = win_probabilities(train, outlier, ["start_position"], 1.0)

    # A strange value of one driver leaves the proportions between the others alone.
    assert changed[0] / changed[1] == pytest.approx(usual[0] / usual[1])
    # The unit of a feature does not matter either.
    scaled = [frame.assign(start_position=frame["start_position"] * 100) for frame in (train, race)]
    pd.testing.assert_series_equal(win_probabilities(*scaled, ["start_position"], 1.0), usual)


def test_a_missing_value_gets_the_median_of_the_training_rows():
    train = _races(20)
    missing = _races(1).assign(start_position=[1.0, 2.0, 40.0, np.nan])
    filled = missing.assign(start_position=[1.0, 2.0, 40.0, 2.5])

    pd.testing.assert_series_equal(
        win_probabilities(train, missing, ["start_position"], 1.0),
        win_probabilities(train, filled, ["start_position"], 1.0),
    )


def test_equal_chances_go_to_the_first_driver_id():
    race = pd.DataFrame({"driver_id": ["c", "a", "b"]})

    assert experiment._favourite(race, pd.Series([0.4, 0.4, 0.2])) == 1


def test_a_race_without_exactly_one_winner_is_an_error(data, config):
    shared = data.copy()
    last = (shared["season"] == 2021) & (shared["round"] == 6) & (shared["finish_position"] == 2)
    shared.loc[last, "finish_position"] = 1

    with pytest.raises(ValueError, match="exactly one winner"):
        score_races(shared, config)


def test_the_experiment_needs_the_odds_section(data, config):
    class NoOdds:
        odds = None

    with pytest.raises(ValueError, match="odds section"):
        score_races(data, NoOdds())


# --- Summary and rule ---


def test_the_summary_pairs_every_candidate_with_the_reference(per_race):
    summary = summarize_winner(per_race).set_index("candidate")

    loss = per_race.pivot(index=["season", "round"], columns="candidate", values="log_loss_win")
    difference = (loss["logistic_pole_c1"] - loss[REFERENCE]).astype(float)
    row = summary.loc["logistic_pole_c1"]
    assert row["delta_log_loss_win"] == pytest.approx(difference.mean())
    assert row["delta_log_loss_win_se"] == pytest.approx(difference.std(ddof=1) / 2.0)
    assert summary.loc[REFERENCE, "delta_log_loss_win"] == 0.0
    assert pd.isna(summary.loc[POLE_SITTER, "log_loss_win"])
    assert summary.loc[POLE_SITTER, "winners"] <= 4


@pytest.mark.parametrize(
    ("delta", "winners", "expected"),
    [
        (-0.11, 5, True),
        (-0.11, 6, True),
        (-0.10, 5, False),  # exactly one standard error is not more than one
        (-0.11, 4, False),  # one winner fewer than the pole sitter
        (0.20, 9, False),
    ],
)
def test_adopt_needs_both_conditions(delta, winners, expected):
    assert adopt(delta, 0.10, winners, 5) is expected


def test_select_best_breaks_a_tie_on_features_and_then_c():
    def row(kind, feature_set, c, loss):
        return {"kind": kind, "feature_set": feature_set, "C": c, "log_loss_win": loss}

    summary = pd.DataFrame(
        [
            row("reference", None, None, 0.5),
            row("model", "form", 0.01, 1.0),
            row("model", "pole", 1.0, 1.0),
            row("model", "pole", 0.1, 1.0 + 1e-12),
        ]
    )

    best = select_best(summary)

    assert (best["feature_set"], best["C"]) == ("pole", 0.1)
    summary.loc[1, "log_loss_win"] = 0.9
    assert select_best(summary)["feature_set"] == "form"


# --- The run ---


def test_the_run_never_reads_the_holdout_and_is_deterministic(tmp_path, config, caplog):
    caplog.set_level(logging.INFO)
    raw_dir = write_raw_dir(tmp_path, [2020, 2021], rounds=6)
    (raw_dir / "results_2022.parquet").write_bytes(b"not parquet: reading this would fail")
    first, second = tmp_path / "first.csv", tmp_path / "second.csv"

    summary = run_winner_experiment(raw_dir, first, config=config)
    run_winner_experiment(raw_dir, second, config=config)

    assert list(summary.columns) == SUMMARY_COLUMNS
    assert (summary["races"] == 12 - 8).all()
    assert first.read_bytes() == second.read_bytes()
    pole_winners = summary.loc[summary["candidate"] == POLE_SITTER, "winners"].iloc[0]
    best = select_best(summary)
    verdict = adopt(
        best["delta_log_loss_win"], best["delta_log_loss_win_se"], best["winners"], pole_winners
    )
    conclusion = f"against {pole_winners} for the pole sitter: {'adopt' if verdict else 'do not'}"
    assert conclusion in caplog.text


@pytest.mark.parametrize(("argv", "expected"), [(["x.csv"], {"output_path"}), ([], set())])
def test_main_passes_the_configuration_and_an_optional_output(monkeypatch, argv, expected):
    calls = []
    monkeypatch.setattr(experiment, "run_winner_experiment", lambda **kw: calls.append(kw))

    experiment.main(argv)

    assert set(calls[0]) == {"config", *expected}
