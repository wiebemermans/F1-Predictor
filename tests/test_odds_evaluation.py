"""Tests for the odds scores, the lookup reference and the selection rule (evaluation/odds.py)."""

from __future__ import annotations

import math

import numpy as np
import pandas as pd
import pytest

from f1_predictor.evaluation.odds import (
    EVENTS,
    LOG_LOSS_FLOOR,
    PROBABILITY,
    REFERENCE,
    RELIABILITY_BINS,
    RETIREMENT_ORDER,
    SUMMARY_COLUMNS,
    TEMPERATURE_MULTIPLIERS,
    calibration_error,
    event_outcomes,
    is_edge_multiplier,
    odds_race_scores,
    qualifying_lookup_odds,
    reliability_by_period,
    reliability_table,
    score_spread,
    select_odds,
    summarize_odds_backtest,
    temperature_candidates,
)


def _probabilities(win, podium, top10, index=None) -> pd.DataFrame:
    return pd.DataFrame(
        {"win_probability": win, "podium_probability": podium, "top10_probability": top10},
        index=index,
    )


def _outcomes(win, podium, top10, index=None) -> pd.DataFrame:
    return pd.DataFrame({"win": win, "podium": podium, "top10": top10}, index=index, dtype=bool)


# --- event_outcomes -------------------------------------------------------------------------


def test_event_outcomes_use_the_official_finish_position():
    race = pd.DataFrame(
        {"finish_position": [1, 2, 3, 4, 10, 11, 20]}, index=list("abcdefg")
    )  # g retired and has a back-of-field position
    outcomes = event_outcomes(race)
    assert list(outcomes.columns) == ["win", "podium", "top10"]
    assert list(outcomes.index) == list(race.index)
    assert outcomes["win"].tolist() == [True] + [False] * 6
    assert outcomes["podium"].tolist() == [True, True, True] + [False] * 4
    assert outcomes["top10"].tolist() == [True] * 5 + [False] * 2
    assert (outcomes.dtypes == "bool").all()


def test_event_outcomes_reject_a_missing_or_incomplete_position():
    with pytest.raises(ValueError, match="finish_position"):
        event_outcomes(pd.DataFrame({"driver_id": ["a"]}))
    with pytest.raises(ValueError, match="incomplete"):
        event_outcomes(pd.DataFrame({"finish_position": [1.0, np.nan]}))


# --- odds_race_scores -----------------------------------------------------------------------


def test_odds_race_scores_match_a_hand_computed_race():
    # Driver a wins; podium for a, b, c; all four are in the top 10 (n = 4).
    probabilities = _probabilities(
        [0.5, 0.3, 0.2, 0.0], [0.9, 0.6, 0.5, 0.2], [1.0, 0.9, 0.8, 0.5], index=list("abcd")
    )
    outcomes = _outcomes(
        [True, False, False, False],
        [True, True, True, False],
        [True, True, True, True],
        index=list("abcd"),
    )
    scores = odds_race_scores(probabilities, outcomes)
    assert scores["drivers"] == 4
    assert scores["brier_win"] == pytest.approx((0.25 + 0.09 + 0.04 + 0.0) / 4)  # 0.095
    assert scores["brier_podium"] == pytest.approx((0.01 + 0.16 + 0.25 + 0.04) / 4)  # 0.115
    assert scores["brier_top10"] == pytest.approx((0.0 + 0.01 + 0.04 + 0.25) / 4)  # 0.075
    assert scores["brier_mean"] == pytest.approx((0.095 + 0.115 + 0.075) / 3)  # 0.095
    assert scores["winner_probability"] == 0.5
    assert scores["log_loss_win"] == pytest.approx(-math.log(0.5))


def test_odds_race_scores_floor_the_winner_probability():
    probabilities = _probabilities([0.0, 0.6, 0.4], [0.5] * 3, [0.5] * 3)
    outcomes = _outcomes([True, False, False], [True, False, False], [True] * 3)
    scores = odds_race_scores(probabilities, outcomes)
    assert scores["winner_probability"] == 0.0
    assert scores["log_loss_win"] == pytest.approx(-math.log(LOG_LOSS_FLOOR))


@pytest.mark.parametrize("wins", [[False, False, False], [True, True, False]])
def test_odds_race_scores_need_exactly_one_winner(wins):
    probabilities = _probabilities([0.4, 0.3, 0.3], [0.5] * 3, [0.5] * 3)
    outcomes = _outcomes(wins, [True] * 3, [True] * 3)
    with pytest.raises(ValueError, match="exactly one winner"):
        odds_race_scores(probabilities, outcomes)


def test_odds_race_scores_reject_mismatched_or_invalid_input():
    probabilities = _probabilities([0.5, 0.5], [0.5] * 2, [0.5] * 2, index=["a", "b"])
    outcomes = _outcomes([True, False], [True] * 2, [True] * 2, index=["a", "c"])
    with pytest.raises(ValueError, match="same index"):
        odds_race_scores(probabilities, outcomes)
    outcomes.index = ["a", "b"]
    with pytest.raises(ValueError, match="between 0 and 1"):
        odds_race_scores(probabilities.assign(win_probability=[1.2, 0.5]), outcomes)
    with pytest.raises(ValueError, match="lack columns"):
        odds_race_scores(probabilities.drop(columns="top10_probability"), outcomes)


# --- reliability_table and calibration_error ------------------------------------------------


def _two_races():
    """Two races of four drivers pooled; the podium and top-10 columns are all 1.0 and true."""
    probabilities = _probabilities([0.5, 0.3, 0.2, 0.0, 0.5, 0.25, 0.15, 0.1], [1.0] * 8, [1.0] * 8)
    outcomes = _outcomes(
        [True, False, False, False, False, True, False, False], [True] * 8, [True] * 8
    )
    return probabilities, outcomes


def test_reliability_table_has_a_fixed_shape_and_counts_per_bin():
    table = reliability_table(*_two_races())
    bins = len(RELIABILITY_BINS) - 1
    assert len(table) == bins * len(EVENTS)
    assert list(table.columns) == [
        "event",
        "bin_lower",
        "bin_upper",
        "forecasts",
        "mean_probability",
        "observed_frequency",
    ]
    win = table[table["event"] == "win"].set_index("bin_lower")
    assert win["forecasts"].sum() == 8
    # Left-closed bins: 0.5 is in [0.5, 0.6), 0.1 in [0.1, 0.2) and 0.3 in [0.3, 0.4).
    assert win.loc[0.5, "forecasts"] == 2
    assert win.loc[0.5, "mean_probability"] == pytest.approx(0.5)
    assert win.loc[0.5, "observed_frequency"] == pytest.approx(0.5)
    assert win.loc[0.1, "forecasts"] == 2
    assert win.loc[0.1, "mean_probability"] == pytest.approx(0.125)
    assert win.loc[0.1, "observed_frequency"] == 0.0
    assert win.loc[0.2, "forecasts"] == 2  # 0.2 and 0.25
    assert win.loc[0.2, "observed_frequency"] == pytest.approx(0.5)
    assert win.loc[0.3, "forecasts"] == 1
    assert win.loc[0.0, "forecasts"] == 1  # p = 0
    assert win.loc[0.0, "mean_probability"] == 0.0


def test_reliability_table_keeps_empty_bins_as_rows_with_nan_means():
    table = reliability_table(*_two_races())
    empty = table[(table["event"] == "win") & (table["bin_lower"] == 0.9)].iloc[0]
    assert empty["forecasts"] == 0
    assert math.isnan(empty["mean_probability"])
    assert math.isnan(empty["observed_frequency"])
    assert empty["bin_upper"] == 1.0


def test_probability_one_falls_in_the_last_bin():
    table = reliability_table(*_two_races())
    last = table[(table["event"] == "podium") & (table["bin_lower"] == 0.9)].iloc[0]
    assert last["bin_upper"] == 1.0
    assert last["forecasts"] == 8
    assert last["mean_probability"] == 1.0
    assert last["observed_frequency"] == 1.0
    assert table[(table["event"] == "podium")]["forecasts"].sum() == 8


def test_calibration_error_is_the_weighted_absolute_gap_over_non_empty_bins():
    errors = calibration_error(reliability_table(*_two_races()))
    assert set(errors) == set(EVENTS)
    # Win bins (n, mean p, observed): (1, 0, 0), (2, .125, 0), (2, .225, .5), (1, .3, 0),
    # (2, .5, .5), of N = 8 forecasts.
    expected = (2 * 0.125 + 2 * 0.275 + 1 * 0.3) / 8
    assert errors["win"] == pytest.approx(expected)
    assert errors["podium"] == pytest.approx(0.0)
    assert errors["top10"] == pytest.approx(0.0)


def test_calibration_error_of_an_empty_table_is_nan():
    table = reliability_table(_probabilities([], [], []), _outcomes([], [], []))
    assert len(table) == (len(RELIABILITY_BINS) - 1) * len(EVENTS)
    assert all(math.isnan(error) for error in calibration_error(table).values())


# --- qualifying_lookup_odds -----------------------------------------------------------------


def _lookup_train() -> pd.DataFrame:
    # Two races; position 1: win once, podium twice; NaN bucket: never on the podium.
    return pd.DataFrame(
        {
            "quali_position": [1, 2, 3, np.nan, 1, 2, 3, np.nan],
            "finish_position": [1, 2, 3, 4, 2, 1, 4, 5],
        }
    )


def _lookup_race(quali) -> pd.DataFrame:
    return pd.DataFrame({"quali_position": quali}, index=[f"r{i}" for i in range(len(quali))])


def test_lookup_applies_the_prior_by_hand():
    odds = qualifying_lookup_odds(_lookup_train(), _lookup_race([1, 2, np.nan, 7]))
    # Base rates: win 2/8, podium 5/8, top10 8/8. Raw win: position 1 and 2 (1 + 2 * .25) / 4 =
    # .375, NaN bucket (0 + 2 * .25) / 4 = .125, unseen position 7 gets the base rate .25.
    raw = np.array([0.375, 0.375, 0.125, 0.25])
    assert odds["win_probability"].to_numpy() == pytest.approx(raw / raw.sum())
    # Podium: position 1 and 2 (2 + 2 * .625) / 4 = .8125, NaN (0 + 1.25) / 4 = .3125, unseen .625.
    raw = np.array([0.8125, 0.8125, 0.3125, 0.625])
    assert odds["podium_probability"].to_numpy() == pytest.approx(raw * 3 / raw.sum())
    assert list(odds.index) == ["r0", "r1", "r2", "r3"]
    assert list(odds.columns) == list(PROBABILITY.values())


def test_lookup_probabilities_add_up_to_the_places():
    race = _lookup_race([1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12])
    odds = qualifying_lookup_odds(_lookup_train(), race)
    assert odds["win_probability"].sum() == pytest.approx(1.0)
    assert odds["podium_probability"].sum() == pytest.approx(3.0)
    assert odds["top10_probability"].sum() == pytest.approx(10.0)
    small = qualifying_lookup_odds(_lookup_train(), _lookup_race([1, 2, 3, 4]))
    assert small["top10_probability"].sum() == pytest.approx(4.0)  # min(10, n)
    assert (small["top10_probability"] == 1.0).all()


def test_lookup_caps_at_one_and_the_sum_may_then_be_lower():
    odds = qualifying_lookup_odds(_lookup_train(), _lookup_race([1, 2, np.nan, np.nan]))
    # Raw podium .8125, .8125, .3125, .3125 scaled by 3 / 2.25: the first two would be 1.083.
    assert odds["podium_probability"].tolist() == pytest.approx([1.0, 1.0, 5 / 12, 5 / 12])
    assert odds["podium_probability"].sum() == pytest.approx(3 - 1 / 6)
    assert odds.max().max() <= 1.0


def test_lookup_uses_only_the_train_rows():
    train = _lookup_train()
    race = _lookup_race([1, 2, np.nan, 7]).assign(finish_position=[1, 2, 3, 4])
    flipped = race.assign(finish_position=[4, 3, 2, 1])
    pd.testing.assert_frame_equal(
        qualifying_lookup_odds(train, race), qualifying_lookup_odds(train, flipped)
    )
    pd.testing.assert_frame_equal(
        qualifying_lookup_odds(train, race),
        qualifying_lookup_odds(train, race.drop(columns="finish_position")),
    )


def test_lookup_rejects_missing_columns_and_an_empty_train():
    race = _lookup_race([1, 2])
    with pytest.raises(ValueError, match="train lacks"):
        qualifying_lookup_odds(pd.DataFrame({"finish_position": [1]}), race)
    with pytest.raises(ValueError, match="race lacks"):
        qualifying_lookup_odds(_lookup_train(), pd.DataFrame({"driver_id": ["a"]}))
    with pytest.raises(ValueError, match="finish_position"):
        qualifying_lookup_odds(pd.DataFrame({"quali_position": [1]}), race)
    with pytest.raises(ValueError, match="at least one"):
        qualifying_lookup_odds(_lookup_train().iloc[:0], race)


# --- summarize_odds_backtest ----------------------------------------------------------------

RACES = [(2021, 1), (2021, 2), (2022, 1)]
BRIER = {"model": [0.08, 0.10, 0.09], REFERENCE: [0.09, 0.13, 0.08]}


def _per_race(forecasts=("model", REFERENCE), races=RACES) -> pd.DataFrame:
    rows = []
    for forecast in forecasts:
        for (season, round_), brier in zip(races, BRIER[forecast], strict=False):
            rows.append(
                {
                    "forecast": forecast,
                    "season": season,
                    "round": round_,
                    "race_name": "GP",
                    "drivers": 2,
                    "brier_win": brier,
                    "brier_podium": brier,
                    "brier_top10": brier,
                    "brier_mean": brier,
                    "log_loss_win": 1.0 if forecast == "model" else 2.0,
                    "winner_probability": 0.5,
                }
            )
    return pd.DataFrame(rows)


def _per_driver(forecasts=("model", REFERENCE)) -> pd.DataFrame:
    rows = []
    for forecast in forecasts:
        for season, round_ in RACES:
            for driver, win, podium, won in (("a", 0.6, 1.0, True), ("b", 0.4, 0.5, False)):
                rows.append(
                    {
                        "forecast": forecast,
                        "season": season,
                        "round": round_,
                        "driver_id": driver,
                        "win_probability": win,
                        "podium_probability": podium,
                        "top10_probability": 1.0,
                        "win": won,
                        "podium": True,
                        "top10": True,
                    }
                )
    return pd.DataFrame(rows)


def test_summary_has_a_row_per_period_and_forecast():
    summary = summarize_odds_backtest(_per_race(), _per_driver())
    assert list(summary.columns) == SUMMARY_COLUMNS
    assert list(zip(summary["period"], summary["forecast"], strict=True)) == [
        (period, forecast)
        for period in ("validation", "holdout", "all")
        for forecast in ("model", REFERENCE)
    ]
    assert summary.set_index(["period", "forecast"])["races"].to_dict() == {
        ("validation", "model"): 2,
        ("validation", REFERENCE): 2,
        ("holdout", "model"): 1,
        ("holdout", REFERENCE): 1,
        ("all", "model"): 3,
        ("all", REFERENCE): 3,
    }


def test_summary_means_paired_difference_and_standard_error():
    summary = summarize_odds_backtest(_per_race(), _per_driver()).set_index(["period", "forecast"])
    validation = summary.loc[("validation", "model")]
    assert validation["brier_mean"] == pytest.approx(0.09)
    assert validation["brier_win"] == pytest.approx(0.09)
    assert validation["log_loss_win"] == pytest.approx(1.0)
    assert validation["winner_probability"] == pytest.approx(0.5)
    # Differences -0.01 and -0.03: mean -0.02, std 0.01414, standard error 0.01.
    assert validation["delta_brier_mean"] == pytest.approx(-0.02)
    assert validation["delta_brier_mean_se"] == pytest.approx(0.01)
    holdout = summary.loc[("holdout", "model")]
    assert holdout["delta_brier_mean"] == pytest.approx(0.01)
    assert pd.isna(holdout["delta_brier_mean_se"])  # one race
    overall = summary.loc[("all", "model")]
    # Differences -0.01, -0.03 and 0.01: mean -0.01, std 0.02, standard error 0.02 / sqrt(3).
    assert overall["delta_brier_mean"] == pytest.approx(-0.01)
    assert overall["delta_brier_mean_se"] == pytest.approx(0.02 / math.sqrt(3))
    reference = summary.loc[("all", REFERENCE)]
    assert reference["delta_brier_mean"] == 0.0
    assert reference["delta_brier_mean_se"] == 0.0


def test_summary_has_the_calibration_error_per_event():
    summary = summarize_odds_backtest(_per_race(), _per_driver()).set_index(["period", "forecast"])
    row = summary.loc[("validation", "model")]
    # Win: p .6 (observed 1) and p .4 (observed 0), half of the forecasts each: gap .4.
    assert row["calibration_error_win"] == pytest.approx(0.4)
    # Podium: p 1.0 is right, p .5 has observed 1.0: half of the forecasts with gap .5.
    assert row["calibration_error_podium"] == pytest.approx(0.25)
    assert row["calibration_error_top10"] == pytest.approx(0.0)


def test_summary_skips_empty_periods():
    only_validation = _per_race(races=[(2020, 1), (2021, 1), (2021, 2)])
    drivers = _per_driver()
    drivers["season"] = drivers["season"].replace({2022: 2021})
    summary = summarize_odds_backtest(only_validation, drivers)
    assert set(summary["period"]) == {"validation", "all"}


def test_summary_rejects_forecasts_on_other_races_or_without_reference():
    per_race = _per_race()
    odd_one_out = per_race.drop(index=per_race.index[per_race["forecast"] == "model"][0])
    with pytest.raises(ValueError, match="same races"):
        summarize_odds_backtest(odd_one_out, _per_driver())
    with pytest.raises(ValueError, match="Reference"):
        summarize_odds_backtest(per_race[per_race["forecast"] == "model"], _per_driver())
    with pytest.raises(ValueError, match="lacks columns"):
        summarize_odds_backtest(per_race.drop(columns="brier_win"), _per_driver())


def test_summary_rejects_a_reference_scored_twice_on_one_race():
    # The model forecast comes first, so the duplicate is only met through the reference.
    per_race = _per_race()
    duplicate = per_race[per_race["forecast"] == REFERENCE].iloc[[0]]
    with pytest.raises(ValueError, match="more than once"):
        summarize_odds_backtest(pd.concat([per_race, duplicate]), _per_driver())


def test_reliability_by_period_has_every_period_forecast_event_and_bin():
    table = reliability_by_period(_per_driver())
    assert list(table.columns) == [
        "period",
        "forecast",
        "event",
        "bin_lower",
        "bin_upper",
        "forecasts",
        "mean_probability",
        "observed_frequency",
    ]
    assert len(table) == 3 * 2 * len(EVENTS) * (len(RELIABILITY_BINS) - 1)
    cell = table[
        (table["period"] == "holdout")
        & (table["forecast"] == "model")
        & (table["event"] == "win")
        & (table["bin_lower"] == 0.6)
    ].iloc[0]
    assert cell["forecasts"] == 1
    assert cell["observed_frequency"] == 1.0


# --- score_spread, temperature_candidates ---------------------------------------------------


def test_score_spread_is_the_mean_within_race_population_std():
    spread = score_spread([[1.0, 2.0, 3.0], [0.0, 4.0]])
    assert spread == pytest.approx((math.sqrt(2 / 3) + 2.0) / 2)
    assert score_spread(iter([[0.0, 2.0]])) == pytest.approx(1.0)


@pytest.mark.parametrize("scores", [[], [[1.0, 1.0], [2.0, 2.0]], [[1.0, np.nan]], [[1.0, np.inf]]])
def test_score_spread_rejects_degenerate_input(scores):
    with pytest.raises(ValueError):
        score_spread(scores)


def test_temperature_candidates_are_rounded_to_four_significant_digits():
    candidates = temperature_candidates(1.23456)
    assert len(candidates) == 21 == len(TEMPERATURE_MULTIPLIERS)
    assert candidates[0] == (0.1, 0.1235)
    assert candidates[-1] == (1.0, 1.235)
    multipliers = [m for m, _ in candidates]
    assert multipliers == sorted(multipliers)
    assert multipliers[1] / multipliers[0] == pytest.approx(10 ** (1 / 20))
    for multiplier, temperature in candidates:
        assert temperature == float(f"{1.23456 * multiplier:.4g}")
        assert temperature == float(f"{temperature:.4g}")


@pytest.mark.parametrize("spread", [0.0, -1.0, math.nan, math.inf])
def test_temperature_candidates_reject_an_invalid_spread(spread):
    with pytest.raises(ValueError, match="spread"):
        temperature_candidates(spread)


# --- select_odds ----------------------------------------------------------------------------


def _tuning(rows) -> pd.DataFrame:
    return pd.DataFrame(rows, columns=["retirement", "multiplier", "temperature", "brier_mean"])


def test_select_odds_takes_the_lowest_brier():
    summary = _tuning(
        [
            ("none", 0.5, 0.2, 0.0900),
            ("recent", 0.4, 0.15, 0.0850),
            ("recent", 0.6, 0.25, 0.0870),
        ]
    )
    assert select_odds(summary) == (0.15, "recent")


def test_select_odds_breaks_a_tie_by_larger_temperature_then_simpler_retirement():
    # Equal after rounding to 9 decimals.
    summary = _tuning(
        [
            ("recent", 0.4, 0.15, 0.0850),
            ("recent", 0.5, 0.20, 0.0850 + 1e-11),
            ("none", 0.3, 0.10, 0.0850),
        ]
    )
    assert select_odds(summary) == (0.20, "recent")
    same_temperature = _tuning([("recent", 0.5, 0.2, 0.085), ("none", 0.5, 0.2, 0.085)])
    assert select_odds(same_temperature) == (0.2, "none")
    assert select_odds(same_temperature.iloc[::-1]) == (0.2, "none")


def test_select_odds_prefers_none_then_recent_then_position_on_a_tie():
    rows = [
        ("position", 0.5, 0.2, 0.085),
        ("recent", 0.5, 0.2, 0.085),
        ("none", 0.5, 0.2, 0.085),
    ]
    assert select_odds(_tuning(rows)) == (0.2, "none")
    assert select_odds(_tuning(rows[:2])) == (0.2, "recent")
    assert select_odds(_tuning(rows[:2][::-1])) == (0.2, "recent")
    assert RETIREMENT_ORDER == ("none", "recent", "position")


def test_select_odds_accepts_position_rows_and_picks_them_when_they_are_best():
    summary = _tuning(
        [
            ("none", 0.5, 0.2, 0.0900),
            ("recent", 0.5, 0.2, 0.0880),
            ("position", 0.5, 0.2, 0.0870),
            ("position", 0.4, 0.15, 0.0890),
        ]
    )
    assert select_odds(summary) == (0.2, "position")
    # A larger temperature still wins a tie before the simpler option does.
    tie = _tuning([("position", 0.5, 0.25, 0.085), ("none", 0.4, 0.2, 0.085)])
    assert select_odds(tie) == (0.25, "position")


def test_select_odds_does_not_call_a_real_difference_a_tie():
    summary = _tuning([("none", 0.5, 0.3, 0.0851), ("recent", 0.4, 0.1, 0.0850)])
    assert select_odds(summary) == (0.1, "recent")


def test_select_odds_validates_its_input():
    good = _tuning([("none", 0.5, 0.2, 0.09)])
    with pytest.raises(ValueError, match="lacks columns"):
        select_odds(good.drop(columns="multiplier"))
    with pytest.raises(ValueError, match="empty"):
        select_odds(good.iloc[:0])
    with pytest.raises(ValueError, match="Unknown retirement"):
        select_odds(good.assign(retirement="often"))
    with pytest.raises(ValueError, match="missing"):
        select_odds(good.assign(brier_mean=np.nan))


def test_is_edge_multiplier_marks_the_ends_of_the_grid():
    assert is_edge_multiplier(TEMPERATURE_MULTIPLIERS[0])
    assert is_edge_multiplier(TEMPERATURE_MULTIPLIERS[-1])
    assert is_edge_multiplier(0.1 + 1e-9)
    assert not is_edge_multiplier(TEMPERATURE_MULTIPLIERS[1])
    assert not is_edge_multiplier(0.5)
