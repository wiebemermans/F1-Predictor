import numpy as np
import pandas as pd
import pytest

from f1_predictor.models.odds import (
    EVENTS,
    PROBABILITY_COLUMNS,
    RETIREMENT_WINDOW,
    SEED,
    OddsConfig,
    race_odds,
    recent_not_classified_rate,
    simulate_odds,
)

SEED_TUPLE = (0, 2024, 5)


def _ids(n: int) -> list[str]:
    return [f"d{index:02d}" for index in range(n)]


def _simulate(scores, p=0.0, temperature=1.0, seed=SEED_TUPLE, simulations=20_000):
    n = len(scores)
    p = [p] * n if np.isscalar(p) else list(p)
    return simulate_odds(_ids(n), scores, p, temperature, seed, simulations)


# --- simulate_odds: identities ---


@pytest.mark.parametrize(("n", "p"), [(6, 0.0), (12, 0.0), (12, 0.2), (20, 0.35), (1, 0.5)])
def test_probabilities_add_up_exactly_to_the_number_of_places(n, p):
    scores = np.linspace(0, 2, n)

    odds = _simulate(scores, p, simulations=2_000)

    assert odds["win_probability"].sum() == pytest.approx(1.0, abs=1e-9)
    assert odds["podium_probability"].sum() == pytest.approx(min(3, n), abs=1e-9)
    assert odds["top10_probability"].sum() == pytest.approx(min(10, n), abs=1e-9)
    assert EVENTS == {"win": 1, "podium": 3, "top10": 10}


@pytest.mark.parametrize("n", [3, 6, 12])
def test_win_is_at_most_podium_is_at_most_top10_per_driver(n):
    odds = _simulate(np.linspace(0, 3, n), 0.2, simulations=2_000)

    assert (odds["win_probability"] <= odds["podium_probability"]).all()
    assert (odds["podium_probability"] <= odds["top10_probability"]).all()


def test_fewer_than_ten_drivers_are_always_in_the_top_ten():
    odds = _simulate(np.linspace(0, 1, 6), 0.4, simulations=2_000)

    assert (odds["top10_probability"] == 1.0).all()


def test_without_retirements_the_win_chances_follow_softmax_of_the_scores():
    scores = np.array([0.0, 0.4, 0.8, 1.2, 1.6, 2.0])
    temperature = 0.8

    odds = _simulate(scores, 0.0, temperature)

    softmax = np.exp(scores / temperature) / np.exp(scores / temperature).sum()
    np.testing.assert_allclose(odds["win_probability"], softmax, atol=0.01)


def test_a_very_large_temperature_gives_near_uniform_win_chances():
    odds = _simulate([0.0, 1.0, 2.0, 3.0], 0.0, temperature=1e6)

    np.testing.assert_allclose(odds["win_probability"], 0.25, atol=0.01)


def test_a_tiny_temperature_gives_the_favourite_one_minus_the_retirement_chance():
    scores = [0.0, 1.0, 2.0, 3.0, 4.0, 5.0]

    odds = _simulate(scores, 0.3, temperature=1e-3)

    assert odds.loc[5, "win_probability"] == pytest.approx(0.7, abs=0.015)
    # Without a retirement chance the best score always wins.
    assert _simulate(scores, 0.0, temperature=1e-3)["win_probability"].tolist() == [
        0.0,
        0.0,
        0.0,
        0.0,
        0.0,
        1.0,
    ]


# --- simulate_odds: retirements ---


def test_a_driver_who_always_retires_never_wins_reaches_the_podium_or_the_top_ten():
    p = [0.0] * 12
    p[0] = 1.0
    scores = np.linspace(5, 0, 12)  # the driver who always retires has the best score

    odds = _simulate(scores, p, temperature=0.5)

    assert odds.loc[0, ["win_probability", "podium_probability", "top10_probability"]].eq(0).all()
    # The others are 11 classified drivers; the one who retires is last.
    assert odds.loc[1:, "top10_probability"].sum() == pytest.approx(10.0)


def test_retired_drivers_stay_behind_the_classified_at_any_score_scale():
    p = [0.0] * 12
    p[3] = 1.0
    scores = np.zeros(12)
    scores[3] = 1e9

    odds = _simulate(scores, p, temperature=0.01)

    assert odds.loc[3, ["win_probability", "podium_probability", "top10_probability"]].eq(0).all()
    assert odds["win_probability"].sum() == pytest.approx(1.0)


def test_with_other_retirements_the_always_retired_driver_still_never_wins():
    p = [0.2] * 12
    p[0] = 1.0

    odds = _simulate(np.linspace(5, 0, 12), p, temperature=0.5, simulations=5_000)

    assert odds.loc[0, "win_probability"] == 0.0


def test_a_retirement_chance_lowers_the_podium_chance_of_the_favourite():
    scores = np.linspace(2, 0, 20)[::-1]  # the last driver is the favourite

    without = _simulate(scores, 0.0, 0.5, simulations=5_000)
    with_retirements = _simulate(scores, 0.4, 0.5, simulations=5_000)

    assert with_retirements.loc[19, "podium_probability"] < without.loc[19, "podium_probability"]


# --- simulate_odds: reproducibility ---


def test_the_same_inputs_give_the_same_output():
    scores = np.linspace(0, 2, 12)

    first = _simulate(scores, 0.2, 0.5, simulations=3_000)
    second = _simulate(scores, 0.2, 0.5, simulations=3_000)

    pd.testing.assert_frame_equal(first, second)


def test_another_seed_gives_another_result():
    scores = np.linspace(0, 2, 12)

    first = _simulate(scores, 0.2, 0.5, seed=(0, 2024, 5), simulations=3_000)
    other_round = _simulate(scores, 0.2, 0.5, seed=(0, 2024, 6), simulations=3_000)

    assert not first.equals(other_round)


def test_the_row_order_does_not_change_the_probabilities_per_driver():
    ids = _ids(12)
    scores = np.linspace(0, 2, 12)
    p = np.linspace(0.0, 0.5, 12)
    original = simulate_odds(ids, scores, p, 0.5, SEED_TUPLE, 3_000)

    permutation = np.random.default_rng(1).permutation(12)
    permuted = simulate_odds(
        [ids[i] for i in permutation], scores[permutation], p[permutation], 0.5, SEED_TUPLE, 3_000
    )

    assert permuted["driver_id"].tolist() == [ids[i] for i in permutation]  # input order kept
    pd.testing.assert_frame_equal(
        permuted.set_index("driver_id").sort_index(), original.set_index("driver_id").sort_index()
    )


def test_a_draw_of_exactly_zero_does_not_warn(monkeypatch):
    real = np.random.default_rng

    class RngWithZero:
        """A generator whose first uniform is exactly 0, the edge case of -log(-log(u))."""

        def __init__(self, seed):
            self._generator = real(seed)

        def random(self, size):
            values = self._generator.random(size)
            values[0, 0] = 0.0
            return values

    monkeypatch.setattr(np.random, "default_rng", RngWithZero)

    with np.errstate(all="raise"):
        odds = _simulate([0.0, 1.0, 2.0], 0.0, simulations=50)

    assert odds["win_probability"].sum() == pytest.approx(1.0)


# --- simulate_odds: invalid input ---


@pytest.mark.parametrize(
    ("kwargs", "message"),
    [
        ({"scores": [0.0, np.nan, 1.0]}, "scores must be finite"),
        ({"scores": [0.0, np.inf, 1.0]}, "scores must be finite"),
        ({"temperature": 0.0}, "temperature"),
        ({"temperature": -1.0}, "temperature"),
        ({"temperature": float("nan")}, "temperature"),
        ({"temperature": True}, "temperature"),
        ({"temperature": 1e-320}, "overflow"),
        ({"not_classified": [0.0, 1.1, 0.0]}, r"\[0, 1\]"),
        ({"not_classified": [0.0, -0.1, 0.0]}, r"\[0, 1\]"),
        ({"not_classified": [0.0, np.nan, 0.0]}, r"\[0, 1\]"),
        ({"driver_ids": ["a", "b", "a"]}, "unique"),
        ({"driver_ids": ["a", "", "c"]}, "empty"),
        ({"scores": [0.0, 1.0]}, "same length"),
        ({"not_classified": [0.0, 0.0]}, "same length"),
        ({"simulations": 0}, "simulations"),
        ({"simulations": 1.5}, "simulations"),
        ({"seed": ()}, "seed"),
    ],
)
def test_invalid_inputs_are_rejected(kwargs, message):
    arguments = {
        "driver_ids": ["a", "b", "c"],
        "scores": [0.0, 1.0, 2.0],
        "not_classified": [0.0, 0.0, 0.0],
        "temperature": 1.0,
        "seed": SEED_TUPLE,
        "simulations": 10,
    }

    with pytest.raises(ValueError, match=message):
        simulate_odds(**{**arguments, **kwargs})


def test_no_drivers_are_rejected():
    with pytest.raises(ValueError, match="at least one driver"):
        simulate_odds([], [], [], 1.0, SEED_TUPLE, 10)


# --- recent_not_classified_rate ---


def _history(races: list[list[tuple[str, str]]], seasons: int = 1) -> pd.DataFrame:
    """One race per list of (position_text, status); races are numbered per season in order."""
    rows = []
    per_season = len(races) // seasons
    for number, race in enumerate(races):
        for driver, (position_text, status) in enumerate(race):
            rows.append(
                {
                    "season": 2020 + number // per_season,
                    "round": number % per_season + 1,
                    "driver_id": f"d{driver}",
                    "position_text": position_text,
                    "status": status,
                }
            )
    return pd.DataFrame(rows)


FINISHED = ("1", "Finished")
RETIRED = ("R", "Engine")


def test_the_rate_uses_only_the_last_races_of_train():
    old = [[RETIRED] * 4] * 10
    recent = [[FINISHED, FINISHED, FINISHED, RETIRED]] * RETIREMENT_WINDOW
    train = _history(old + recent, seasons=2)  # 25 races per season

    assert recent_not_classified_rate(train) == 0.25
    assert recent_not_classified_rate(train, window=100) == pytest.approx(0.4)
    assert recent_not_classified_rate(train, window=1) == 0.25


def test_the_rate_does_not_depend_on_row_order():
    train = _history([[RETIRED, FINISHED]] * 3 + [[FINISHED, FINISHED]] * 3)

    shuffled = train.sample(frac=1.0, random_state=1)

    assert recent_not_classified_rate(shuffled, window=3) == 0.0
    assert recent_not_classified_rate(shuffled, window=6) == 0.25


def test_fewer_races_than_the_window_use_all_of_them():
    train = _history([[RETIRED, FINISHED]] * 3)

    assert recent_not_classified_rate(train) == 0.5


def test_retirements_nonstarters_and_disqualifications_are_not_classified():
    train = _history(
        [
            [
                ("1", "Finished"),
                ("R", "Retired"),
                ("W", "Did not start"),
                ("D", "Disqualified"),
                ("5", "Disqualified"),  # numeric position_text, but disqualified
                ("6", "Engine"),  # retired late but classified
            ]
        ]
    )

    assert recent_not_classified_rate(train) == pytest.approx(4 / 6)


@pytest.mark.parametrize("missing", ["season", "round", "position_text", "status"])
def test_the_rate_needs_its_columns(missing):
    train = _history([[FINISHED, RETIRED]]).drop(columns=missing)

    with pytest.raises(ValueError, match=missing):
        recent_not_classified_rate(train)


def test_the_rate_rejects_an_empty_history_and_a_bad_window():
    train = _history([[FINISHED, RETIRED]])

    with pytest.raises(ValueError, match="empty"):
        recent_not_classified_rate(train.iloc[0:0])
    for window in (0, -1, True, 2.5):
        with pytest.raises(ValueError, match="window"):
            recent_not_classified_rate(train, window=window)  # type: ignore[arg-type]


def test_the_rate_rejects_missing_season_or_round():
    train = _history([[FINISHED, RETIRED]]).astype({"round": "float"})
    train.loc[0, "round"] = np.nan

    with pytest.raises(ValueError, match="complete"):
        recent_not_classified_rate(train)


# --- race_odds ---


def _race(round_number: int = 5, n: int = 12) -> pd.DataFrame:
    return pd.DataFrame(
        {"season": 2024, "round": round_number, "driver_id": _ids(n)},
        index=pd.Index(range(100, 100 + n)),
    )


def _train() -> pd.DataFrame:
    return _history([[FINISHED, FINISHED, FINISHED, RETIRED]] * 5)  # a rate of 0.25


def test_race_odds_has_the_index_of_the_race_and_the_probability_columns():
    race = _race()
    scores = pd.Series(np.linspace(2, 0, 12), index=race.index)

    odds = race_odds(scores, _train(), race, OddsConfig(0.5))

    assert odds.index.equals(race.index)
    assert list(odds.columns) == PROBABILITY_COLUMNS
    assert (odds["not_classified_probability"] == 0.25).all()
    assert odds["win_probability"].sum() == pytest.approx(1.0)
    assert odds["podium_probability"].sum() == pytest.approx(3.0)
    assert odds["top10_probability"].sum() == pytest.approx(10.0)


def test_race_odds_is_the_simulation_with_the_seed_of_the_race():
    race = _race(round_number=5)
    scores = pd.Series(np.linspace(2, 0, 12), index=race.index)

    odds = race_odds(scores, _train(), race, OddsConfig(0.5))

    expected = simulate_odds(_ids(12), scores.to_numpy(), [0.25] * 12, 0.5, (SEED, 2024, 5))
    np.testing.assert_array_equal(odds["win_probability"], expected["win_probability"])
    np.testing.assert_array_equal(odds["top10_probability"], expected["top10_probability"])
    # The same race gives the same odds again.
    pd.testing.assert_frame_equal(odds, race_odds(scores, _train(), race, OddsConfig(0.5)))


def test_race_odds_without_a_retirement_chance_has_a_rate_of_zero():
    race = _race()
    scores = pd.Series(np.linspace(2, 0, 12), index=race.index)

    odds = race_odds(scores, _train(), race, OddsConfig(0.5, retirement="none"))

    assert (odds["not_classified_probability"] == 0.0).all()
    # Nobody retires, so train is not even needed for the rate.
    assert odds["top10_probability"].sum() == pytest.approx(10.0)
    none_without_train = race_odds(
        scores, _train().iloc[0:0], race, OddsConfig(0.5, retirement="none")
    )
    pd.testing.assert_frame_equal(odds, none_without_train)


def test_race_odds_takes_its_seed_from_the_season_and_round_of_the_race():
    scores_values = np.linspace(2, 0, 12)
    first, second = _race(round_number=5), _race(round_number=6)

    odds_first = race_odds(
        pd.Series(scores_values, index=first.index), _train(), first, OddsConfig(1.0)
    )
    odds_second = race_odds(
        pd.Series(scores_values, index=second.index), _train(), second, OddsConfig(1.0)
    )

    assert not odds_first.equals(odds_second)


def test_race_odds_rejects_a_race_with_two_rounds_or_misaligned_scores():
    race = _race()
    scores = pd.Series(np.linspace(2, 0, 12), index=race.index)
    two_rounds = race.assign(round=[5] * 6 + [6] * 6)

    with pytest.raises(ValueError, match="exactly one"):
        race_odds(scores, _train(), two_rounds, OddsConfig(0.5))
    with pytest.raises(ValueError, match="same index"):
        race_odds(scores.reset_index(drop=True), _train(), race, OddsConfig(0.5))
    with pytest.raises(ValueError, match="driver_id"):
        race_odds(scores, _train(), race.drop(columns="driver_id"), OddsConfig(0.5))


# --- OddsConfig ---


def test_odds_config_defaults_to_the_recent_retirement_rate():
    assert OddsConfig(0.14).retirement == "recent"
    assert OddsConfig(1, retirement="none").temperature == 1


@pytest.mark.parametrize("temperature", [True, False, float("inf"), float("nan"), 0, -0.5, "0.1"])
def test_odds_config_rejects_an_invalid_temperature(temperature):
    with pytest.raises(ValueError, match="temperature"):
        OddsConfig(temperature)


def test_odds_config_rejects_an_unknown_retirement():
    with pytest.raises(ValueError, match="retirement"):
        OddsConfig(0.1, retirement="all")
