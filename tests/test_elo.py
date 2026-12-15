"""Tests of the Elo rating: core (`features/elo.py`), feature group and `EloPredictor`."""

import math

import numpy as np
import pandas as pd
import pytest

from f1_predictor.config import load_config
from f1_predictor.evaluation.backtest import walk_forward_folds
from f1_predictor.features.build import FeatureConfig, build_features, feature_columns
from f1_predictor.features.elo import (
    ELO_COLUMNS,
    ELO_INITIAL,
    EloParams,
    EloState,
    elo_pre_race,
    elo_state,
)
from f1_predictor.models.elo import EloPredictor

TEAMS = {"a1": "team_a", "a2": "team_a", "b1": "team_b", "b2": "team_b"}
PARAMS = EloParams(k_driver=30.0, k_team=60.0, reversion_driver=0.5, reversion_team=0.25)
NO_REVERSION = EloParams(k_driver=30.0, k_team=60.0, reversion_driver=0.0, reversion_team=0.0)
NOT_CLASSIFIED_STATUSES = ("Disqualified", "Excluded")


def _race(
    season: int,
    round_: int,
    order: list[str],
    *,
    codes: dict[str, tuple[str, str]] | None = None,
    teams: dict[str, str] | None = None,
) -> pd.DataFrame:
    """One race: `order` lists the drivers by finish. `codes` overrides (position_text, status)."""
    teams = TEAMS if teams is None else teams
    codes = codes or {}
    rows = []
    for position, driver in enumerate(order, start=1):
        position_text, status = codes.get(driver, (str(position), "Finished"))
        rows.append(
            {
                "season": season,
                "round": round_,
                "driver_id": driver,
                "constructor_id": teams[driver],
                "finish_position": position,
                "position_text": position_text,
                "status": status,
            }
        )
    return pd.DataFrame(rows)


def _data(*races: pd.DataFrame) -> pd.DataFrame:
    return pd.concat(races, ignore_index=True)


def _row(table: pd.DataFrame, season: int, round_: int, driver: str) -> pd.Series:
    row = table[
        table["season"].eq(season) & table["round"].eq(round_) & table["driver_id"].eq(driver)
    ]
    assert len(row) == 1
    return row.iloc[0]


def _win_probability(strength_difference: float) -> float:
    """Probability of the driver whose opponent is `strength_difference` points stronger."""
    return 1.0 / (1.0 + 10.0 ** (strength_difference / 400.0))


# --- A straightforward scalar implementation as reference for the vectorized one ---


def _is_classified(position_text: object, status: object) -> bool:
    return (
        isinstance(position_text, str)
        and position_text.isdigit()
        and status not in NOT_CLASSIFIED_STATUSES
    )


def _reference_lineage(constructor_id: str) -> str:
    """The one rename of the test data: Racing Point became Aston Martin."""
    return "force_india" if constructor_id in ("racing_point", "aston_martin") else constructor_id


def _reference_pre_race(data: pd.DataFrame, params: EloParams) -> dict[tuple, tuple]:
    """Pre-race `(D, T, expected share)` per (season, round, driver), with loops over pairs."""
    drivers: dict[str, float] = {}
    teams: dict[str, float] = {}
    season = None
    result = {}
    for (race_season, race_round), race in data.groupby(["season", "round"], sort=True):
        if season is not None and race_season != season:
            drivers = {
                k: 1500 + (1 - params.reversion_driver) * (v - 1500) for k, v in drivers.items()
            }
            teams = {k: 1500 + (1 - params.reversion_team) * (v - 1500) for k, v in teams.items()}
        season = race_season
        entries = list(race.itertuples(index=False))
        strength = {
            entry.driver_id: drivers.get(entry.driver_id, 1500.0)
            + teams.get(_reference_lineage(entry.constructor_id), 1500.0)
            for entry in entries
        }
        for entry in entries:
            others = [other for other in entries if other.driver_id != entry.driver_id]
            share = (
                sum(
                    _win_probability(strength[o.driver_id] - strength[entry.driver_id])
                    for o in others
                )
                / len(others)
                if others
                else 0.5
            )
            result[(race_season, race_round, entry.driver_id)] = (
                drivers.get(entry.driver_id, 1500.0),
                teams.get(_reference_lineage(entry.constructor_id), 1500.0),
                share,
            )
        finishers = sorted(
            (e for e in entries if _is_classified(e.position_text, e.status)),
            key=lambda e: (e.finish_position, e.driver_id),
        )
        count = len(finishers)
        if count < 2:
            continue
        driver_change: dict[str, float] = {}
        team_change: dict[str, float] = {}
        for place, entry in enumerate(finishers):
            expected = sum(
                _win_probability(strength[o.driver_id] - strength[entry.driver_id])
                for o in finishers
                if o.driver_id != entry.driver_id
            )
            surprise = ((count - 1 - place) - expected) / (count - 1)
            driver_change[entry.driver_id] = params.k_driver * surprise
            team = _reference_lineage(entry.constructor_id)
            team_change[team] = team_change.get(team, 0.0) + params.k_team * surprise
        for entry in finishers:
            drivers[entry.driver_id] = (
                drivers.get(entry.driver_id, 1500.0) + driver_change[entry.driver_id]
            )
        for team, change in team_change.items():
            teams[team] = teams.get(team, 1500.0) + change
    return result


def _random_data(seed: int = 0) -> pd.DataFrame:
    """Three seasons of ten drivers: changing teams, a rename, retirements, disqualifications,
    a field that varies in size, and all columns that `build_features` needs."""
    rng = np.random.default_rng(seed)
    pool = [f"d{index:02d}" for index in range(10)]
    frames = []
    for season in (2021, 2022, 2023):
        # Aston Martin is the renamed Racing Point team; two lineages never meet in one race.
        team_ids = ["alpha", "racing_point" if season == 2021 else "aston_martin", "beta", "gamma"]
        team_of = {driver: team_ids[rng.integers(len(team_ids))] for driver in pool}
        for round_ in range(1, 6):
            field = sorted(rng.choice(pool, size=rng.integers(1, len(pool) + 1), replace=False))
            order = list(rng.permutation(field))
            race = _race(season, round_, order, teams=team_of)
            draw = rng.random(len(order))
            race["position_text"] = np.where(draw < 0.2, "R", race["position_text"])
            race["status"] = np.where(draw < 0.2, "Retired", race["status"])
            race["status"] = np.where(draw > 0.9, "Disqualified", race["status"])
            race["circuit_id"] = f"circuit_{round_}"
            race["quali_position"] = pd.array(rng.permutation(len(order)) + 1, dtype="Int64")
            race["points"] = 0.0
            race["sprint_points"] = 0.0
            frames.append(race)
    return _data(*frames)


# --- Parameters ---


def test_elo_params_accept_valid_values():
    params = EloParams(k_driver=1, k_team=40.5, reversion_driver=0, reversion_team=1)

    assert params.k_team == 40.5
    assert (params.reversion_driver, params.reversion_team) == (0, 1)


@pytest.mark.parametrize(
    ("kwargs", "field"),
    [
        ({"k_driver": 0.0}, "k_driver"),
        ({"k_driver": -3.0}, "k_driver"),
        ({"k_driver": True}, "k_driver"),
        ({"k_team": math.nan}, "k_team"),
        ({"k_team": math.inf}, "k_team"),
        ({"k_team": "32"}, "k_team"),
        ({"reversion_driver": -0.01}, "reversion_driver"),
        ({"reversion_driver": 1.01}, "reversion_driver"),
        ({"reversion_driver": True}, "reversion_driver"),
        ({"reversion_team": math.nan}, "reversion_team"),
        ({"reversion_team": None}, "reversion_team"),
    ],
)
def test_elo_params_reject_invalid_values_and_name_the_field(kwargs, field):
    values = {"k_driver": 32.0, "k_team": 32.0, "reversion_driver": 0.25, "reversion_team": 0.25}

    with pytest.raises(ValueError, match=field):
        EloParams(**{**values, **kwargs})


@pytest.mark.parametrize(
    "field", ["elo_k_driver", "elo_k_team", "elo_reversion_driver", "elo_reversion_team"]
)
def test_feature_config_error_names_the_elo_field(field):
    with pytest.raises(ValueError, match=field):
        FeatureConfig(**{field: math.nan})


def test_feature_config_exposes_elo_params():
    config = FeatureConfig(
        elo_k_driver=10.0, elo_k_team=20.0, elo_reversion_driver=0.1, elo_reversion_team=0.2
    )

    assert config.elo_params == EloParams(10.0, 20.0, 0.1, 0.2)


def test_predictor_defaults_are_the_configured_elo_parameters():
    # The placeholder defaults, `config/config.yaml` and the predictor never drift apart.
    assert EloPredictor().params == load_config().features.elo_params
    assert EloPredictor().params == FeatureConfig().elo_params
    assert EloPredictor(PARAMS).params == PARAMS


# --- Exact values on a toy ---


def _toy() -> pd.DataFrame:
    return _data(
        _race(2023, 1, ["a1", "b1", "a2", "b2"]),
        _race(2023, 2, ["b1", "a1", "b2", "a2"]),
        _race(2023, 3, ["a2", "b2", "a1", "b1"]),
    )


def test_first_update_from_equal_ratings_is_exact():
    table = elo_pre_race(_toy(), PARAMS).join(_toy())

    first = table[table["round"].eq(1)]
    assert first["elo_driver"].tolist() == [ELO_INITIAL] * 4
    assert first["elo_team"].tolist() == [ELO_INITIAL] * 4
    assert first["elo_expected_share"].tolist() == [0.5] * 4
    # Equal strengths: every classified driver expects 1.5 wins of 3 duels. Wins 3, 2, 1, 0 give
    # surprises 1/2, 1/6, -1/6, -1/2; driver K = 30. Team A: 1/2 - 1/6 = 1/3, team B: -1/3, K = 60.
    second = table[table["round"].eq(2)].set_index("driver_id")
    assert second.loc[["a1", "b1", "a2", "b2"], "elo_driver"].tolist() == pytest.approx(
        [1515.0, 1505.0, 1495.0, 1485.0]
    )
    assert second.loc[["a1", "a2", "b1", "b2"], "elo_team"].tolist() == pytest.approx(
        [1520.0, 1520.0, 1480.0, 1480.0]
    )


def test_expected_share_is_the_mean_win_probability_against_the_other_drivers():
    table = elo_pre_race(_toy(), PARAMS).join(_toy())

    second = table[table["round"].eq(2)].set_index("driver_id")
    # Strengths of round 2: a1 3035, a2 3015, b1 2985, b2 2965.
    expected_a1 = (_win_probability(-20) + _win_probability(-50) + _win_probability(-70)) / 3
    expected_b2 = (_win_probability(70) + _win_probability(50) + _win_probability(20)) / 3
    assert second.loc["a1", "elo_expected_share"] == pytest.approx(expected_a1)
    assert second.loc["b2", "elo_expected_share"] == pytest.approx(expected_b2)
    assert second.loc["a1", "elo_expected_share"] == pytest.approx(0.5665, abs=1e-4)
    # The probabilities of every pair add up to 1: the shares of a race have the mean 0.5.
    assert second["elo_expected_share"].mean() == pytest.approx(0.5)


def test_toy_matches_the_scalar_reference_in_every_race():
    toy = _toy()

    pre_race = elo_pre_race(toy, PARAMS).join(toy)

    reference = _reference_pre_race(toy, PARAMS)
    for row in pre_race.itertuples():
        expected = reference[(row.season, row.round, row.driver_id)]
        assert (row.elo_driver, row.elo_team, row.elo_expected_share) == pytest.approx(expected)


def test_random_seasons_match_the_scalar_reference():
    data = _random_data()

    pre_race = elo_pre_race(data, PARAMS).join(data)

    reference = _reference_pre_race(data, PARAMS)
    for row in pre_race.itertuples():
        expected = reference[(row.season, row.round, row.driver_id)]
        assert (row.elo_driver, row.elo_team, row.elo_expected_share) == pytest.approx(expected)


def test_a_field_of_one_has_an_expected_share_of_half():
    data = _data(_race(2023, 1, ["a1"]), _race(2023, 2, ["a1", "b1"]))

    pre_race = elo_pre_race(data, PARAMS)

    assert pre_race["elo_expected_share"].iloc[0] == 0.5
    assert pre_race["elo_driver"].tolist() == [ELO_INITIAL] * 3


def test_pre_race_keeps_index_row_order_and_dtype():
    data = _toy().sample(frac=1.0, random_state=3)
    data.index = data.index + 100

    pre_race = elo_pre_race(data, PARAMS)

    assert pre_race.index.equals(data.index)
    assert pre_race.columns.tolist() == ELO_COLUMNS
    assert (pre_race.dtypes == "float64").all()
    # The order of the rows does not matter: a race is the same whichever way its rows are listed.
    sorted_pre_race = elo_pre_race(_toy(), PARAMS)
    pd.testing.assert_frame_equal(
        pre_race.sort_index().reset_index(drop=True), sorted_pre_race, check_exact=False
    )


def test_empty_data_gives_an_empty_state_and_table():
    empty = _toy().iloc[0:0]

    assert elo_state(empty, PARAMS) == EloState()
    assert elo_pre_race(empty, PARAMS).empty


# --- Zero-sum and who moves ---


def test_updates_are_zero_sum_for_drivers_and_teams():
    data = _random_data()

    for params in (NO_REVERSION, PARAMS):
        state = elo_state(data, params)

        assert sum(state.drivers.values()) == pytest.approx(ELO_INITIAL * len(state.drivers))
        assert sum(state.teams.values()) == pytest.approx(ELO_INITIAL * len(state.teams))
        assert len(state.drivers) > 5


def test_a_duel_between_teammates_moves_only_the_driver_ratings():
    # Only the two teammates are classified: their surprises are +1/2 and -1/2, which cancel
    # in the team. The drivers of the other team keep their ratings.
    data = _race(
        2023,
        1,
        ["a1", "a2", "b1", "b2"],
        codes={"b1": ("R", "Retired"), "b2": ("W", "Did not start")},
    )

    state = elo_state(data, PARAMS)

    assert state.drivers == {"a1": pytest.approx(1515.0), "a2": pytest.approx(1485.0)}
    assert state.teams == {"team_a": pytest.approx(ELO_INITIAL)}
    assert state.season == 2023


def test_drivers_that_are_not_classified_keep_their_ratings():
    first = _race(2023, 1, ["a1", "a2", "b1", "b2"])
    # Only a1 is classified: no duel, nothing changes. Retired ("R"), not started ("W") and
    # disqualified drivers are not classified, and a number as `position_text` does not help a
    # disqualified or excluded driver.
    alone = _race(
        2023,
        2,
        ["b1", "a1", "b2", "a2"],
        codes={"a2": ("R", "Retired"), "b1": ("W", "Did not start"), "b2": ("3", "Disqualified")},
    )
    # a1, b1 and a2 are classified; b2 is excluded.
    third = _race(2023, 3, ["a1", "b1", "a2", "b2"], codes={"b2": ("4", "Excluded")})

    after_first = elo_state(first, PARAMS)
    after_alone = elo_state(_data(first, alone), PARAMS)
    after_third = elo_state(_data(first, alone, third), PARAMS)

    assert after_alone.drivers == after_first.drivers
    assert after_alone.teams == after_first.teams
    assert after_third.drivers["b2"] == after_first.drivers["b2"]
    assert after_third.drivers["a1"] != after_alone.drivers["a1"]
    assert after_third.drivers["b1"] != after_alone.drivers["b1"]


def test_a_classified_driver_who_retired_late_still_counts():
    # A driver with a number as position_text finished enough laps to be classified.
    data = _race(2023, 1, ["a1", "a2"], codes={"a2": ("2", "Engine")})

    state = elo_state(data, PARAMS)

    assert state.drivers == {"a1": pytest.approx(1515.0), "a2": pytest.approx(1485.0)}


def test_unknown_drivers_and_teams_start_at_the_initial_rating():
    first = _race(2023, 1, ["a1", "b1"])
    second = _race(
        2023,
        2,
        ["n1", "a1", "b1"],
        teams={"n1": "new_team", "a1": "team_a", "b1": "team_b"},
    )

    pre_race = elo_pre_race(_data(first, second), PARAMS).join(_data(first, second))

    new = _row(pre_race, 2023, 2, "n1")
    assert (new["elo_driver"], new["elo_team"]) == (ELO_INITIAL, ELO_INITIAL)
    assert _row(pre_race, 2023, 2, "a1")["elo_driver"] > ELO_INITIAL


# --- Season reversion ---


def test_ratings_revert_towards_1500_at_a_season_start_only():
    r1 = _race(2023, 1, ["a1", "b1", "a2", "b2"])
    r2 = _race(2023, 2, ["b1", "a1", "b2", "a2"])
    r3 = _race(2024, 1, ["a1", "b1", "a2", "b2"])
    r4 = _race(2024, 2, ["a1", "b1", "a2", "b2"])
    data = _data(r1, r2, r3, r4)
    pre_race = elo_pre_race(data, PARAMS).join(data)

    end_of_2023 = elo_state(_data(r1, r2), PARAMS)
    for driver in TEAMS:
        row = _row(pre_race, 2024, 1, driver)
        driver_rating = end_of_2023.drivers[driver]
        team_rating = end_of_2023.teams[TEAMS[driver]]
        # Driver ratings lose half of their distance to 1500, team ratings a quarter.
        assert row["elo_driver"] == pytest.approx(1500 + 0.5 * (driver_rating - 1500))
        assert row["elo_team"] == pytest.approx(1500 + 0.75 * (team_rating - 1500))
        # Within a season nothing reverts: round 2 starts from the round 1 result.
        assert _row(pre_race, 2023, 2, driver)["elo_driver"] == pytest.approx(
            elo_state(r1, PARAMS).drivers[driver]
        )
    # Reversion is applied once per season change, not at every race of the new season.
    state_2024 = elo_state(_data(r1, r2, r3), PARAMS)
    assert _row(pre_race, 2024, 2, "a1")["elo_driver"] == pytest.approx(state_2024.drivers["a1"])


@pytest.mark.parametrize(
    ("driver_reversion", "team_reversion"), [(1.0, 0.0), (0.0, 1.0), (0.0, 0.0), (1.0, 1.0)]
)
def test_reversion_parameters_apply_to_drivers_and_teams_separately(
    driver_reversion, team_reversion
):
    params = EloParams(30.0, 60.0, driver_reversion, team_reversion)
    first = _race(2023, 1, ["a1", "b1", "a2", "b2"])
    data = _data(first, _race(2024, 1, ["a1", "b1", "a2", "b2"]))

    pre_race = elo_pre_race(data, params).join(data)

    after = elo_state(first, params)
    new_season = pre_race[pre_race["season"].eq(2024)].set_index("driver_id")
    for driver, team in TEAMS.items():
        driver_rating = new_season.loc[driver, "elo_driver"]
        team_rating = new_season.loc[driver, "elo_team"]
        assert driver_rating == pytest.approx(
            ELO_INITIAL if driver_reversion else after.drivers[driver]
        )
        assert team_rating == pytest.approx(ELO_INITIAL if team_reversion else after.teams[team])


def test_the_state_after_the_last_race_has_no_pending_reversion():
    data = _data(_race(2023, 1, ["a1", "b1", "a2", "b2"]), _race(2023, 2, ["b1", "a1"]))

    state = elo_state(data, PARAMS)

    assert state.season == 2023
    assert state.drivers["a1"] == pytest.approx(elo_state(data, NO_REVERSION).drivers["a1"])


# --- Races without results and leakage ---


def test_a_race_without_results_changes_nothing_and_has_the_same_features():
    first = _race(2023, 1, ["a1", "b1", "a2", "b2"])
    labelled = _race(2023, 2, ["b1", "a1", "b2", "a2"])
    live = labelled.assign(finish_position=np.nan, position_text=None, status=None)

    with_results = _data(first, labelled)
    without_results = _data(first, live)

    expected = elo_pre_race(with_results, PARAMS)
    actual = elo_pre_race(without_results, PARAMS)
    pd.testing.assert_frame_equal(actual, expected)
    assert elo_state(without_results, PARAMS) == elo_state(first, PARAMS)


def test_the_result_of_race_n_does_not_change_its_ratings_but_changes_later_races():
    data = _random_data()
    race = data[data["season"].eq(2022) & data["round"].eq(2)]
    perturbed = data.copy()
    # The same classified drivers, finishing in the opposite order.
    perturbed.loc[race.index, "finish_position"] = race["finish_position"].to_numpy()[::-1]

    original = elo_pre_race(data, PARAMS)
    changed = elo_pre_race(perturbed, PARAMS)

    earlier_or_same = data["season"].lt(2022) | (data["season"].eq(2022) & data["round"].le(2))
    pd.testing.assert_frame_equal(original[earlier_or_same], changed[earlier_or_same])
    assert not original[~earlier_or_same].equals(changed[~earlier_or_same])


def test_ratings_of_a_race_ignore_later_races():
    data = _random_data()
    keep = data["season"].lt(2023) | data["round"].le(2)

    full = elo_pre_race(data, PARAMS)
    truncated = elo_pre_race(data[keep], PARAMS)

    pd.testing.assert_frame_equal(full[keep], truncated)


def test_the_expected_share_counts_every_participant_not_only_the_classified():
    base = _race(2023, 1, ["a1", "b1", "a2", "b2"])
    second = _race(2023, 2, ["a1", "b1", "a2", "b2"])
    retired = second.assign(position_text=["1", "R", "R", "R"], status="Finished")

    shares = [
        elo_pre_race(_data(base, race), PARAMS)["elo_expected_share"].iloc[4:]
        for race in (second, retired)
    ]

    pd.testing.assert_series_equal(shares[0], shares[1])


# --- Team lineage ---


def _build_elo_features(data: pd.DataFrame) -> pd.DataFrame:
    full = data.assign(
        circuit_id="ring", quali_position=pd.array(data["finish_position"], dtype="Int64")
    ).assign(points=0.0, sprint_points=0.0)
    return build_features(full, FeatureConfig(groups=("elo",)))


def _lineage_race(season: int, round_: int, order: list[str], team_id: str) -> pd.DataFrame:
    teams = {"p1": team_id, "p2": team_id, "o1": "other", "o2": "other"}
    return _race(season, round_, order, teams=teams)


def test_a_renamed_team_keeps_its_team_rating():
    def history(team_id_2021: str) -> pd.DataFrame:
        return _data(
            _lineage_race(2020, 1, ["p1", "o1", "p2", "o2"], "racing_point"),
            _lineage_race(2020, 2, ["p1", "p2", "o1", "o2"], "racing_point"),
            _lineage_race(2021, 1, ["o1", "p1", "o2", "p2"], team_id_2021),
        )

    renamed = history("aston_martin")
    control = history("racing_point")

    pre_race = elo_pre_race(renamed, PARAMS)
    pd.testing.assert_frame_equal(pre_race, elo_pre_race(control, PARAMS))
    assert _row(pre_race.join(renamed), 2021, 1, "p1")["elo_team"] != ELO_INITIAL
    assert set(elo_state(renamed, PARAMS).teams) == {"force_india", "other"}


def test_two_ids_of_one_lineage_in_the_same_race_are_rejected():
    teams = {"p1": "aston_martin", "p2": "aston_martin", "o1": "racing_point", "o2": "racing_point"}
    data = _race(2021, 1, ["p1", "o1", "p2", "o2"], teams=teams)

    with pytest.raises(ValueError, match="same race"):
        elo_pre_race(data, PARAMS)
    with pytest.raises(ValueError, match="same race"):
        elo_state(data, PARAMS)
    with pytest.raises(ValueError, match="same race"):
        _build_elo_features(data)


# --- Input checks ---


@pytest.mark.parametrize(
    "column",
    [
        "season",
        "round",
        "driver_id",
        "constructor_id",
        "finish_position",
        "position_text",
        "status",
    ],
)
def test_missing_columns_are_reported(column):
    with pytest.raises(ValueError, match=column):
        elo_pre_race(_toy().drop(columns=column), PARAMS)
    with pytest.raises(ValueError, match=column):
        elo_state(_toy().drop(columns=column), PARAMS)


def test_incomplete_keys_and_duplicate_drivers_are_rejected():
    toy = _toy()

    with pytest.raises(ValueError, match="complete"):
        elo_pre_race(toy.assign(constructor_id=toy["constructor_id"].mask(toy.index == 2)), PARAMS)
    with pytest.raises(ValueError, match="complete"):
        elo_pre_race(toy.assign(season=toy["season"].mask(toy.index == 2)), PARAMS)
    with pytest.raises(ValueError, match="unique"):
        elo_pre_race(pd.concat([toy, toy.iloc[[0]]], ignore_index=True), PARAMS)


# --- Feature group ---


def test_elo_group_adds_its_columns_with_the_configured_parameters():
    data = _random_data()
    config = FeatureConfig(
        groups=("elo",),
        elo_k_driver=PARAMS.k_driver,
        elo_k_team=PARAMS.k_team,
        elo_reversion_driver=PARAMS.reversion_driver,
        elo_reversion_team=PARAMS.reversion_team,
    )

    features = build_features(data, config)

    assert feature_columns(config) == ELO_COLUMNS
    pd.testing.assert_frame_equal(features[ELO_COLUMNS], elo_pre_race(data, PARAMS))


def test_elo_group_needs_position_text():
    data = _random_data().drop(columns="position_text")

    with pytest.raises(ValueError, match=r"elo needs the columns \['position_text'\]"):
        build_features(data, FeatureConfig(groups=("elo",)))
    assert "elo_driver" not in build_features(data, FeatureConfig(groups=("starting_position",)))


# --- EloPredictor ---


def _strength_order(race: pd.DataFrame) -> pd.Series:
    """Rank 1..n by `elo_driver + elo_team`, ties by `driver_id`, with the index of `race`."""
    ordered = race.assign(_strength=race["elo_driver"] + race["elo_team"]).sort_values(
        ["_strength", "driver_id"], ascending=[False, True]
    )
    return pd.Series(range(1, len(ordered) + 1), index=ordered.index).reindex(race.index)


def test_predictor_ranks_by_driver_plus_team_rating_and_scores_the_strength():
    train = _toy()
    race = _race(2023, 4, ["a1", "a2", "b1", "b2"]).iloc[::-1]

    predictor = EloPredictor(PARAMS).fit(train)
    score = predictor.score(race)

    state = elo_state(train, PARAMS)
    expected = [state.drivers[driver] + state.teams[TEAMS[driver]] for driver in race["driver_id"]]
    assert score.tolist() == pytest.approx(expected)
    assert score.index.equals(race.index)
    predicted = predictor.predict(race)
    assert predicted.index.equals(race.index)
    ranked_by_score = race.loc[score.sort_values(ascending=False).index, "driver_id"].tolist()
    assert race.loc[predicted.sort_values().index, "driver_id"].tolist() == ranked_by_score


def test_predictor_agrees_with_the_feature_for_every_walk_forward_fold():
    data = _random_data()
    config = FeatureConfig(
        groups=("elo",),
        elo_k_driver=40.0,
        elo_k_team=20.0,
        elo_reversion_driver=0.5,
        elo_reversion_team=0.3,
    )
    table = build_features(data, config)
    season_starts = 0

    # Fitted on the raw results and on the feature table, from the first race (empty training
    # data) onwards: both give the order of `elo_driver + elo_team` of that race.
    for source in (data, table):
        for season, _, train, race in walk_forward_folds(source, min_train_races=0):
            predictor = EloPredictor(config.elo_params).fit(train)
            features = table.loc[race.index]
            predicted = predictor.predict(race)

            pd.testing.assert_series_equal(
                predicted, _strength_order(features), check_dtype=False, check_names=False
            )
            np.testing.assert_allclose(
                predictor.score(race), features["elo_driver"] + features["elo_team"]
            )
            season_starts += len(train) > 0 and season != train["season"].iloc[-1]

    # The folds include season starts, where the reversion applies in both.
    assert season_starts == 2 * 2


def test_predictor_without_training_data_ranks_alphabetically():
    train = _toy().iloc[0:0]
    race = _race(2023, 1, ["b2", "a1", "b1", "a2"])

    predicted = EloPredictor(PARAMS).fit(train).predict(race)

    assert race.loc[predicted.sort_values().index, "driver_id"].tolist() == ["a1", "a2", "b1", "b2"]
    assert set(EloPredictor(PARAMS).fit(train).score(race)) == {2 * ELO_INITIAL}


def test_predictor_gives_unknown_drivers_and_teams_the_initial_strength():
    race = _race(
        2023,
        4,
        ["n1", "a1", "b2"],
        teams={"n1": "new_team", "a1": "team_a", "b2": "team_b"},
    )
    state = elo_state(_toy(), PARAMS)

    score = EloPredictor(PARAMS).fit(_toy()).score(race)

    assert score.iloc[0] == 2 * ELO_INITIAL
    assert score.iloc[1] == pytest.approx(state.drivers["a1"] + state.teams["team_a"])


def test_predict_does_not_change_the_fitted_ratings():
    train = _toy()
    predictor = EloPredictor(PARAMS).fit(train)
    state_before = predictor._state.copy()
    # A race in a new season applies the reversion, but only to a copy.
    new_season = _race(2024, 1, ["b1", "a1", "b2", "a2"])

    first = predictor.score(new_season)
    second = predictor.score(new_season)
    same_season = predictor.score(_race(2023, 4, ["b1", "a1", "b2", "a2"]))

    assert predictor._state == state_before
    pd.testing.assert_series_equal(first, second)
    # Driver ratings lose half of the distance to 1500, team ratings a quarter.
    expected = [
        2 * ELO_INITIAL
        + 0.5 * (state_before.drivers[driver] - ELO_INITIAL)
        + 0.75 * (state_before.teams[TEAMS[driver]] - ELO_INITIAL)
        for driver in new_season["driver_id"]
    ]
    assert first.tolist() == pytest.approx(expected)
    assert not np.allclose(first.to_numpy(), same_season.to_numpy())


def test_predictor_does_not_use_the_results_of_the_predicted_race():
    train = _toy()
    race = _race(2023, 4, ["a1", "b1", "a2", "b2"])
    bare = race.drop(columns=["finish_position", "position_text", "status"])
    live = race.assign(finish_position=np.nan, position_text=None, status=None)
    predictor = EloPredictor(PARAMS).fit(train)

    pd.testing.assert_series_equal(predictor.score(race), predictor.score(bare))
    pd.testing.assert_series_equal(predictor.score(race), predictor.score(live))


def test_predictor_validates_input_and_needs_fit():
    train = _toy()
    race = _race(2023, 4, ["a1", "b1", "a2", "b2"])
    fitted = EloPredictor(PARAMS).fit(train)

    with pytest.raises(RuntimeError, match="fit"):
        EloPredictor(PARAMS).predict(race)
    with pytest.raises(RuntimeError, match="fit"):
        EloPredictor(PARAMS).score(race)
    with pytest.raises(ValueError, match="driver_id"):
        fitted.predict(pd.concat([race, race]))
    other_season = race.assign(season=2024, driver_id=race["driver_id"] + "x")
    with pytest.raises(ValueError, match="exactly one season"):
        fitted.predict(pd.concat([race, other_season]))
    with pytest.raises(ValueError, match="constructor_id"):
        fitted.predict(race.drop(columns="constructor_id"))
    with pytest.raises(ValueError, match="season"):
        fitted.predict(race.drop(columns="season"))
    with pytest.raises(ValueError, match="position_text"):
        EloPredictor(PARAMS).fit(train.drop(columns="position_text"))


def test_predictor_rejects_two_ids_of_one_lineage_in_a_race():
    teams = {"p1": "aston_martin", "p2": "aston_martin", "o1": "racing_point", "o2": "racing_point"}
    race = _race(2021, 1, ["p1", "o1", "p2", "o2"], teams=teams)

    with pytest.raises(ValueError, match="same race"):
        EloPredictor(PARAMS).fit(_toy()).predict(race)
