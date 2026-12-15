import math

import pandas as pd
import pytest
from typer.testing import CliRunner

from f1_predictor import cli
from f1_predictor.evaluation.backtest import (
    BASELINE_FACTORIES,
    feature_experiments,
    run_feature_backtest,
)
from f1_predictor.features.build import (
    FEATURE_GROUPS,
    FeatureConfig,
    add_race_index,
    build_features,
    feature_columns,
    group_columns,
    write_feature_table,
)
from f1_predictor.features.groups import QUALI_GAP_CAP, TEAM_LINEAGE, retirement_mask

POINTS = {1: 25.0, 2: 18.0, 3: 15.0, 4: 12.0, 5: 10.0}

# Results of race N; these columns are labels and must not influence features of race N.
LABEL_COLUMNS = ["finish_position", "position_text", "status", "points", "laps", "sprint_points"]


def _race(
    season: int,
    round_: int,
    finishes: list[int],
    *,
    circuit: str = "ring",
    drivers: list[str] | None = None,
    teams: list[str] | None = None,
    quali: list[int | None] | None = None,
    status: list[str] | None = None,
    sprint: list[float] | None = None,
    times: list[tuple[float | None, float | None, float | None]] | None = None,
) -> pd.DataFrame:
    size = len(finishes)
    positions = finishes if quali is None else quali
    if times is None:
        # Every driver sets a time in each session, slower with a worse qualifying position.
        times = [
            (None, None, None) if q is None else (81.0 + 0.3 * q, 80.5 + 0.2 * q, 80.0 + 0.1 * q)
            for q in positions
        ]
    q1, q2, q3 = (
        [math.nan if row[session] is None else row[session] for row in times]
        for session in range(3)
    )
    return pd.DataFrame(
        {
            "season": season,
            "round": round_,
            "race_name": f"Race {season}-{round_}",
            "circuit_id": circuit,
            "driver_id": drivers or [f"d{index}" for index in range(size)],
            "constructor_id": teams or [f"team_{index // 2}" for index in range(size)],
            "grid": finishes,
            "quali_position": pd.array(positions, dtype="Int64"),
            "q1_seconds": q1,
            "q2_seconds": q2,
            "q3_seconds": q3,
            "finish_position": finishes,
            "position_text": [str(position) for position in finishes],
            "status": status or ["Finished"] * size,
            "points": [POINTS.get(position, 0.0) for position in finishes],
            "laps": 50,
            "sprint_points": sprint or [0.0] * size,
        }
    )


def _data(*races: pd.DataFrame) -> pd.DataFrame:
    return pd.concat(races, ignore_index=True)


def _value(features: pd.DataFrame, season: int, round_: int, driver: str, column: str):
    row = features[
        (features["season"] == season)
        & (features["round"] == round_)
        & (features["driver_id"] == driver)
    ]
    assert len(row) == 1
    return row[column].iloc[0]


def _sample_data() -> pd.DataFrame:
    """Two seasons, two circuits, varying statuses and a sprint in round 2.

    Retirements are not classified (`position_text` "R"), and one driver is disqualified with
    a number as `position_text`: every race has a mix of classified and not classified drivers.
    """
    finishes = [[1, 2, 3, 4], [2, 1, 4, 3], [3, 4, 1, 2], [1, 3, 2, 4], [4, 2, 3, 1], [2, 4, 1, 3]]
    statuses = ["Finished", "+1 Lap", "Lapped", "Engine", "Retired"]
    races = []
    for number, race_finishes in enumerate(finishes):
        round_ = number % 3 + 1
        races.append(
            _race(
                2023 + number // 3,
                round_,
                race_finishes,
                circuit="a" if number % 2 == 0 else "b",
                quali=race_finishes[1:] + race_finishes[:1],
                status=[statuses[(number + index) % len(statuses)] for index in range(4)],
                sprint=[3.0, 2.0, 1.0, 0.0] if round_ == 2 else None,
            )
        )
    data = _data(*races)
    data.loc[data["status"].isin(["Engine", "Retired"]), "position_text"] = "R"
    disqualified = data["season"].eq(2023) & data["round"].eq(3) & data["driver_id"].eq("d3")
    data.loc[disqualified, "status"] = "Disqualified"
    return data


# --- Basics and config ---


def test_retirement_mask_handles_old_and_new_status_vocabularies():
    status = pd.Series(
        [
            "Finished",
            "+1 Lap",
            "+2 Laps",
            "Lapped",
            "Disqualified",
            "Engine",
            "Retired",
            "Did not start",
            "Withdrew",
        ]
    )

    assert retirement_mask(status).tolist() == [
        False,
        False,
        False,
        False,
        False,
        True,
        True,
        True,
        True,
    ]


def test_race_index_is_chronological_across_seasons():
    data = _data(_race(2024, 1, [1, 2]), _race(2023, 2, [1, 2]), _race(2023, 1, [1, 2]))

    assert add_race_index(data)["race_index"].tolist() == [2, 2, 1, 1, 0, 0]


def test_build_features_keeps_raw_data_and_index():
    data = _sample_data()
    data.index = data.index + 100
    original = data.copy()

    features = build_features(data)

    pd.testing.assert_frame_equal(data, original)
    assert features.index.equals(data.index)
    pd.testing.assert_frame_equal(features[data.columns], data)
    assert features.columns.tolist() == [*data.columns, "race_index", *feature_columns()]


@pytest.mark.parametrize("group", list(FEATURE_GROUPS))
def test_each_group_produces_exactly_its_columns(group):
    data = _sample_data()
    config = FeatureConfig(groups=(group,))

    features = build_features(data, config)

    new_columns = [column for column in features.columns if column not in data.columns]
    assert new_columns == ["race_index", *group_columns(group, config)]
    assert feature_columns(config) == group_columns(group, config)


def test_feature_config_accepts_lists_and_uses_fixed_group_order():
    config = FeatureConfig(groups=["teammate", "driver_form"], form_windows=[2])

    assert config.groups == ("teammate", "driver_form")
    assert config.form_windows == (2,)
    assert config.enabled_groups == ["driver_form", "teammate"]
    assert feature_columns(config) == [
        "driver_finish_mean_2",
        "driver_points_mean_2",
        "driver_retirement_rate_10",
        "teammate_quali_gap",
        "teammate_beat_rate_10",
    ]


@pytest.mark.parametrize(
    "kwargs",
    [
        {"groups": ()},
        {"groups": ("weather",)},
        {"groups": ("driver_form", "driver_form")},
        {"form_windows": ()},
        {"form_windows": (0,)},
        {"form_windows": (True,)},
        {"form_windows": (3, 3)},
        {"rate_window": 0},
        {"circuit_shrinkage": -1.0},
        {"circuit_shrinkage": math.nan},
        {"elo_k_driver": 0},
        {"elo_k_driver": -1.0},
        {"elo_k_driver": True},
        {"elo_k_team": math.nan},
        {"elo_k_team": math.inf},
        {"elo_k_team": "32"},
        {"elo_reversion_driver": -0.1},
        {"elo_reversion_driver": 1.5},
        {"elo_reversion_driver": False},
        {"elo_reversion_team": math.nan},
        {"elo_reversion_team": None},
    ],
)
def test_feature_config_rejects_invalid_values(kwargs):
    with pytest.raises(ValueError):
        FeatureConfig(**kwargs)


def test_build_features_rejects_invalid_input():
    data = _sample_data()

    with pytest.raises(ValueError, match="required columns"):
        build_features(data.drop(columns="status"))
    with pytest.raises(ValueError, match="must be unique"):
        build_features(pd.concat([data, data.iloc[[0]]], ignore_index=True))
    with pytest.raises(ValueError, match="already contains feature columns"):
        build_features(data.assign(start_position=1))


def test_quali_times_are_only_required_for_quali_pace():
    data = _sample_data().drop(columns="q3_seconds")

    message = r"quali_pace needs the columns \['q3_seconds'\].*f1 fetch"
    with pytest.raises(ValueError, match=message):
        build_features(data)
    other_groups = tuple(group for group in FEATURE_GROUPS if group != "quali_pace")
    assert "quali_gap_pct" not in build_features(data, FeatureConfig(groups=other_groups))


# --- Feature groups: exact values on mini data ---


def test_starting_position_puts_missing_qualifying_last():
    data = _data(_race(2023, 1, [1, 2, 3], quali=[2, None, 1]))

    features = build_features(data, FeatureConfig(groups=("starting_position",)))

    assert features["start_position"].tolist() == [2.0, 3.0, 1.0]
    assert features["start_quali_missing"].tolist() == [0, 1, 0]


def test_driver_form_uses_only_previous_races():
    finished = ["Finished"] * 3
    data = _data(
        _race(2023, 1, [1, 2, 3, 4]),
        _race(2023, 2, [2, 1, 3, 4], status=["Engine", *finished]),
        _race(2023, 3, [3, 1, 2, 4], status=["+1 Lap", *finished]),
        _race(2024, 1, [4, 1, 2, 3], status=["Lapped", *finished]),
    )

    features = build_features(data, FeatureConfig(groups=("driver_form",), form_windows=(2, 3)))

    assert math.isnan(_value(features, 2023, 1, "d0", "driver_finish_mean_3"))
    assert _value(features, 2023, 2, "d0", "driver_finish_mean_3") == 1.0
    assert _value(features, 2024, 1, "d0", "driver_finish_mean_3") == 2.0
    assert _value(features, 2024, 1, "d0", "driver_finish_mean_2") == 2.5
    assert _value(features, 2024, 1, "d0", "driver_points_mean_3") == pytest.approx(58 / 3)
    assert _value(features, 2024, 1, "d0", "driver_retirement_rate_10") == pytest.approx(1 / 3)


def test_team_form_summarises_previous_team_races():
    data = _data(_race(2023, 1, [1, 4, 2, 3]), _race(2023, 2, [2, 3, 1, 4]))

    features = build_features(data, FeatureConfig(groups=("team_form",)))

    assert math.isnan(_value(features, 2023, 1, "d0", "team_finish_mean_3"))
    for driver in ["d0", "d1"]:
        assert _value(features, 2023, 2, driver, "team_finish_mean_3") == 2.5
        assert _value(features, 2023, 2, driver, "team_points_mean_3") == 37.0
    assert _value(features, 2023, 2, "d2", "team_points_mean_3") == 33.0


def test_team_form_ignores_teammate_result_in_same_race():
    data = _data(_race(2023, 1, [1, 4, 2, 3]), _race(2023, 2, [2, 3, 1, 4]))
    changed = data.copy()
    is_second_race = changed["round"] == 2
    # Every driver gets a different result, so a row shift within the team also stands out.
    changed.loc[is_second_race, "finish_position"] = [3, 2, 4, 1]
    changed.loc[is_second_race, "points"] = [15.0, 18.0, 12.0, 25.0]
    config = FeatureConfig(groups=("team_form",))
    columns = feature_columns(config)

    original = build_features(data, config).loc[is_second_race, columns]
    modified = build_features(changed, config).loc[is_second_race, columns]

    pd.testing.assert_frame_equal(original, modified)


def _team_race(season: int, round_: int, team: str, team_finishes: list[int]) -> pd.DataFrame:
    """Race of `team` (drivers `<team>_0`, `<team>_1`) against a fixed team `other`."""
    other = [position for position in range(1, 5) if position not in team_finishes]
    return _race(
        season,
        round_,
        team_finishes + other,
        drivers=[f"{team}_0", f"{team}_1", "other_0", "other_1"],
        teams=[team, team, "other", "other"],
    )


def test_team_form_continues_across_a_rename():
    data = _data(
        _team_race(2020, 1, "racing_point", [1, 2]),
        _team_race(2020, 2, "racing_point", [3, 4]),
        _team_race(2021, 1, "aston_martin", [1, 3]),
    )

    features = build_features(data, FeatureConfig(groups=("team_form",)))

    assert _value(features, 2021, 1, "aston_martin_0", "team_finish_mean_3") == 2.5
    assert _value(features, 2021, 1, "aston_martin_1", "team_points_mean_3") == 35.0
    # The other team has an unchanged id and the usual history.
    assert _value(features, 2021, 1, "other_0", "team_points_mean_3") == 35.0
    # The raw `constructor_id` stays as it was.
    assert data["constructor_id"].tolist().count("racing_point") == 4


@pytest.mark.parametrize(
    ("old_id", "new_id"), [("virgin", "marussia"), ("lotus_racing", "caterham")]
)
def test_team_form_continues_across_a_2011_2012_rename(old_id, new_id):
    data = _data(
        _team_race(2011, 1, old_id, [1, 2]),
        _team_race(2011, 2, old_id, [3, 4]),
        _team_race(2012, 1, new_id, [1, 3]),
    )

    features = build_features(data, FeatureConfig(groups=("team_form",)))

    assert _value(features, 2012, 1, f"{new_id}_0", "team_finish_mean_3") == 2.5
    assert _value(features, 2012, 1, f"{new_id}_1", "team_points_mean_3") == 35.0
    assert TEAM_LINEAGE[old_id] == new_id


def test_lotus_racing_and_renault_stay_separate_lineages_in_one_race():
    # In 2011 `renault` (the Enstone team, lineage `lotus_f1`) and `lotus_racing` (lineage
    # `caterham`) race together: no collision, each team's form comes from its own races.
    def race(round_: int, finishes: list[int]) -> pd.DataFrame:
        return _race(
            2011,
            round_,
            finishes,
            drivers=["renault_0", "renault_1", "lotus_racing_0", "lotus_racing_1"],
            teams=["renault", "renault", "lotus_racing", "lotus_racing"],
        )

    data = _data(race(1, [1, 2, 3, 4]), race(2, [3, 4, 1, 2]))

    features = build_features(data, FeatureConfig(groups=("team_form",)))

    assert TEAM_LINEAGE["renault"] != TEAM_LINEAGE["lotus_racing"]
    assert _value(features, 2011, 2, "renault_0", "team_points_mean_3") == 43.0
    assert _value(features, 2011, 2, "lotus_racing_0", "team_points_mean_3") == 27.0


def test_team_form_of_a_returning_id_uses_the_team_that_raced_in_between():
    data = _data(
        _team_race(2018, 1, "sauber", [1, 2]),
        _team_race(2019, 1, "alfa", [3, 4]),
        _team_race(2020, 1, "sauber", [1, 3]),
    )

    features = build_features(data, FeatureConfig(groups=("team_form",), form_windows=(1, 2)))

    # The last race was by `alfa` (15 + 12 points); the stale `sauber` race does not count alone.
    assert _value(features, 2020, 1, "sauber_0", "team_points_mean_1") == 27.0
    assert _value(features, 2020, 1, "sauber_0", "team_finish_mean_1") == 3.5
    assert _value(features, 2020, 1, "sauber_0", "team_points_mean_2") == 35.0
    # The first `alfa` race continues from `sauber`.
    assert _value(features, 2019, 1, "alfa_0", "team_points_mean_1") == 43.0


def test_team_form_of_a_team_without_lineage_starts_without_history():
    data = _data(
        _team_race(2023, 1, "haas", [1, 2]),
        _team_race(2024, 1, "cadillac", [1, 2]),
        _team_race(2024, 2, "haas", [3, 4]),
    )

    features = build_features(data, FeatureConfig(groups=("team_form",)))

    assert math.isnan(_value(features, 2024, 1, "cadillac_0", "team_points_mean_3"))
    assert _value(features, 2024, 2, "haas_0", "team_points_mean_3") == 43.0


def test_team_form_rejects_two_teams_of_one_lineage_in_the_same_race():
    # `racing_point` and `aston_martin` share a lineage; in one race they would be merged.
    data = _data(
        _race(
            2021,
            1,
            [1, 2, 3, 4],
            drivers=["stroll", "vettel", "perez", "ocon"],
            teams=["aston_martin", "aston_martin", "racing_point", "racing_point"],
        )
    )

    with pytest.raises(ValueError, match="same race"):
        build_features(data, FeatureConfig(groups=("team_form",)))


def test_team_lineage_map_has_no_chains_or_self_references():
    assert all(root not in TEAM_LINEAGE for root in TEAM_LINEAGE.values())
    assert all(constructor != root for constructor, root in TEAM_LINEAGE.items())


def test_championship_uses_earlier_rounds_of_same_season_only():
    data = _data(
        _race(2023, 1, [1, 2, 3, 4], sprint=[8.0, 7.0, 0.0, 0.0]),
        _race(2023, 2, [2, 1, 3, 4], sprint=[0.0, 0.0, 8.0, 0.0]),
        _race(2023, 3, [1, 2, 3, 4]),
        _race(2024, 1, [1, 2, 3, 4]),
    )

    features = build_features(data, FeatureConfig(groups=("championship",)))

    round_two = features[features["round"].eq(2)]
    assert round_two["champ_points_before"].tolist() == [33.0, 25.0, 15.0, 12.0]
    assert round_two["champ_position_before"].tolist() == [1.0, 2.0, 3.0, 4.0]
    # The sprint of round 2 only counts from round 3.
    assert _value(features, 2023, 3, "d2", "champ_points_before") == 38.0
    new_season = features[features["season"].eq(2024)]
    assert new_season["champ_points_before"].tolist() == [0.0] * 4
    assert new_season["champ_position_before"].tolist() == [1.0] * 4


@pytest.mark.parametrize(("shrinkage", "expected"), [(3.0, -0.375), (0.0, -1.5)])
def test_circuit_history_shrinks_delta_towards_zero(shrinkage, expected):
    data = _data(
        _race(2023, 1, [1, 2, 3, 4], circuit="a"),
        _race(2023, 2, [4, 1, 2, 3], circuit="b"),
        _race(2023, 3, [2, 1, 3, 4], circuit="a"),
    )
    config = FeatureConfig(groups=("circuit_history",), circuit_shrinkage=shrinkage)

    features = build_features(data, config)

    assert _value(features, 2023, 1, "d0", "circuit_delta_shrunk") == 0.0
    assert _value(features, 2023, 2, "d0", "circuit_delta_shrunk") == 0.0
    assert _value(features, 2023, 3, "d0", "circuit_prior_races") == 1
    assert _value(features, 2023, 3, "d0", "circuit_delta_shrunk") == pytest.approx(expected)


def test_teammate_features_compare_within_team():
    drivers = ["d0", "d1", "d2", "d3", "solo"]
    teams = ["t0", "t0", "t1", "t1", "t2"]
    data = _data(
        _race(2023, 1, [1, 3, 2, 4, 5], drivers=drivers, teams=teams, quali=[1, 4, 2, None, 5]),
        _race(2023, 2, [2, 1, 3, 4, 5], drivers=drivers, teams=teams),
    )

    features = build_features(data, FeatureConfig(groups=("teammate",)))

    first = features[features["round"].eq(1)].set_index("driver_id")["teammate_quali_gap"]
    assert first["d0"] == -3.0
    assert first["d1"] == 3.0
    assert math.isnan(first["d2"])  # teammate without qualifying position
    assert math.isnan(first["d3"])  # own qualifying position is missing
    assert math.isnan(first["solo"])  # no teammate
    second = features[features["round"].eq(2)].set_index("driver_id")["teammate_beat_rate_10"]
    assert second[["d0", "d1", "d2", "d3"]].tolist() == [1.0, 0.0, 1.0, 0.0]
    assert math.isnan(second["solo"])
    first_rate = features[features["round"].eq(1)]["teammate_beat_rate_10"]
    assert first_rate.isna().all()


def _quali_gaps(*races: pd.DataFrame) -> pd.Series:
    features = build_features(_data(*races), FeatureConfig(groups=("quali_pace",)))
    return features.set_index(["round", "driver_id"])["quali_gap_pct"]


def test_quali_pace_compares_with_the_pole_sitter_in_the_same_session():
    # Q3 is wet: slower than Q1 and Q2. Each driver is compared in the last session in which
    # both the driver and the pole sitter set a time, so in the same conditions.
    times = [
        (80.0, 79.5, 95.0),  # pole sitter
        (80.4, 79.6, 95.95),  # Q3: 1% behind the pole lap
        (79.9, 80.295, None),  # out in Q2: 1% behind the pole sitter's Q2 time
        (81.6, None, None),  # out in Q1: 2% behind the pole sitter's Q1 time
        (None, None, None),  # no time: the cap, the slowest value
    ]
    gaps = _quali_gaps(_race(2023, 1, [1, 2, 3, 4, 5], times=times)).loc[1]

    assert gaps.tolist() == pytest.approx([0.0, 1.0, 1.0, 2.0, QUALI_GAP_CAP])


def test_quali_pace_uses_the_pole_sitter_and_not_the_row_order():
    # The pole sitter is quali_position 1, wherever the row is; times are capped at 7%.
    times = [(90.0, None, None), (80.0, 79.0, 78.0), (79.6, 79.79, None)]
    race = _race(2023, 1, [3, 1, 2], quali=[3, 1, 2], times=times)

    gaps = _quali_gaps(race).loc[1]

    assert gaps.tolist() == pytest.approx([QUALI_GAP_CAP, 0.0, 1.0])


def test_quali_pace_falls_back_to_q2_without_q3():
    # Q3 cancelled: the grid follows Q2 and nobody has a Q3 time.
    times = [(80.0, 79.0, None), (80.5, 79.79, None)]

    gaps = _quali_gaps(_race(2023, 1, [1, 2], times=times)).loc[1]

    assert gaps.tolist() == pytest.approx([0.0, 1.0])


def test_quali_pace_is_empty_for_a_race_without_pole_sitter_time():
    without_times = _race(2023, 1, [1, 2, 3], times=[(None, None, None)] * 3)
    without_pole = _race(2023, 2, [1, 2, 3], quali=[None, 2, 3])
    with_times = _race(2023, 3, [1, 2, 3])

    gaps = _quali_gaps(without_times, without_pole, with_times)

    assert gaps.loc[1].isna().all()
    assert gaps.loc[2].isna().all()
    assert gaps.loc[3].notna().all()


# --- Leakage ---


@pytest.mark.parametrize("race_number", range(6))
def test_changing_race_result_does_not_change_features_of_that_race(race_number):
    data = _sample_data()
    is_race = add_race_index(data)["race_index"] == race_number
    perturbed = data.copy()
    perturbed.loc[is_race, "finish_position"] = data.loc[is_race, "finish_position"].to_numpy()[
        ::-1
    ]
    perturbed.loc[is_race, "position_text"] = "R"
    perturbed.loc[is_race, "status"] = "Engine"
    perturbed.loc[is_race, "points"] = 99.0
    perturbed.loc[is_race, "laps"] = 1
    perturbed.loc[is_race, "sprint_points"] = 42.0
    # Not a label, but only final after the prediction moment: the starting grid with grid
    # penalties and pit-lane starts. Features of race N use `quali_position`, not `grid`.
    perturbed.loc[is_race, "grid"] = 0
    columns = feature_columns()

    original = build_features(data)
    changed = build_features(perturbed)

    pd.testing.assert_frame_equal(original.loc[is_race, columns], changed.loc[is_race, columns])
    # Check that the test measures something: later races do see the changed result.
    later = original["race_index"] > race_number
    if later.any():
        assert not original.loc[later, columns].equals(changed.loc[later, columns])


@pytest.mark.parametrize("race_number", range(6))
def test_future_races_do_not_change_features(race_number):
    data = _sample_data()
    full = build_features(data)
    keep = full["race_index"] <= race_number

    truncated = build_features(data.loc[keep])

    pd.testing.assert_frame_equal(full.loc[keep], truncated)


# --- Writing ---


def test_write_feature_table_writes_parquet(tmp_path):
    raw_dir = tmp_path / "raw"
    raw_dir.mkdir()
    data = _sample_data()
    for season, part in data.groupby("season"):
        part.to_parquet(raw_dir / f"results_{season}.parquet", index=False)
    output_path = tmp_path / "processed" / "features.parquet"

    table = write_feature_table(raw_dir, output_path)

    saved = pd.read_parquet(output_path)
    assert len(saved) == len(table) == len(data)
    assert set(feature_columns()).issubset(saved.columns)
    assert not output_path.with_suffix(".parquet.tmp").exists()


def test_cli_features_builds_table_with_configured_features(monkeypatch):
    calls = []
    monkeypatch.setattr(cli, "write_feature_table", lambda **kwargs: calls.append(kwargs))

    result = CliRunner().invoke(cli.app, ["features"])

    assert result.exit_code == 0
    # The recorded config/config.yaml uses the default features.
    assert calls == [{"config": FeatureConfig()}]


def test_cli_features_reports_missing_raw_data(monkeypatch, caplog):
    def missing_data(**kwargs):
        raise FileNotFoundError("No results_*.parquet files found in data/raw")

    monkeypatch.setattr(cli, "write_feature_table", missing_data)

    result = CliRunner().invoke(cli.app, ["features"])

    assert result.exit_code == 1
    assert "f1 fetch" in caplog.text


# --- Measuring instrument: feature backtest ---


def test_feature_experiments_add_groups_cumulatively():
    experiments = feature_experiments()

    assert list(experiments) == [f"ridge_upto_{group}" for group in FEATURE_GROUPS]
    first, *_, last = experiments.values()
    assert first().feature_columns == ["start_position", "start_quali_missing"]
    assert last().feature_columns == feature_columns()


def test_run_feature_backtest_scores_all_models_on_same_races(tmp_path):
    raw_dir = tmp_path / "raw"
    raw_dir.mkdir()
    _sample_data().to_parquet(raw_dir / "results_2023.parquet", index=False)
    output_path = tmp_path / "output" / "backtest_features.csv"

    results = run_feature_backtest(raw_dir, output_path, min_train_races=2)

    saved = pd.read_csv(output_path)
    assert len(saved) == len(results) == 4 * (len(BASELINE_FACTORIES) + len(FEATURE_GROUPS))
    races_per_model = saved.groupby("model")[["season", "round"]].apply(
        lambda frame: tuple(map(tuple, frame.to_numpy()))
    )
    assert races_per_model.nunique() == 1
    assert set(BASELINE_FACTORIES).issubset(saved["model"])
