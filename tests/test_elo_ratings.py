"""Tests of the Elo ratings report (`elo_ratings.py`, `f1 elo`) on small synthetic races."""

import json
import logging
from functools import partial

import pandas as pd
import pytest
from helpers import strict_json, write_raw_dir
from typer.testing import CliRunner

from f1_predictor import cli
from f1_predictor.data.load import load_all_results
from f1_predictor.elo_ratings import (
    ELO_SCHEMA_VERSION,
    elo_ratings_payload,
    format_elo_ratings,
    write_elo_ratings,
)
from f1_predictor.features.elo import ELO_INITIAL, EloParams, elo_state
from f1_predictor.paths import ELO_PATH, OUTPUT_DIR

PARAMS = EloParams(k_driver=30.0, k_team=60.0, reversion_driver=0.5, reversion_team=0.25)
RUN = {"git_commit": "abc123"}
# (driver_id, driver_code, constructor_id, finish_position, position_text, status)
Row = tuple[str, str | None, str, int, str, str]


def _classified(driver: str, code: str | None, team: str, position: int) -> Row:
    return (driver, code, team, position, str(position), "Finished")


def _retired(driver: str, code: str | None, team: str, position: int) -> Row:
    return (driver, code, team, position, "R", "Retired")


def _race(season: int, round_: int, rows: list[Row]) -> pd.DataFrame:
    return pd.DataFrame(
        [
            {
                "season": season,
                "round": round_,
                "race_name": f"GP {season}-{round_}",
                "date": pd.Timestamp(f"{season}-0{round_}-15"),
                "driver_id": driver,
                "driver_code": code,
                "constructor_id": team,
                "finish_position": position,
                "position_text": position_text,
                "status": status,
            }
            for driver, code, team, position, position_text, status in rows
        ]
    )


def _results() -> pd.DataFrame:
    """Two seasons: `racing_point` becomes `aston_martin` (lineage `force_india`).

    `old` and `haas` only race in 2023, `sub` only in the first race of 2024, `ham` is
    disqualified in the latest race and `zhu` (no driver code) retires in two races.
    """
    return pd.concat(
        [
            _race(
                2023,
                1,
                [
                    _classified("ver", "VER", "red_bull", 1),
                    _classified("ham", "HAM", "mercedes", 2),
                    _classified("rus", "RUS", "mercedes", 3),
                    _classified("str", "STR", "racing_point", 4),
                    _classified("old", "OLD", "haas", 5),
                    _retired("zhu", None, "alfa", 6),
                ],
            ),
            _race(
                2023,
                2,
                [
                    _classified("ham", "HAM", "mercedes", 1),
                    _classified("ver", "VER", "red_bull", 2),
                    _classified("str", "STR", "racing_point", 3),
                    _classified("rus", "RUS", "mercedes", 4),
                    _classified("old", "OLD", "haas", 5),
                    _classified("zhu", None, "alfa", 6),
                ],
            ),
            _race(
                2024,
                1,
                [
                    _classified("ver", "VER", "red_bull", 1),
                    _classified("ham", "HAM", "mercedes", 2),
                    _classified("str", "STR", "aston_martin", 3),
                    _classified("sub", "SUB", "aston_martin", 4),
                    _classified("rus", "RUS", "mercedes", 5),
                    _retired("zhu", None, "alfa", 6),
                ],
            ),
            _race(
                2024,
                2,
                [
                    _classified("ham", "HAM", "mercedes", 1),
                    _classified("str", "STR", "aston_martin", 2),
                    _classified("ver", "VER", "red_bull", 3),
                    _classified("rus", "RUS", "mercedes", 4),
                    _retired("zhu", None, "alfa", 5),
                ],
            ),
            _race(
                2024,
                3,
                [
                    _classified("str", "STR", "aston_martin", 1),
                    _classified("ver", "VER", "red_bull", 2),
                    _classified("rus", "RUS", "mercedes", 3),
                    _classified("zhu", None, "alfa", 4),
                    ("ham", "HAM", "mercedes", 5, "D", "Disqualified"),
                ],
            ),
        ],
        ignore_index=True,
    )


@pytest.fixture(scope="module")
def results() -> pd.DataFrame:
    return _results()


@pytest.fixture(scope="module")
def payload(results) -> dict:
    return elo_ratings_payload(results, PARAMS, run=RUN)


def _by_key(rows: list[dict], key: str) -> dict[str, dict]:
    return {row[key]: row for row in rows}


def _before(results: pd.DataFrame, season: int, round_: int):
    """The state before a race, with the reversion of a new season applied."""
    earlier = results[
        (results["season"] < season) | ((results["season"] == season) & (results["round"] < round_))
    ]
    state = elo_state(earlier, PARAMS)
    state.start_race(season, PARAMS)
    return state


def test_payload_header(payload):
    assert list(payload) == [
        "schema_version",
        "generated_at",
        "after_race",
        "params",
        "drivers",
        "teams",
        "history",
        "run",
    ]
    assert payload["schema_version"] == ELO_SCHEMA_VERSION == 1
    assert pd.Timestamp(payload["generated_at"]).tzinfo is not None
    assert payload["after_race"] == {
        "season": 2024,
        "round": 3,
        "race_name": "GP 2024-3",
        "date": "2024-03-15",
    }
    assert payload["params"] == {
        "k_driver": 30.0,
        "k_team": 60.0,
        "reversion_driver": 0.5,
        "reversion_team": 0.25,
        "initial": 1500.0,
        "scale": 400.0,
    }
    assert payload["run"] == RUN


def test_drivers_are_those_of_the_latest_season_ranked_on_strength(payload):
    drivers = payload["drivers"]

    # `old` only raced in 2023; `sub` raced in 2024 and stays listed.
    assert {row["driver_id"] for row in drivers} == {"ver", "ham", "rus", "str", "sub", "zhu"}
    assert [row["rank"] for row in drivers] == [1, 2, 3, 4, 5, 6]
    strengths = [row["strength"] for row in drivers]
    assert strengths == sorted(strengths, reverse=True)
    assert list(drivers[0]) == [
        "driver_id",
        "driver_code",
        "constructor_id",
        "driver_rating",
        "team_rating",
        "strength",
        "rank",
        "change",
        "races",
    ]
    for row in drivers:
        # Every number is rounded on its own, so the sum differs at most by a rounding step.
        assert row["strength"] == pytest.approx(row["driver_rating"] + row["team_rating"], abs=0.16)


def test_ratings_are_those_of_the_state_after_the_latest_race(results, payload):
    state = elo_state(results, PARAMS)
    drivers = _by_key(payload["drivers"], "driver_id")

    assert drivers["ver"]["team_rating"] == round(state.teams["red_bull"], 1)
    assert drivers["ham"]["team_rating"] == round(state.teams["mercedes"], 1)
    # `alfa` is the lineage `sauber`; `aston_martin` is `force_india`.
    assert drivers["zhu"]["team_rating"] == round(state.teams["sauber"], 1)
    assert drivers["str"]["team_rating"] == round(state.teams["force_india"], 1)
    for row in payload["drivers"]:
        assert row["driver_rating"] == round(state.drivers.get(row["driver_id"], ELO_INITIAL), 1)


def test_driver_has_the_constructor_of_the_latest_race_of_the_season():
    moved = pd.concat(
        [
            _results(),
            _race(2024, 4, [_classified("ver", "VER", "aston_martin", 1)]),
            _race(2024, 5, [_classified("ham", "HAM", "red_bull", 1)]),
        ],
        ignore_index=True,
    )

    drivers = _by_key(elo_ratings_payload(moved, PARAMS, run=RUN)["drivers"], "driver_id")

    # ver left red_bull in round 4; ham's latest race was round 5; sub did not race again.
    assert drivers["ver"]["constructor_id"] == "aston_martin"
    assert drivers["ham"]["constructor_id"] == "red_bull"
    assert drivers["sub"]["constructor_id"] == "aston_martin"
    assert drivers["str"]["constructor_id"] == "aston_martin"
    state = elo_state(moved, PARAMS)
    assert drivers["ver"]["team_rating"] == round(state.teams["force_india"], 1)
    assert drivers["ham"]["team_rating"] == round(state.teams["red_bull"], 1)


def test_driver_change_is_the_effect_of_the_latest_race(results, payload):
    before = _before(results, 2024, 3)
    after = elo_state(results, PARAMS)
    drivers = _by_key(payload["drivers"], "driver_id")
    lineage = {"ver": "red_bull", "rus": "mercedes", "zhu": "sauber", "str": "force_india"}

    for driver, team in lineage.items():
        strength_before = before.drivers[driver] + before.teams[team]
        strength_after = after.drivers[driver] + after.teams[team]
        assert drivers[driver]["change"] == pytest.approx(strength_after - strength_before, abs=0.1)
    assert drivers["str"]["change"] > 0  # won the race
    # Disqualified: the driver rating stays, only the team rating moves with the teammate.
    ham_before = before.drivers["ham"] + before.teams["mercedes"]
    ham_after = after.drivers["ham"] + after.teams["mercedes"]
    assert after.drivers["ham"] == before.drivers["ham"]
    assert drivers["ham"]["change"] == pytest.approx(ham_after - ham_before, abs=0.1)
    # Did not race in the latest race: no effect.
    assert drivers["sub"]["change"] == 0.0


def test_change_leaves_out_the_reversion_of_a_new_season(results):
    first_of_2024 = results[(results["season"] == 2023) | (results["round"] == 1)]
    payload = elo_ratings_payload(first_of_2024, PARAMS, run=RUN)
    drivers = _by_key(payload["drivers"], "driver_id")
    teams = _by_key(payload["teams"], "team")
    last_season = elo_state(first_of_2024[first_of_2024["season"] == 2023], PARAMS)
    after = elo_state(first_of_2024, PARAMS)

    def reverted(rating: float, reversion: float) -> float:
        return ELO_INITIAL + (1 - reversion) * (rating - ELO_INITIAL)

    expected = (
        after.drivers["ver"]
        + after.teams["red_bull"]
        - reverted(last_season.drivers["ver"], 0.5)
        - reverted(last_season.teams["red_bull"], 0.25)
    )
    assert drivers["ver"]["change"] == pytest.approx(expected, abs=0.1)
    assert teams["red_bull"]["change"] == pytest.approx(
        after.teams["red_bull"] - reverted(last_season.teams["red_bull"], 0.25), abs=0.1
    )
    # A plain difference with last season's rating would hide this: the reversion is large.
    plain = after.drivers["ver"] + after.teams["red_bull"]
    plain -= last_season.drivers["ver"] + last_season.teams["red_bull"]
    assert abs(drivers["ver"]["change"] - plain) > 1.0


def test_races_counts_the_classified_races_in_all_the_data(payload):
    drivers = _by_key(payload["drivers"], "driver_id")

    # ver, str and rus were classified in all five races; ham in four (disqualified in the last);
    # zhu retired in 2023-1, 2024-1 and 2024-2 and was classified in 2023-2 and 2024-3.
    assert drivers["ver"]["races"] == 5
    assert drivers["str"]["races"] == 5
    assert drivers["rus"]["races"] == 5
    assert drivers["ham"]["races"] == 4
    assert drivers["zhu"]["races"] == 2
    assert drivers["sub"]["races"] == 1


def test_driver_without_code_has_a_null_code_in_the_json(payload):
    drivers = _by_key(payload["drivers"], "driver_id")

    assert drivers["zhu"]["driver_code"] is None
    assert drivers["ver"]["driver_code"] == "VER"


def test_teams_are_the_lineages_of_the_latest_season(results, payload):
    teams = payload["teams"]
    state = elo_state(results, PARAMS)

    # `haas` only raced in 2023 and is not listed; renamed teams appear under their root id.
    assert [row["team"] for row in teams] == sorted(
        (row["team"] for row in teams), key=lambda team: -state.teams[team]
    )
    assert {row["team"] for row in teams} == {"red_bull", "mercedes", "force_india", "sauber"}
    assert list(teams[0]) == ["team", "constructor_id", "rating", "rank", "change"]
    assert [row["rank"] for row in teams] == [1, 2, 3, 4]
    by_team = _by_key(teams, "team")
    assert by_team["force_india"]["constructor_id"] == "aston_martin"
    assert by_team["sauber"]["constructor_id"] == "alfa"
    assert by_team["mercedes"]["constructor_id"] == "mercedes"
    for team, row in by_team.items():
        assert row["rating"] == round(state.teams[team], 1)


def test_team_change_is_the_effect_of_the_latest_race(results, payload):
    before = _before(results, 2024, 3)
    after = elo_state(results, PARAMS)

    for row in payload["teams"]:
        team = row["team"]
        assert row["change"] == pytest.approx(after.teams[team] - before.teams[team], abs=0.1)
    assert _by_key(payload["teams"], "team")["force_india"]["change"] > 0  # won the race


def test_ties_are_ranked_on_the_id():
    # Nobody is classified, so nobody's rating moves: all strengths are equal.
    race = _race(
        2024,
        1,
        [
            _retired("zed", "ZED", "team_b", 1),
            _retired("abe", "ABE", "team_a", 2),
            _retired("cat", "CAT", "team_a", 3),
        ],
    )

    payload = elo_ratings_payload(race, PARAMS, run=RUN)

    assert [row["driver_id"] for row in payload["drivers"]] == ["abe", "cat", "zed"]
    assert [row["team"] for row in payload["teams"]] == ["team_a", "team_b"]
    assert {row["strength"] for row in payload["drivers"]} == {2 * ELO_INITIAL}
    assert {row["change"] for row in payload["drivers"]} == {0.0}
    assert {row["races"] for row in payload["drivers"]} == {0}


def test_negative_zero_changes_are_written_as_zero():
    race = _race(2024, 1, [_retired("abe", "ABE", "team_a", 1)])

    payload = elo_ratings_payload(race, PARAMS, run=RUN)

    assert str(payload["drivers"][0]["change"]) == "0.0"


def test_history_has_one_entry_per_race_of_the_latest_season(results, payload):
    history = payload["history"]

    assert [(entry["season"], entry["round"]) for entry in history] == [
        (2024, 1),
        (2024, 2),
        (2024, 3),
    ]
    assert [entry["race_name"] for entry in history] == ["GP 2024-1", "GP 2024-2", "GP 2024-3"]
    # Only the participants of a race: `sub` is only in the first.
    assert [{row["driver_id"] for row in entry["drivers"]} for entry in history] == [
        {"ver", "ham", "str", "sub", "rus", "zhu"},
        {"ham", "str", "ver", "rus", "zhu"},
        {"str", "ver", "rus", "zhu", "ham"},
    ]
    assert [{row["team"] for row in entry["teams"]} for entry in history] == [
        {"red_bull", "mercedes", "force_india", "sauber"}
    ] * 3
    for entry in history:
        strengths = [row["strength"] for row in entry["drivers"]]
        assert strengths == sorted(strengths, reverse=True)
        ratings = [row["rating"] for row in entry["teams"]]
        assert ratings == sorted(ratings, reverse=True)
        assert list(entry["drivers"][0]) == ["driver_id", "strength"]
        assert list(entry["teams"][0]) == ["team", "rating"]


def test_history_ratings_are_the_state_after_each_race(results, payload):
    lineage = {"ver": "red_bull", "ham": "mercedes", "rus": "mercedes", "zhu": "sauber"}
    lineage |= {"str": "force_india", "sub": "force_india"}
    for entry in payload["history"]:
        prefix = results[
            (results["season"] < entry["season"])
            | ((results["season"] == entry["season"]) & (results["round"] <= entry["round"]))
        ]
        state = elo_state(prefix, PARAMS)
        for row in entry["drivers"]:
            driver, team = row["driver_id"], lineage[row["driver_id"]]
            expected = state.drivers.get(driver, ELO_INITIAL) + state.teams.get(team, ELO_INITIAL)
            assert row["strength"] == round(expected, 1)
        for row in entry["teams"]:
            assert row["rating"] == round(state.teams[row["team"]], 1)

    # The last entry is the state of the ranking itself.
    final = {row["driver_id"]: row["strength"] for row in payload["history"][-1]["drivers"]}
    assert final == {
        row["driver_id"]: row["strength"] for row in payload["drivers"] if row["driver_id"] in final
    }


def test_the_first_race_ever_has_one_history_entry_and_changes_from_the_start(results):
    payload = elo_ratings_payload(results.head(6), PARAMS, run=RUN)

    assert [entry["round"] for entry in payload["history"]] == [1]
    # Without an earlier race everybody started at 1500: the change is the whole move.
    ver = _by_key(payload["drivers"], "driver_id")["ver"]
    assert ver["change"] == pytest.approx(ver["strength"] - 2 * ELO_INITIAL, abs=0.1)
    assert ver["change"] > 0


def test_payload_is_independent_of_the_row_order_and_does_not_change_the_input(results):
    shuffled = results.sample(frac=1.0, random_state=1).reset_index(drop=True)
    before = shuffled.copy()

    first = elo_ratings_payload(results, PARAMS, run=RUN)
    second = elo_ratings_payload(shuffled, PARAMS, run=RUN)

    pd.testing.assert_frame_equal(shuffled, before)
    for payload in (first, second):
        del payload["generated_at"]
    assert first == second


def test_payload_is_plain_json(payload, tmp_path):
    path = write_elo_ratings(payload, tmp_path / "elo.json")

    saved = strict_json(path)

    assert saved["drivers"] == payload["drivers"]
    assert saved["history"] == payload["history"]
    assert saved["after_race"]["date"] == "2024-03-15"


def test_payload_needs_results_with_the_report_columns(results):
    with pytest.raises(ValueError, match="No results"):
        elo_ratings_payload(results.iloc[0:0], PARAMS, run=RUN)
    with pytest.raises(ValueError, match="driver_code"):
        elo_ratings_payload(results.drop(columns=["driver_code"]), PARAMS, run=RUN)


def test_write_does_not_rewrite_an_unchanged_payload(payload, tmp_path, caplog):
    path = tmp_path / "output" / "elo_ratings.json"
    caplog.set_level(logging.INFO)

    assert write_elo_ratings(payload, path) == path
    first = path.read_text(encoding="utf-8")
    assert "Elo ratings saved" in caplog.text

    again = {**payload, "generated_at": "2099-01-01T00:00:00+00:00", "run": {"git_commit": "new"}}
    caplog.clear()
    write_elo_ratings(again, path)

    assert path.read_text(encoding="utf-8") == first
    assert "Elo ratings unchanged, not rewritten" in caplog.text

    changed = {**payload, "drivers": payload["drivers"][1:]}
    write_elo_ratings(changed, path)

    assert json.loads(path.read_text(encoding="utf-8"))["drivers"] == changed["drivers"]


def test_default_output_path_is_in_the_output_folder():
    assert ELO_PATH == OUTPUT_DIR / "elo_ratings.json"


def test_format_shows_the_race_and_the_strongest_drivers(payload):
    text = format_elo_ratings(payload, top=3)
    lines = text.splitlines()

    assert lines[0] == "Elo ratings after GP 2024-3 2024 (round 3, 2024-03-15)"
    assert lines[1].split() == ["Rank", "Driver", "Team", "Strength", "Driver", "Team", "Change"]
    assert [line.split()[0] for line in lines[2:5]] == ["1", "2", "3"]
    assert lines[-1] == "(top 3 of 6 drivers; all of them are in the JSON file)"
    first = payload["drivers"][0]
    assert lines[2].split() == [
        "1",
        first["driver_code"],
        first["constructor_id"],
        f"{first['strength']:.1f}",
        f"{first['driver_rating']:.1f}",
        f"{first['team_rating']:.1f}",
        f"{first['change']:+.1f}",
    ]


def test_format_uses_the_driver_id_without_a_code_and_shows_all_drivers_when_few(payload):
    text = format_elo_ratings(payload)

    assert len(text.splitlines()) == 2 + 6
    assert "(top" not in text
    zhu = next(line for line in text.splitlines() if "alfa" in line)
    assert zhu.split()[1] == "zhu"


# --- The command `f1 elo` ---


def _redirect(monkeypatch, raw_dir, output_path):
    monkeypatch.setattr(cli, "load_all_results", partial(load_all_results, raw_dir))
    monkeypatch.setattr(
        cli, "write_elo_ratings", partial(write_elo_ratings, output_path=output_path)
    )


def test_cli_elo_writes_the_ratings_and_prints_the_table(tmp_path, monkeypatch):
    raw_dir = write_raw_dir(tmp_path, [2023, 2024], rounds=3, retirements=True)
    output_path = tmp_path / "elo_ratings.json"
    _redirect(monkeypatch, raw_dir, output_path)

    result = CliRunner().invoke(cli.app, ["elo"])

    assert result.exit_code == 0, result.output
    assert result.stdout.startswith("Elo ratings after Race 2024-3 2024 (round 3, 2024-03-15)")
    saved = strict_json(output_path)
    assert saved["schema_version"] == 1
    assert saved["after_race"]["round"] == 3
    assert len(saved["drivers"]) == 6
    assert [entry["round"] for entry in saved["history"]] == [1, 2, 3]
    assert len(result.stdout.splitlines()) == 2 + 6
    # The configured parameters and the provenance of the run are stored.
    assert saved["params"]["k_driver"] == saved["run"]["config"]["features"]["elo_k_driver"]
    assert saved["run"]["config"]["model"]["final"]


def test_cli_elo_does_not_rewrite_unchanged_ratings(tmp_path, monkeypatch):
    raw_dir = write_raw_dir(tmp_path, [2024], rounds=2)
    output_path = tmp_path / "elo_ratings.json"
    _redirect(monkeypatch, raw_dir, output_path)
    runner = CliRunner()
    runner.invoke(cli.app, ["elo"])
    first = output_path.read_text(encoding="utf-8")

    result = runner.invoke(cli.app, ["elo"])

    assert result.exit_code == 0, result.output
    assert output_path.read_text(encoding="utf-8") == first


def test_cli_elo_stops_on_results_it_cannot_use(results, monkeypatch, caplog):
    monkeypatch.setattr(cli, "load_all_results", lambda: results.iloc[0:0])

    result = CliRunner().invoke(cli.app, ["elo"])

    assert result.exit_code == 1
    assert "No results" in caplog.text
