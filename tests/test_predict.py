import json
import logging
import math
import subprocess
from datetime import date

import numpy as np
import pandas as pd
import pytest
import requests
from typer.testing import CliRunner

from f1_predictor import cli, runinfo
from f1_predictor.config import BacktestConfig, ModelConfig, ProjectConfig, load_config
from f1_predictor.data.fetch import QualifyingNotAvailableError, fetch_race_entry
from f1_predictor.data.jolpica import JolpicaClient, JolpicaError
from f1_predictor.data.parse import flatten_race_entry
from f1_predictor.evaluation.backtest import run_backtest
from f1_predictor.evaluation.metrics import METRIC_COLUMNS, score_race
from f1_predictor.features.build import build_features
from f1_predictor.models.odds import PROBABILITY_COLUMNS, SEED, SIMULATIONS, OddsConfig, race_odds
from f1_predictor.models.predict import (
    PredictionError,
    format_percent,
    format_prediction,
    predict_race,
    write_prediction,
)
from f1_predictor.models.train import ModelSpec
from f1_predictor.output import json_ready, read_json, write_json_if_changed

POINTS = {1: 25.0, 2: 18.0, 3: 15.0, 4: 12.0, 5: 10.0}
SMALL_PARAMS = {
    "ridge": {"alpha": 1.0},
    "xgb_regressor": {"max_depth": 2, "n_estimators": 5},
    "xgb_ranker": {"max_depth": 2, "n_estimators": 5},
}


ODDS = OddsConfig(temperature=0.5, retirement="recent")


def _project(
    family: str = "xgb_ranker", min_train_races: int = 2, odds: OddsConfig | None = None
) -> ProjectConfig:
    spec = ModelSpec(family, "all", SMALL_PARAMS[family])
    return ProjectConfig(
        model=ModelConfig(final=family, tuned={family: spec}),
        backtest=BacktestConfig(min_train_races=min_train_races),
        odds=odds,
    )


def _raw_dir(tmp_path, seasons=(2022, 2023), rounds: int = 3, n_drivers: int = 6):
    """Raw season files as `f1 fetch` writes them, with synthetic results."""
    rng = np.random.default_rng(0)
    raw_dir = tmp_path / "raw"
    raw_dir.mkdir()
    for season in seasons:
        frames = []
        for round_ in range(1, rounds + 1):
            quali = rng.permutation(n_drivers) + 1
            finish = quali.copy()
            first, second = rng.choice(n_drivers, 2, replace=False)
            finish[[first, second]] = finish[[second, first]]
            frames.append(
                pd.DataFrame(
                    {
                        "season": season,
                        "round": round_,
                        "race_name": f"Race {season}-{round_}",
                        "circuit_id": f"circuit_{round_}",
                        "date": pd.Timestamp(f"{season}-0{round_}-15"),
                        "driver_id": [f"d{index}" for index in range(n_drivers)],
                        "driver_code": [f"D{index}" for index in range(n_drivers)],
                        "constructor_id": [f"team_{index // 2}" for index in range(n_drivers)],
                        "grid": quali,
                        "finish_position": finish,
                        "position_text": [str(position) for position in finish],
                        "status": "Finished",
                        "points": [POINTS.get(position, 0.0) for position in finish],
                        "laps": 50,
                        "quali_position": pd.array(quali, dtype="Int64"),
                        "q1_seconds": 81.0 + 0.3 * quali,
                        "q2_seconds": 80.5 + 0.2 * quali,
                        "q3_seconds": 80.0 + 0.1 * quali,
                        "sprint_points": 0.0,
                    }
                )
            )
        pd.concat(frames, ignore_index=True).to_parquet(
            raw_dir / f"results_{season}.parquet", index=False
        )
    return raw_dir


def _qualifying_race(season: int, round_: int, drivers: list[str]) -> dict:
    return {
        "season": str(season),
        "round": str(round_),
        "raceName": "Next Grand Prix",
        "Circuit": {"circuitId": "circuit_1"},
        "date": f"{season}-03-10",
        "QualifyingResults": [
            {
                "position": str(position),
                "Driver": {"driverId": driver, "code": driver.upper()},
                "Constructor": {"constructorId": f"team_{index // 2}"},
                "Q1": f"1:21.{position:03d}",
                "Q2": f"1:20.{position:03d}",
                "Q3": f"1:19.{position:03d}",
            }
            for index, (position, driver) in enumerate(enumerate(drivers, start=1))
        ],
    }


class QualifyingClient(JolpicaClient):
    """Client without network that returns a fixed qualifying and remembers the paths."""

    def __init__(self, races: list[dict]) -> None:
        self._races = races
        self.paths: list[str] = []

    def races(self, path: str):
        self.paths.append(path)
        return iter(self._races)


class UnusedClient(JolpicaClient):
    def __init__(self) -> None:
        pass

    def races(self, path: str):
        raise AssertionError(f"Unexpected API call: {path}")


def _ranks(payload: dict) -> dict[str, int]:
    return {row["driver_id"]: row["predicted_position"] for row in payload["predictions"]}


# --- Entry list from qualifying ---


def test_flatten_race_entry_reads_driver_team_and_qualifying_result():
    rows = flatten_race_entry(_qualifying_race(2024, 1, ["a", "b"]))

    assert rows[1] == {
        "season": 2024,
        "round": 1,
        "race_name": "Next Grand Prix",
        "circuit_id": "circuit_1",
        "date": "2024-03-10",
        "driver_id": "b",
        "driver_code": "B",
        "constructor_id": "team_0",
        "quali_position": 2,
        "q1_seconds": 81.002,
        "q2_seconds": 80.002,
        "q3_seconds": 79.002,
    }


def test_fetch_race_entry_asks_one_race_and_requires_qualifying():
    client = QualifyingClient([_qualifying_race(2024, 2, ["a", "b"])])

    entry = fetch_race_entry(2024, 2, client)

    assert client.paths == ["2024/2/qualifying"]
    assert entry["driver_id"].tolist() == ["a", "b"]
    assert str(entry["quali_position"].dtype) == "Int64"
    assert entry["q3_seconds"].tolist() == [79.001, 79.002]
    with pytest.raises(QualifyingNotAvailableError, match="No qualifying result yet"):
        fetch_race_entry(2024, 3, QualifyingClient([]))


# --- Predicting ---


@pytest.mark.parametrize("family", ["xgb_ranker", "xgb_regressor", "ridge"])
def test_retrospective_prediction_equals_the_backtest_fold(tmp_path, family):
    raw_dir = _raw_dir(tmp_path)
    project = _project(family, odds=ODDS)

    payload = predict_race(2023, 3, project, raw_dir, client=UnusedClient())

    # The same race in the walk-forward backtest, with features on all data.
    data = build_features(
        pd.concat(
            [pd.read_parquet(path) for path in sorted(raw_dir.glob("*.parquet"))],
            ignore_index=True,
        )
    )
    ordered = data.sort_values(["season", "round"], kind="stable")
    is_race = (ordered["season"] == 2023) & (ordered["round"] == 3)
    before = (ordered["season"] < 2023) | ((ordered["season"] == 2023) & (ordered["round"] < 3))
    race = ordered.loc[is_race]
    predictor = project.final_spec.predictor(project.features).fit(ordered.loc[before])
    fold = predictor.predict(race)
    assert _ranks(payload) == dict(zip(race["driver_id"], fold.tolist(), strict=True))
    # The odds of the same fold: the same scores, training races and random stream.
    fold_odds = race_odds(predictor.score(race), ordered.loc[before], race, ODDS).round(3)
    fold_odds["driver_id"] = race["driver_id"]
    saved = pd.DataFrame(payload["predictions"]).set_index("driver_id")
    pd.testing.assert_frame_equal(
        saved[PROBABILITY_COLUMNS].sort_index(),
        fold_odds.set_index("driver_id")[PROBABILITY_COLUMNS].sort_index(),
    )

    backtest = run_backtest(data, {"model": project.final_spec.factory(project.features)}, 2)
    expected = backtest.set_index(["season", "round"]).loc[(2023, 3), METRIC_COLUMNS]
    scores = score_race(race, race["driver_id"].map(_ranks(payload)))
    assert scores == pytest.approx(expected.to_dict())

    assert payload["result_known"] is True
    assert payload["model"]["training"]["last_race"] == {"season": 2023, "round": 2}
    assert payload["model"]["training"]["races"] == 5
    assert payload["odds"] == {
        "temperature": 0.5,
        "retirement": "recent",
        "simulations": SIMULATIONS,
        "seed": SEED,
    }
    # The thread count is a runtime setting: the website JSON does not depend on it.
    assert {"threads", "n_jobs"}.isdisjoint(payload["model"]["params"])


def test_prediction_ignores_the_result_of_the_predicted_race(tmp_path):
    raw_dir = _raw_dir(tmp_path)
    original = predict_race(2023, 3, _project(odds=ODDS), raw_dir)

    path = raw_dir / "results_2023.parquet"
    raw = pd.read_parquet(path)
    race = raw["round"] == 3
    raw.loc[race, "finish_position"] = raw.loc[race, "finish_position"].to_numpy()[::-1]
    raw.loc[race, "points"] = 99.0
    raw.loc[race, "status"] = "Engine"
    raw.to_parquet(path, index=False)

    changed = predict_race(2023, 3, _project(odds=ODDS), raw_dir)

    # The order and the odds (retirement rate included) only use the earlier races.
    assert changed["predictions"] == original["predictions"]
    assert "win_probability" in original["predictions"][0]
    assert changed["odds"] == original["odds"]


def test_upcoming_race_uses_live_qualifying_including_new_drivers(tmp_path):
    raw_dir = _raw_dir(tmp_path)
    drivers = ["d3", "rookie", "d0", "d1", "d2", "d4"]
    client = QualifyingClient([_qualifying_race(2024, 1, drivers)])

    payload = predict_race(2024, 1, _project(), raw_dir, client)

    assert client.paths == ["2024/1/qualifying"]
    assert payload["result_known"] is False
    assert payload["race"] == {
        "season": 2024,
        "round": 1,
        "race_name": "Next Grand Prix",
        "circuit_id": "circuit_1",
        "date": "2024-03-10",
    }
    rows = payload["predictions"]
    assert [row["predicted_position"] for row in rows] == list(range(1, 7))
    assert {row["driver_id"] for row in rows} == set(drivers)
    rookie = next(row for row in rows if row["driver_id"] == "rookie")
    assert rookie == {
        "predicted_position": rookie["predicted_position"],
        "driver_id": "rookie",
        "driver_code": "ROOKIE",
        "constructor_id": "team_0",
        "quali_position": 2,
    }
    assert payload["model"]["training"]["last_race"] == {"season": 2023, "round": 3}


def test_upcoming_race_gets_odds_including_for_new_drivers(tmp_path):
    raw_dir = _raw_dir(tmp_path)
    drivers = ["d3", "rookie", "d0", "d1", "d2", "d4"]
    client = QualifyingClient([_qualifying_race(2024, 1, drivers)])

    payload = predict_race(2024, 1, _project(odds=ODDS), raw_dir, client)

    rows = payload["predictions"]
    rookie = next(row for row in rows if row["driver_id"] == "rookie")
    assert set(PROBABILITY_COLUMNS) <= set(rookie)
    assert list(rookie) == [
        "predicted_position",
        "driver_id",
        "driver_code",
        "constructor_id",
        "quali_position",
        *PROBABILITY_COLUMNS,
    ]
    # Rounded to three decimals, so the sums are only exact within the rounding.
    assert sum(row["win_probability"] for row in rows) == pytest.approx(1.0, abs=0.01)
    assert sum(row["podium_probability"] for row in rows) == pytest.approx(3.0, abs=0.01)
    assert sum(row["top10_probability"] for row in rows) == pytest.approx(6.0, abs=0.01)
    for row in rows:
        assert 0 <= row["win_probability"] <= row["podium_probability"] <= row["top10_probability"]
        assert row["not_classified_probability"] == 0.0  # the synthetic races have no retirement
    assert list(payload)[:8] == [
        "schema_version",
        "generated_at",
        "race",
        "result_known",
        "prediction_moment",
        "model",
        "odds",
        "predictions",
    ]
    assert payload["result_known"] is False


def test_prediction_without_an_odds_section_has_no_odds(tmp_path):
    payload = predict_race(2023, 3, _project(odds=None), _raw_dir(tmp_path))

    assert "odds" not in payload
    assert all(
        set(row)
        == {
            "predicted_position",
            "driver_id",
            "driver_code",
            "constructor_id",
            "quali_position",
        }
        for row in payload["predictions"]
    )


def test_the_odds_of_a_second_run_are_identical_and_not_rewritten(tmp_path, caplog):
    caplog.set_level(logging.INFO)
    raw_dir = _raw_dir(tmp_path)
    output_dir = tmp_path / "predictions"
    first = predict_race(2023, 3, _project(odds=ODDS), raw_dir)
    path = write_prediction(first, output_dir)
    before = path.stat().st_mtime_ns

    second = predict_race(2023, 3, _project(odds=ODDS), raw_dir)
    write_prediction(second, output_dir)

    volatile = ("generated_at", "run")
    assert {k: v for k, v in first.items() if k not in volatile} == {
        k: v for k, v in second.items() if k not in volatile
    }
    assert path.stat().st_mtime_ns == before
    assert "Prediction unchanged" in caplog.text


@pytest.mark.parametrize(
    ("season", "round_", "min_train_races", "message"),
    [
        (2023, 5, 2, r"Round\(s\) \[4\] of 2023 are missing"),
        (2025, 1, 2, "runs up to season 2023"),
        (2023, 1, 4, "Too few earlier races to train on: 3, at least 4"),
    ],
)
def test_prediction_reports_missing_history_before_calling_the_api(
    tmp_path, season, round_, min_train_races, message
):
    raw_dir = _raw_dir(tmp_path)

    with pytest.raises(PredictionError, match=message):
        predict_race(
            season, round_, _project(min_train_races=min_train_races), raw_dir, UnusedClient()
        )


def test_upcoming_race_without_qualifying_cannot_be_predicted(tmp_path):
    raw_dir = _raw_dir(tmp_path)

    with pytest.raises(QualifyingNotAvailableError, match="predict after qualifying"):
        predict_race(2024, 1, _project(), raw_dir, QualifyingClient([]))


# --- JSON output ---


def _strict_json(text: str) -> dict:
    def reject(constant: str) -> None:
        raise AssertionError(f"Invalid JSON constant: {constant}")

    return json.loads(text, parse_constant=reject)


def test_written_prediction_is_strict_json_with_the_contract_keys(tmp_path):
    raw_dir = _raw_dir(tmp_path)
    payload = predict_race(2023, 3, _project(), raw_dir)

    path = write_prediction(payload, tmp_path / "predictions")

    assert path.name == "2023-03.json"
    saved = _strict_json(path.read_text(encoding="utf-8"))
    assert saved == payload
    assert saved["schema_version"] == 1
    assert set(saved) == {
        "schema_version",
        "generated_at",
        "race",
        "result_known",
        "prediction_moment",
        "model",
        "predictions",
        "run",
    }
    assert set(saved["run"]) == {"git_commit", "git_dirty", "package_version", "versions", "config"}
    assert saved["run"]["config"]["model"]["final"] == "xgb_ranker"


def test_latest_json_follows_the_chronologically_latest_race(tmp_path):
    raw_dir = _raw_dir(tmp_path)
    output_dir = tmp_path / "predictions"
    later = predict_race(2023, 3, _project(), raw_dir)
    earlier = predict_race(2023, 2, _project(), raw_dir)

    write_prediction(later, output_dir)
    write_prediction(earlier, output_dir)

    latest = _strict_json((output_dir / "latest.json").read_text(encoding="utf-8"))
    assert latest["race"]["round"] == 3
    assert sorted(path.name for path in output_dir.iterdir()) == [
        "2023-02.json",
        "2023-03.json",
        "latest.json",
    ]


def test_unchanged_prediction_is_not_rewritten(tmp_path, caplog):
    caplog.set_level(logging.INFO)
    payload = predict_race(2023, 3, _project(), _raw_dir(tmp_path))
    output_dir = tmp_path / "predictions"
    path = write_prediction(payload, output_dir)
    files = (path, output_dir / "latest.json")
    before = [file.stat().st_mtime_ns for file in files]

    # A later run: only time and provenance differ.
    later = {**payload, "generated_at": "2099-01-01T00:00:00+00:00", "run": {"git_commit": "x"}}
    write_prediction(later, output_dir)

    assert [file.stat().st_mtime_ns for file in files] == before
    assert _strict_json(path.read_text(encoding="utf-8"))["generated_at"] == payload["generated_at"]
    assert "Prediction unchanged" in caplog.text


@pytest.mark.parametrize(
    ("existing_known", "new_known", "rewritten"),
    [
        (False, True, False),  # a retrospective prediction never replaces the pre-race one
        (False, False, True),  # e.g. a corrected qualifying before the race
        (True, True, True),
        (True, False, True),
    ],
)
def test_prediction_overwrite_rules(tmp_path, caplog, existing_known, new_known, rewritten):
    payload = predict_race(2023, 3, _project(), _raw_dir(tmp_path))
    output_dir = tmp_path / "predictions"
    write_prediction({**payload, "result_known": existing_known}, output_dir)
    changed = {**payload, "result_known": new_known, "predictions": payload["predictions"][::-1]}

    path = write_prediction(changed, output_dir)

    saved = _strict_json(path.read_text(encoding="utf-8"))
    assert (saved["predictions"] == changed["predictions"]) is rewritten
    assert saved["result_known"] is (new_known if rewritten else existing_known)
    assert _strict_json((output_dir / "latest.json").read_text(encoding="utf-8")) == saved
    assert ("it stays" in caplog.text) is not rewritten


def test_write_json_if_changed_ignores_generated_at_and_run(tmp_path):
    path = tmp_path / "output.json"
    first = {"schema_version": 1, "generated_at": "2026-11-28T18:17:00+00:00", "value": 1.5}
    first["run"] = {"git_commit": "a"}

    assert write_json_if_changed(path, first) is True
    text = path.read_text(encoding="utf-8")
    later = {**first, "generated_at": "2026-11-28T21:17:00+00:00", "run": {"git_commit": "b"}}
    assert write_json_if_changed(path, later) is False
    assert path.read_text(encoding="utf-8") == text
    assert write_json_if_changed(path, {**later, "value": float("nan")}) is True
    assert read_json(path)["value"] is None
    assert read_json(path)["run"] == {"git_commit": "b"}


def test_write_json_if_changed_overwrites_an_unreadable_file(tmp_path, caplog):
    path = tmp_path / "output.json"
    path.write_text("{broken", encoding="utf-8")

    assert write_json_if_changed(path, {"value": 1}) is True
    assert read_json(path) == {"value": 1}
    assert "not valid JSON" in caplog.text
    path.write_text("[1, 2]", encoding="utf-8")
    assert read_json(path) is None
    assert read_json(tmp_path / "missing.json") is None


def test_json_ready_turns_missing_values_into_null():
    value = {
        "nan": float("nan"),
        "inf": math.inf,
        "na": pd.NA,
        "nat": pd.NaT,
        "numpy": [np.int64(3), np.float64(0.5), np.bool_(True)],
        "date": date(2026, 11, 29),
        "tuple": (1, "a"),
    }

    assert json_ready(value) == {
        "nan": None,
        "inf": None,
        "na": None,
        "nat": None,
        "numpy": [3, 0.5, True],
        "date": "2026-11-29",
        "tuple": [1, "a"],
    }
    with pytest.raises(TypeError, match="object"):
        json_ready(object())


def test_format_prediction_lists_drivers_in_predicted_order(tmp_path):
    payload = predict_race(2023, 3, _project(), _raw_dir(tmp_path))

    lines = format_prediction(payload).splitlines()

    assert lines[0].startswith("Race 2023-3 2023 (round 3)")
    first = payload["predictions"][0]
    assert lines[2].split() == [
        "1",
        first["driver_code"],
        first["constructor_id"],
        str(first["quali_position"]),
    ]
    assert lines[-1].startswith("Retrospective")
    assert "Win" not in lines[1]


def test_format_prediction_shows_the_odds_in_whole_percents(tmp_path):
    payload = predict_race(2023, 3, _project(odds=ODDS), _raw_dir(tmp_path))

    lines = format_prediction(payload).splitlines()

    assert lines[1].split() == ["Pos", "Driver", "Team", "Qual.", "Win", "Podium", "Top", "10"]
    first = payload["predictions"][0]
    assert lines[2].split()[4:] == [
        format_percent(first["win_probability"]),
        format_percent(first["podium_probability"]),
        format_percent(first["top10_probability"]),
    ]
    assert all(cell.endswith("%") for cell in lines[2].split()[4:])
    # Right-aligned columns: every line is as wide as the header.
    assert len({len(line) for line in lines[1:-1]}) == 1


@pytest.mark.parametrize(
    ("probability", "text"),
    [
        (0.0, "<1%"),  # stored with 3 decimals: 0 can hide a chance below 0.05%
        (0.0004, "<1%"),
        (0.0049, "<1%"),
        (0.005, "1%"),
        (0.014, "1%"),
        (0.015, "2%"),
        (0.285, "29%"),  # half up, despite 0.285 * 100 < 28.5 in floating point
        (0.5, "50%"),
        (0.994, "99%"),
        (1.0, "100%"),
    ],
)
def test_format_percent_rounds_to_whole_percents_with_a_floor_label(probability, text):
    assert format_percent(probability) == text


# --- Provenance ---


def test_run_metadata_records_config_and_survives_missing_git(monkeypatch):
    def no_git(*args, **kwargs):
        raise FileNotFoundError("git")

    monkeypatch.setattr(subprocess, "run", no_git)

    metadata = runinfo.run_metadata(load_config())

    assert metadata["git_commit"] is None
    assert metadata["git_dirty"] is None
    assert metadata["config"] == load_config().to_dict()
    assert set(metadata["versions"]) == {"python", "xgboost", "scikit-learn", "pandas"}


# --- CLI ---


def test_cli_predict_writes_json_and_prints_table(tmp_path, monkeypatch):
    payload = predict_race(2023, 3, _project(), _raw_dir(tmp_path))
    calls = []

    def fake_predict(season, round_number, project):
        calls.append((season, round_number, project.final_spec.name))
        return payload

    monkeypatch.setattr(cli, "predict_race", fake_predict)
    monkeypatch.setattr(
        cli, "write_prediction", lambda data: write_prediction(data, tmp_path / "out")
    )

    result = CliRunner().invoke(cli.app, ["predict", "--season", "2023", "--round", "3"])

    assert result.exit_code == 0, result.output
    assert calls == [(2023, 3, "xgb_ranker_d2_n50_classified_all")]
    assert result.stdout.splitlines()[0].startswith("Race 2023-3")
    assert (tmp_path / "out" / "2023-03.json").exists()


def test_cli_predict_reports_missing_qualifying(monkeypatch, caplog):
    def no_qualifying(season, round_number, project):
        raise QualifyingNotAvailableError("No qualifying result yet for 2026 round 22")

    monkeypatch.setattr(cli, "predict_race", no_qualifying)

    result = CliRunner().invoke(cli.app, ["predict", "--season", "2026", "--round", "22"])

    assert result.exit_code == 1
    assert "No qualifying result yet" in caplog.text


@pytest.mark.parametrize(
    "error",
    [JolpicaError("Failed after 5 attempts"), requests.ConnectionError("no network")],
)
def test_cli_predict_reports_unreachable_api(monkeypatch, caplog, error):
    def unreachable(season, round_number, project):
        raise error

    monkeypatch.setattr(cli, "predict_race", unreachable)

    result = CliRunner().invoke(cli.app, ["predict", "--season", "2026", "--round", "22"])

    assert result.exit_code == 1
    assert "Jolpica API not reachable" in caplog.text
    assert str(error) in caplog.text


def test_cli_predict_requires_season_and_round():
    result = CliRunner().invoke(cli.app, ["predict", "--season", "2026"])

    assert result.exit_code != 0


def _fake_prediction(payload: dict, calls: list):
    def fake_predict(season, round_number, project):
        calls.append((season, round_number))
        return payload

    return fake_predict


def test_cli_predict_next_predicts_the_race_from_the_calendar(tmp_path, monkeypatch):
    payload = predict_race(2023, 3, _project(), _raw_dir(tmp_path))
    calls = []
    monkeypatch.setattr(cli, "race_to_predict", lambda: (2023, 3))
    monkeypatch.setattr(cli, "predict_race", _fake_prediction(payload, calls))
    monkeypatch.setattr(
        cli, "write_prediction", lambda data: write_prediction(data, tmp_path / "out")
    )

    result = CliRunner().invoke(cli.app, ["predict", "--next"])

    assert result.exit_code == 0, result.output
    assert calls == [(2023, 3)]
    assert (tmp_path / "out" / "2023-03.json").exists()


def test_cli_predict_next_without_a_race_to_predict_does_nothing(monkeypatch):
    calls = []
    monkeypatch.setattr(cli, "race_to_predict", lambda: None)
    monkeypatch.setattr(cli, "predict_race", _fake_prediction({}, calls))

    result = CliRunner().invoke(cli.app, ["predict", "--next"])

    assert result.exit_code == 0, result.output
    assert calls == []
    assert result.stdout == ""


def test_cli_predict_next_waits_while_jolpica_has_no_qualifying(monkeypatch, caplog):
    caplog.set_level(logging.INFO)

    def no_qualifying(season, round_number, project):
        raise QualifyingNotAvailableError("No qualifying result yet for 2026 round 22")

    monkeypatch.setattr(cli, "race_to_predict", lambda: (2026, 22))
    monkeypatch.setattr(cli, "predict_race", no_qualifying)

    result = CliRunner().invoke(cli.app, ["predict", "--next"])

    # In a scheduled run that is not an error: a later run tries again.
    assert result.exit_code == 0, result.output
    assert "2026 round 22 is not in Jolpica yet" in caplog.text


def test_cli_predict_next_reports_an_unreachable_calendar(monkeypatch, caplog):
    def unreachable():
        raise JolpicaError("Failed after 5 attempts")

    monkeypatch.setattr(cli, "race_to_predict", unreachable)

    result = CliRunner().invoke(cli.app, ["predict", "--next"])

    assert result.exit_code == 1
    assert "Jolpica API not reachable" in caplog.text


@pytest.mark.parametrize(
    "args",
    [
        ["predict"],
        ["predict", "--round", "3"],
        ["predict", "--next", "--season", "2026"],
        ["predict", "--next", "--season", "2026", "--round", "22"],
    ],
)
def test_cli_predict_takes_either_next_or_season_and_round(args, monkeypatch):
    monkeypatch.setattr(cli, "race_to_predict", lambda: pytest.fail("no calendar expected"))

    result = CliRunner().invoke(cli.app, args)

    assert result.exit_code == 2
