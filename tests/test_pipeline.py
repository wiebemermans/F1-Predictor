"""Integration test: the full CLI pipeline on a mini dataset of three races that have been run.

`f1 fetch` -> `features` -> `backtest` (all suites) -> `elo` -> `train` -> `predict` ->
`evaluate`, as a new user runs them (see docs/usage.md). In addition a race weekend as the
workflows run through it automatically (docs/automation.md): `predict --next` and `readme` at
different moments, the result that comes in, the backtests, `elo` and `evaluate`. Jolpica is
replaced by the fixture `tests/fixtures/jolpica_mini.json` and all paths point to a
temporary folder; otherwise the real code runs. Every run happens once per module, the tests
each check one step.
"""

import copy
import inspect
import json
from dataclasses import dataclass
from datetime import datetime
from functools import partial
from pathlib import Path

import pandas as pd
import pytest
import yaml
from helpers import strict_json
from typer.testing import CliRunner

from f1_predictor import cli
from f1_predictor.config import ProjectConfig, load_config
from f1_predictor.data import fetch as fetch_module
from f1_predictor.data.calendar import race_to_predict
from f1_predictor.data.fetch import fetch_seasons
from f1_predictor.data.jolpica import PAGE_LIMIT, JolpicaClient
from f1_predictor.data.load import load_all_results
from f1_predictor.elo_ratings import write_elo_ratings
from f1_predictor.evaluation.backtest import run_baseline_backtest, run_feature_backtest
from f1_predictor.evaluation.history import evaluate_predictions, write_prediction_history
from f1_predictor.evaluation.model_selection import run_model_backtest, write_comparison_json
from f1_predictor.evaluation.odds import REFERENCE
from f1_predictor.evaluation.odds_backtest import run_odds_backtest
from f1_predictor.features.build import feature_columns, write_feature_table
from f1_predictor.models.predict import format_percent, predict_race, write_prediction
from f1_predictor.models.train import train_final_model
from f1_predictor.paths import OUTPUT_DIR, ROOT
from f1_predictor.readme import (
    README_END,
    README_START,
    SCORE_END,
    SCORE_START,
    update_readme,
)

FIXTURE = Path(__file__).parent / "fixtures" / "jolpica_mini.json"
# Safety net: if a redirect is missing, the pipeline writes into the repo and the test fails.
REPO_PATHS = (ROOT / "data", ROOT / "output", ROOT / "README.md")
README_PLACEHOLDER = "No prediction yet."
SCORE_PLACEHOLDER = "No scored race yet."
CONFIG = {
    "data": {"start_season": 2023, "end_season": 2024},
    "model": {
        "final": "xgb_ranker",
        "tuned": {
            "ridge": {"feature_set": "upto_championship", "params": {"alpha": 1.0}},
            "xgb_ranker": {"feature_set": "all", "params": {"max_depth": 2, "n_estimators": 5}},
        },
    },
    "backtest": {"min_train_races": 1},
    "odds": {"temperature": 1.0, "retirement": "recent"},
}
COMMANDS = [
    ["fetch"],
    ["features"],
    ["backtest", "--suite", "baselines"],
    ["backtest", "--suite", "features"],
    ["backtest"],
    ["elo"],
    ["train"],
    ["predict", "--season", "2024", "--round", "1"],  # already run: retrospective prediction
    ["predict", "--season", "2024", "--round", "2"],  # after qualifying, before the race
    ["evaluate"],
    ["readme"],
]
# With `min_train_races: 1` 2023-1 is only training history.
TEST_RACES = [(2023, 2), (2024, 1)]
CONTRACT_KEYS = {
    "schema_version",
    "generated_at",
    "race",
    "result_known",
    "prediction_moment",
    "model",
    "odds",
    "predictions",
    "run",
}


class FixtureClient(JolpicaClient):
    """Jolpica without network: `get` returns pages from the fixture, `races` is the real code."""

    def __init__(self, races_per_path: dict[str, list[dict]]) -> None:
        self._races = races_per_path
        self.paths: list[str] = []

    def get(self, path: str, **params) -> dict:
        self.paths.append(path)
        races = self._races.get(path, [])
        offset = params.get("offset", 0)
        limit = params.get("limit", PAGE_LIMIT)
        return {"total": str(len(races)), "RaceTable": {"Races": races[offset : offset + limit]}}


@dataclass
class PipelineRun:
    raw_dir: Path
    processed_dir: Path
    output_dir: Path
    project: ProjectConfig
    client: FixtureClient
    stdout: dict[str, str]
    repo_before: dict[str, tuple[int, int]]
    repo_after: dict[str, tuple[int, int]]


def _snapshot(*locations: Path) -> dict[str, tuple[int, int]]:
    """Size and modification time of every file (or every file in a folder)."""
    files = {}
    for location in locations:
        if location.is_file():
            paths = [location]
        else:
            paths = sorted(location.rglob("*")) if location.exists() else []
        for path in paths:
            if path.is_file():
                stat = path.stat()
                files[str(path)] = (stat.st_size, stat.st_mtime_ns)
    return files


def _write_readme(path: Path) -> None:
    path.write_text(
        f"# Test\n\n{README_START}\n{README_PLACEHOLDER}\n{README_END}\n\n"
        f"{SCORE_START}\n{SCORE_PLACEHOLDER}\n{SCORE_END}\n",
        encoding="utf-8",
    )


def _redirects(raw_dir: Path, processed_dir: Path, output_dir: Path, client) -> dict:
    """The CLI calls these functions without paths; here they get the temporary folder.

    Inside `output_dir` the layout is that of the real `output/`: the CSVs in `backtests/`,
    the JSON files at the top (checked by `test_redirects_mirror_the_default_output_paths`).
    """
    backtests_dir = output_dir / "backtests"
    return {
        "fetch_seasons": partial(fetch_seasons, client=client),
        "write_feature_table": partial(
            write_feature_table, raw_dir=raw_dir, output_path=processed_dir / "features.parquet"
        ),
        "run_baseline_backtest": partial(
            run_baseline_backtest,
            data_dir=raw_dir,
            output_path=backtests_dir / "backtest_baselines.csv",
        ),
        "run_feature_backtest": partial(
            run_feature_backtest,
            data_dir=raw_dir,
            output_path=backtests_dir / "backtest_features.csv",
        ),
        "run_model_backtest": partial(
            run_model_backtest,
            data_dir=raw_dir,
            output_path=backtests_dir / "backtest_models.csv",
            summary_path=backtests_dir / "model_comparison.csv",
        ),
        "run_odds_backtest": partial(
            run_odds_backtest,
            data_dir=raw_dir,
            output_path=backtests_dir / "backtest_odds.csv",
            summary_path=backtests_dir / "odds_comparison.csv",
            reliability_path=backtests_dir / "odds_reliability.csv",
        ),
        "write_comparison_json": partial(
            write_comparison_json, output_path=output_dir / "model_comparison.json"
        ),
        "load_all_results": partial(load_all_results, raw_dir=raw_dir),
        "write_elo_ratings": partial(
            write_elo_ratings, output_path=output_dir / "elo_ratings.json"
        ),
        "train_final_model": partial(
            train_final_model,
            data_dir=raw_dir,
            model_dir=output_dir / "models",
            importance_path=backtests_dir / "model_feature_importance.csv",
        ),
        "predict_race": partial(predict_race, data_dir=raw_dir, client=client),
        "write_prediction": partial(write_prediction, output_dir=output_dir / "predictions"),
        "evaluate_predictions": partial(
            evaluate_predictions, predictions_dir=output_dir / "predictions", data_dir=raw_dir
        ),
        "write_prediction_history": partial(
            write_prediction_history, output_path=output_dir / "prediction_history.json"
        ),
        "update_readme": partial(
            update_readme,
            readme_path=output_dir.parent / "README.md",
            predictions_dir=output_dir / "predictions",
            history_path=output_dir / "prediction_history.json",
        ),
    }


def _redirected_output_paths() -> list[tuple[str, str]]:
    """The (function, keyword) pairs that `_redirects` points into the output folder."""
    output_dir = Path("output")
    redirects = _redirects(Path("raw"), Path("processed"), output_dir, client=None)
    return [
        (name, keyword)
        for name, redirect in redirects.items()
        for keyword, path in redirect.keywords.items()
        if isinstance(path, Path) and path.is_relative_to(output_dir)
    ]


@pytest.mark.parametrize(("name", "keyword"), _redirected_output_paths())
def test_redirects_mirror_the_default_output_paths(name, keyword, tmp_path):
    output_dir = tmp_path / "output"
    redirect = _redirects(tmp_path / "raw", tmp_path / "processed", output_dir, client=None)[name]
    default = inspect.signature(redirect.func).parameters[keyword].default

    # Inside the output folder the test layout is the real one: only the root differs.
    assert redirect.keywords[keyword].relative_to(output_dir) == default.relative_to(OUTPUT_DIR)


@pytest.fixture(scope="module")
def pipeline(tmp_path_factory) -> PipelineRun:
    root = tmp_path_factory.mktemp("project")
    raw_dir = root / "data" / "raw"
    processed_dir = root / "data" / "processed"
    output_dir = root / "output"
    config_path = root / "config.yaml"
    config_path.write_text(yaml.safe_dump(CONFIG), encoding="utf-8")
    _write_readme(root / "README.md")
    client = FixtureClient(json.loads(FIXTURE.read_text(encoding="utf-8")))
    redirects = _redirects(raw_dir, processed_dir, output_dir, client)
    repo_before = _snapshot(*REPO_PATHS)
    stdout = {}
    with pytest.MonkeyPatch.context() as monkeypatch:
        monkeypatch.setattr(fetch_module, "RAW_DIR", raw_dir)
        for name, function in redirects.items():
            monkeypatch.setattr(cli, name, function)
        runner = CliRunner()
        for args in COMMANDS:
            result = runner.invoke(cli.app, ["--config", str(config_path), *args])
            assert result.exit_code == 0, (
                f"`f1 {' '.join(args)}` failed:\n{result.output}\n{result.exception!r}"
            )
            stdout[" ".join(args)] = result.stdout

    return PipelineRun(
        raw_dir=raw_dir,
        processed_dir=processed_dir,
        output_dir=output_dir,
        project=load_config(config_path),
        client=client,
        stdout=stdout,
        repo_before=repo_before,
        repo_after=_snapshot(*REPO_PATHS),
    )


def test_pipeline_leaves_repository_data_and_output_untouched(pipeline):
    assert pipeline.repo_after == pipeline.repo_before


def test_fetch_stores_raw_results_with_special_cases_untouched(pipeline):
    assert sorted(path.name for path in pipeline.raw_dir.iterdir()) == [
        "results_2023.parquet",
        "results_2024.parquet",
    ]
    raw = pd.concat(map(pd.read_parquet, sorted(pipeline.raw_dir.iterdir())), ignore_index=True)
    rows = raw.set_index(["season", "round", "driver_id"])

    # Only races that have been run: the qualifying of 2024-2 yields no rows yet.
    assert sorted(set(zip(raw["season"], raw["round"], strict=True))) == [
        (2023, 1),
        (2023, 2),
        (2024, 1),
    ]
    assert len(raw) == 18
    # Pit-lane start: grid 0 stays, the qualifying position is stored separately.
    assert rows.loc[(2023, 1, "fay"), "grid"] == 0
    assert rows.loc[(2023, 1, "fay"), "quali_position"] == 6
    assert pd.isna(rows.loc[(2023, 2, "dex"), "quali_position"])
    # Qualifying times in seconds, only for the sessions reached; an empty time stays empty.
    assert rows.loc[(2023, 1, "ada"), ["q1_seconds", "q2_seconds", "q3_seconds"]].tolist() == [
        90.25,
        89.7,
        89.15,
    ]
    assert rows.loc[(2023, 1, "fay"), ["q2_seconds", "q3_seconds"]].isna().all()
    assert rows.loc[(2024, 1, "fay"), ["q1_seconds", "q2_seconds", "q3_seconds"]].isna().all()
    assert rows.loc[(2023, 1, "dex"), ["position_text", "status"]].tolist() == ["R", "Engine"]
    # Both status vocabularies stay as the API delivers them.
    assert set(raw.loc[raw["season"] == 2023, "status"]) == {"Finished", "+1 Lap", "Engine"}
    assert set(raw.loc[raw["season"] == 2024, "status"]) == {"Finished", "Lapped", "Retired"}
    assert rows.loc[(2023, 2, "ben"), "sprint_points"] == 8.0
    assert (rows.drop(index=(2023, 2))["sprint_points"] == 0.0).all()


def test_features_use_qualifying_position_and_earlier_races(pipeline):
    features = pd.read_parquet(pipeline.processed_dir / "features.parquet")
    rows = features.set_index(["season", "round", "driver_id"])

    assert len(features) == 18
    assert set(feature_columns(pipeline.project.features)) <= set(features.columns)
    # Start position from qualifying (P6), not the final grid (pit lane, 0).
    assert rows.loc[(2023, 1, "fay"), "start_position"] == 6.0
    # Without qualifying: at the back of the field of six, with a flag.
    assert rows.loc[(2023, 2, "dex"), ["start_position", "start_quali_missing"]].tolist() == [6, 1]
    # Gap to the pole sitter in the last session both drove: ben (out in Q2) against ada's Q2.
    assert rows.loc[(2023, 1, "ada"), "quali_gap_pct"] == 0.0
    assert rows.loc[(2023, 1, "ben"), "quali_gap_pct"] == pytest.approx(100 * (90.1 / 89.7 - 1))
    # Without a time (fay) or without qualifying at all (dex): the cap.
    assert rows.loc[(2024, 1, "fay"), "quali_gap_pct"] == 7.0
    assert rows.loc[(2023, 2, "dex"), "quali_gap_pct"] == 7.0
    # Circuit history across the season boundary: alpha_ring has raced here once before.
    assert rows.loc[(2023, 1, "ada"), "circuit_prior_races"] == 0
    assert rows.loc[(2024, 1, "ada"), "circuit_prior_races"] == 1


def test_backtests_score_every_model_on_the_same_races(pipeline):
    backtests_dir = pipeline.output_dir / "backtests"
    for name in ("backtest_baselines.csv", "backtest_features.csv", "backtest_models.csv"):
        results = pd.read_csv(backtests_dir / name)
        for model, rows in results.groupby("model"):
            races = list(zip(rows["season"], rows["round"], strict=True))
            assert races == TEST_RACES, f"{name}: {model}"

    tuned = {spec.name for spec in pipeline.project.model.tuned.values()}
    expected_models = {"qualifying_position", "championship_points", "elo", *tuned}
    models = pd.read_csv(backtests_dir / "backtest_models.csv")
    assert set(models["model"]) == expected_models

    comparison = strict_json(pipeline.output_dir / "model_comparison.json")
    assert comparison["final_model"] == pipeline.project.final_spec.name
    # All test races are after 2021: no validation period, but holdout and all.
    assert set(comparison["periods"]) == {"holdout", "all"}
    assert {row["model"] for row in comparison["periods"]["all"]} == expected_models


def test_backtest_scores_the_odds_on_the_same_races_and_adds_them_to_the_json(pipeline):
    backtests_dir = pipeline.output_dir / "backtests"
    model = pipeline.project.final_spec.name
    per_race = pd.read_csv(backtests_dir / "backtest_odds.csv")

    assert set(per_race["forecast"]) == {model, REFERENCE}
    for forecast, rows in per_race.groupby("forecast"):
        races = list(zip(rows["season"], rows["round"], strict=True))
        assert races == TEST_RACES, forecast
    summary = pd.read_csv(backtests_dir / "odds_comparison.csv")
    assert set(summary["period"]) == {"holdout", "all"}
    reliability = pd.read_csv(backtests_dir / "odds_reliability.csv")
    assert set(reliability["forecast"]) == {model, REFERENCE}

    odds = strict_json(pipeline.output_dir / "model_comparison.json")["odds"]
    assert odds["model"] == model
    assert odds["reference"] == REFERENCE
    assert (odds["temperature"], odds["retirement"]) == (1.0, "recent")
    assert set(odds["periods"]) == {"holdout", "all"}
    forecasts = odds["periods"]["all"]["forecasts"]
    assert [row["forecast"] for row in forecasts] == [model, REFERENCE]
    assert forecasts[0]["races"] == len(TEST_RACES)
    assert len(odds["periods"]["all"]["reliability"]) == 2 * 3 * 12


def test_train_writes_model_metadata_and_feature_importance(pipeline):
    spec = pipeline.project.final_spec
    model_dir = pipeline.output_dir / "models"

    assert sorted(path.name for path in model_dir.iterdir()) == [
        f"{spec.name}.joblib",
        f"{spec.name}.json",
    ]
    metadata = strict_json(model_dir / f"{spec.name}.json")
    assert metadata["training"]["races"] == 3
    assert metadata["training"]["rows"] == 18
    importance = pd.read_csv(pipeline.output_dir / "backtests" / "model_feature_importance.csv")
    assert set(importance["model"]) == {spec.name}
    assert importance["feature"].tolist() == metadata["feature_columns"]


def test_predict_writes_contract_json_for_a_past_and_an_upcoming_race(pipeline):
    predictions_dir = pipeline.output_dir / "predictions"
    assert sorted(path.name for path in predictions_dir.iterdir()) == [
        "2024-01.json",
        "2024-02.json",
        "latest.json",
    ]
    past = strict_json(predictions_dir / "2024-01.json")
    upcoming = strict_json(predictions_dir / "2024-02.json")

    for payload in (past, upcoming):
        assert set(payload) == CONTRACT_KEYS
        assert payload["model"]["name"] == pipeline.project.final_spec.name
        ranks = [row["predicted_position"] for row in payload["predictions"]]
        assert ranks == list(range(1, 7))
        assert payload["odds"] == {
            "temperature": 1.0,
            "retirement": "recent",
            "simulations": 20_000,
            "seed": 0,
        }
        rows = payload["predictions"]
        # Rounded to three decimals, so the sums hold within the rounding.
        assert sum(row["win_probability"] for row in rows) == pytest.approx(1.0, abs=0.01)
        assert sum(row["podium_probability"] for row in rows) == pytest.approx(3.0, abs=0.01)
        assert sum(row["top10_probability"] for row in rows) == pytest.approx(6.0, abs=0.01)
        assert all(0 <= row["not_classified_probability"] <= 1 for row in rows)

    # Retrospective: trained on the two races before it, not on the race itself.
    assert past["result_known"] is True
    assert past["model"]["training"]["last_race"] == {"season": 2023, "round": 2}
    assert past["model"]["training"]["races"] == 2
    # Upcoming race: participants from the live qualifying, including rookie gus without history.
    assert upcoming["result_known"] is False
    assert "2024/2/qualifying" in pipeline.client.paths
    assert upcoming["race"] == {
        "season": 2024,
        "round": 2,
        "race_name": "Bravo Grand Prix",
        "circuit_id": "bravo_park",
        "date": "2024-03-17",
    }
    drivers = {row["driver_id"] for row in upcoming["predictions"]}
    assert drivers == {"ada", "ben", "cora", "dex", "eli", "gus"}
    assert upcoming["model"]["training"]["races"] == 3

    assert strict_json(predictions_dir / "latest.json") == upcoming
    table = pipeline.stdout["predict --season 2024 --round 2"]
    assert table.splitlines()[0].startswith("Bravo Grand Prix 2024 (round 2)")
    assert "GUS" in table
    assert table.splitlines()[1].split()[-4:] == ["Win", "Podium", "Top", "10"]


def test_evaluate_skips_retrospective_and_unraced_predictions(pipeline):
    history = strict_json(pipeline.output_dir / "prediction_history.json")

    # 2024-1 was predicted retrospectively and 2024-2 has not been run yet: nothing to score, but
    # the file exists, so a website can always read something.
    assert history["races"] == []
    assert history["summary"] == []
    assert pipeline.stdout["evaluate"].startswith("No pre-race predictions")


def test_elo_writes_the_ratings_after_the_latest_race_that_has_been_run(pipeline):
    elo = strict_json(pipeline.output_dir / "elo_ratings.json")

    # 2024-2 was only qualified: the latest race with a result is 2024-1.
    assert (elo["after_race"]["season"], elo["after_race"]["round"]) == (2024, 1)
    assert elo["params"]["k_driver"] == pipeline.project.features.elo_k_driver
    drivers = elo["drivers"]
    assert [row["rank"] for row in drivers] == list(range(1, len(drivers) + 1))
    assert {row["driver_id"] for row in drivers} == set(
        pd.read_parquet(pipeline.raw_dir / "results_2024.parquet")["driver_id"]
    )
    assert [(entry["season"], entry["round"]) for entry in elo["history"]] == [(2024, 1)]
    assert pipeline.stdout["elo"].startswith(f"Elo ratings after {elo['after_race']['race_name']}")


def test_readme_shows_the_upcoming_race_not_the_retrospective_one(pipeline):
    text = (pipeline.output_dir.parent / "README.md").read_text(encoding="utf-8")

    assert "**Bravo Grand Prix 2024** (round 2" in text
    assert "round 1" not in text
    assert README_PLACEHOLDER not in text
    # The history has no scored race yet: the score block stays.
    assert SCORE_PLACEHOLDER in text


# --- A race weekend as the workflows run through it (docs/automation.md) ---


@dataclass
class WeekendRun:
    raw_dir: Path
    output_dir: Path
    client: FixtureClient
    stdout: dict[str, str]
    predictions: dict[str, dict[str, tuple[int, int]]]
    readme: dict[str, str]
    repo_before: dict[str, tuple[int, int]]
    repo_after: dict[str, tuple[int, int]]


@pytest.fixture(scope="module")
def weekend(tmp_path_factory) -> WeekendRun:
    """Friday through Monday around 2024-2 (qualifying Sat 15:00Z, race Sun 14:00Z).

    After every step the predictions folder and the README are captured, so the tests
    can check when something was written.
    """
    root = tmp_path_factory.mktemp("weekend")
    raw_dir = root / "data" / "raw"
    output_dir = root / "output"
    config_path = root / "config.yaml"
    config_path.write_text(yaml.safe_dump(CONFIG), encoding="utf-8")
    readme_path = root / "README.md"
    _write_readme(readme_path)
    data = copy.deepcopy(json.loads(FIXTURE.read_text(encoding="utf-8")))
    client = FixtureClient(data)
    redirects = _redirects(raw_dir, root / "data" / "processed", output_dir, client)
    repo_before = _snapshot(*REPO_PATHS)
    stdout, predictions, readme = {}, {}, {}
    with pytest.MonkeyPatch.context() as monkeypatch:
        monkeypatch.setattr(fetch_module, "RAW_DIR", raw_dir)
        for name, function in redirects.items():
            monkeypatch.setattr(cli, name, function)
        runner = CliRunner()

        def run(label: str, args: list[str], now: str | None = None) -> None:
            if now is not None:
                clock = datetime.fromisoformat(now)
                monkeypatch.setattr(
                    cli, "race_to_predict", partial(race_to_predict, now=clock, client=client)
                )
            result = runner.invoke(cli.app, ["--config", str(config_path), *args])
            assert result.exit_code == 0, (
                f"{label}: `f1 {' '.join(args)}` failed:\n{result.output}\n{result.exception!r}"
            )
            stdout[label] = result.stdout
            predictions[label] = _snapshot(output_dir / "predictions")
            readme[label] = readme_path.read_text(encoding="utf-8")

        def scheduled(label: str, now: str) -> None:
            """One run of predict.yml: `predict --next`, then `readme`."""
            run(label, ["predict", "--next"], now)
            run(f"{label}: readme", ["readme"])

        run("fetch", ["fetch"])
        scheduled("Friday", "2024-03-15T21:17:00+00:00")
        # Qualifying has started, but Jolpica has not processed the result yet.
        qualifying = data.pop("2024/2/qualifying")
        scheduled("during qualifying", "2024-03-16T15:17:00+00:00")
        data["2024/2/qualifying"] = qualifying
        scheduled("after qualifying", "2024-03-16T18:17:00+00:00")
        scheduled("later on Saturday", "2024-03-16T21:17:00+00:00")
        # The race has been run and Jolpica has processed the result. 2024 is a closed
        # season for `fetch` (before this year), so only `--force` fetches it again.
        data["2024/results"].append(data["_result_2024_2"])
        run("fetch after the race", ["fetch", "--force"])
        scheduled("Sunday evening", "2024-03-17T18:17:00+00:00")
        run("retrospective", ["predict", "--season", "2024", "--round", "2"])
        run("retrospective: readme", ["readme"])
        run("backtest baselines", ["backtest", "--suite", "baselines"])
        run("backtest features", ["backtest", "--suite", "features"])
        run("backtest", ["backtest"])
        run("elo", ["elo"])
        run("evaluate", ["evaluate"])
        # Like post-race.yml: after `evaluate`, `readme` updates the score block.
        run("evaluate: readme", ["readme"])

    return WeekendRun(
        raw_dir=raw_dir,
        output_dir=output_dir,
        client=client,
        stdout=stdout,
        predictions=predictions,
        readme=readme,
        repo_before=repo_before,
        repo_after=_snapshot(*REPO_PATHS),
    )


def test_weekend_leaves_repository_data_and_output_untouched(weekend):
    assert weekend.repo_after == weekend.repo_before


def test_predict_next_waits_for_qualifying_and_writes_once(weekend):
    # Before qualifying and as long as Jolpica has no result for it: nothing to predict.
    assert weekend.predictions["Friday"] == {}
    assert weekend.predictions["during qualifying"] == {}
    assert weekend.stdout["Friday"] == ""
    assert weekend.stdout["during qualifying"] == ""
    assert "2024" in weekend.client.paths  # the calendar

    after_qualifying = weekend.predictions["after qualifying"]
    assert sorted(Path(path).name for path in after_qualifying) == ["2024-02.json", "latest.json"]
    saved = strict_json(weekend.output_dir / "predictions" / "2024-02.json")
    assert saved["result_known"] is False
    assert saved["model"]["training"]["last_race"] == {"season": 2024, "round": 1}
    # A later run with the same qualifying rewrites nothing (no empty commit).
    assert weekend.predictions["later on Saturday"] == after_qualifying


def test_readme_shows_the_top_three_of_the_pre_race_prediction_once(weekend):
    # As long as there is no prediction, the README stays as it was.
    assert README_PLACEHOLDER in weekend.readme["Friday: readme"]
    assert weekend.readme["during qualifying: readme"] == weekend.readme["Friday"]

    shown = weekend.readme["after qualifying: readme"]
    saved = strict_json(weekend.output_dir / "predictions" / "2024-02.json")
    assert README_PLACEHOLDER not in shown
    assert "**Bravo Grand Prix 2024** (round 2, race on 2024-03-17)" in shown
    assert "[Full prediction](output/predictions/2024-02.json)" in shown
    # The race has not been scored yet: no result to show.
    assert "| Pos | Driver | Team | Qualifying | Win chance |\n|---:|---|---|---:|---:|\n" in shown
    assert "Result" not in shown
    assert saved["odds"]["retirement"] == "recent"
    assert all("win_probability" in row for row in saved["predictions"])
    top = sorted(saved["predictions"], key=lambda row: row["predicted_position"])[:3]
    rows = [line for line in shown.splitlines() if line.startswith("| ") and "Pos" not in line]
    assert [row.split(" | ")[1] for row in rows] == [
        row["driver_code"] for row in saved["predictions"][:3]
    ]
    assert [row.split(" | ")[-1].rstrip(" |") for row in rows] == [
        format_percent(row["win_probability"]) for row in top
    ]
    # Later runs, also after the race and after a retrospective prediction: nothing changes.
    later = [
        "later on Saturday: readme",
        "Sunday evening: readme",
        "retrospective: readme",
        "evaluate",
    ]
    for label in later:
        assert weekend.readme[label] == shown, label


def test_after_the_race_the_pre_race_prediction_is_kept(weekend):
    before_race = weekend.predictions["later on Saturday"]

    # On Sunday evening the next race is round 3; that qualifying only comes on Saturday.
    assert weekend.predictions["Sunday evening"] == before_race
    assert weekend.stdout["Sunday evening"] == ""
    # A retrospective prediction of the same race does not replace the pre-race one.
    assert weekend.predictions["retrospective"] == before_race
    assert "Retrospective" in weekend.stdout["retrospective"]
    assert weekend.predictions["evaluate"] == before_race


def test_evaluate_scores_the_pre_race_prediction_against_the_result(weekend):
    history = strict_json(weekend.output_dir / "prediction_history.json")
    saved = strict_json(weekend.output_dir / "predictions" / "2024-02.json")

    assert [entry["race"]["round"] for entry in history["races"]] == [2]
    entry = history["races"][0]
    assert entry["prediction_generated_at"] == saved["generated_at"]
    assert entry["model"] == saved["model"]["name"]
    # dex qualified but did not start, reserve hal drove without qualifying.
    assert entry["not_in_result"] == ["dex"]
    assert entry["not_in_prediction"] == ["hal"]
    assert entry["drivers_scored"] == 5
    # Qualifying ada, gus, cora, ben, eli against the result gus, ada, cora, ben, eli.
    reference = entry["scores"]["qualifying_position"]
    assert reference["mae_positions"] == pytest.approx(0.4)
    assert reference["spearman"] == pytest.approx(0.9)
    assert (reference["winner_hit"], reference["podium_overlap"]) == (0, 3)
    assert {row["model"] for row in history["summary"]} == {"prediction", "qualifying_position"}
    # Position score: eli retired ("R") and does not count; qualifying ada, gus, cora, ben against
    # gus, ada, cora, ben -> MAE 0.5 against MAE_random 1.25 at k = 4.
    assert entry["not_classified"] == ["eli"]
    assert reference["position_score"] == pytest.approx(60.0)
    stdout = weekend.stdout["evaluate"]
    assert stdout.startswith("Pre-race predictions against the result (1 race)")
    assert "Average: position score" in stdout
    assert "Not classified, does not count: ELI (R)" in stdout
    # The backtests count the new race, as in the workflow after the race.
    models = pd.read_csv(weekend.output_dir / "backtests" / "backtest_models.csv")
    assert (2024, 2) in set(zip(models["season"], models["round"], strict=True))
    assert models["position_score"].notna().all()


def test_elo_ratings_follow_the_race_that_came_in(weekend):
    elo = strict_json(weekend.output_dir / "elo_ratings.json")

    # The workflow runs `f1 elo` after the backtests: the new race 2024-2 is in the ratings.
    assert (elo["after_race"]["season"], elo["after_race"]["round"]) == (2024, 2)
    assert [entry["round"] for entry in elo["history"]] == [1, 2]
    # gus won the race.
    drivers = {row["driver_id"]: row for row in elo["drivers"]}
    assert drivers["gus"]["change"] > 0
    # `races` counts the classified results of all seasons: eli retired ("R") in 2024-2.
    raw = pd.concat(pd.read_parquet(path) for path in weekend.raw_dir.glob("results_*.parquet"))
    classified = raw[raw["position_text"].str.fullmatch(r"\d+")].groupby("driver_id").size()
    assert {row["driver_id"]: row["races"] for row in elo["drivers"]} == {
        driver: int(classified.get(driver, 0)) for driver in drivers
    }
    assert drivers["eli"]["races"] < len(raw[raw["driver_id"] == "eli"])
    assert weekend.stdout["elo"].startswith("Elo ratings after Bravo Grand Prix 2024")


def _without_last_column(line: str) -> str:
    """A Markdown table line without its last cell."""
    cells = line.strip("|").split("|")
    return "|" + "|".join(cells[:-1]) + "|"


def test_after_evaluate_the_readme_shows_the_score_of_the_race(weekend):
    history = strict_json(weekend.output_dir / "prediction_history.json")
    model_score = history["races"][0]["scores"]["prediction"]["position_score"]
    before = weekend.readme["evaluate"]
    after = weekend.readme["evaluate: readme"]

    # Until `evaluate` there was no scored race. The prediction block only gets the Result
    # column: without its last cell the table is the one from before.
    assert SCORE_PLACEHOLDER in before
    head_before = before.split(SCORE_START)[0].splitlines()
    head_after = after.split(SCORE_START)[0].splitlines()
    assert [
        _without_last_column(line) if line.startswith("|") else line for line in head_after
    ] == head_before
    assert head_after != head_before
    block = after[after.index(SCORE_START) : after.index(SCORE_END)]
    assert SCORE_PLACEHOLDER not in block
    assert (
        f"| Previous race: Bravo Grand Prix 2024 (round 2) | {round(model_score)} | 60 |" in block
    )
    assert f"| Average (1 race) | {round(model_score)} | 60 |" in block
    assert "[All scores per race](output/prediction_history.json)" in block


def test_after_evaluate_the_readme_shows_the_result_of_the_predicted_top_three(weekend):
    history = strict_json(weekend.output_dir / "prediction_history.json")
    saved = strict_json(weekend.output_dir / "predictions" / "2024-02.json")
    after = weekend.readme["evaluate: readme"]

    # The official result of the drivers in both lists. gus, ada, cora and ben finished 1st to
    # 4th and eli retired ("R"). dex qualified but did not start and is not in the result.
    official = {row["driver_id"]: row["position_text"] for row in history["races"][0]["drivers"]}
    assert official == {"gus": "1", "ada": "2", "cora": "3", "ben": "4", "eli": "R"}

    def result(driver_id: str) -> str:
        if driver_id not in official:
            return "-"
        return "DNF" if official[driver_id] == "R" else f"P{official[driver_id]}"

    # The order is the model's; the labels follow from the official result.
    top = sorted(saved["predictions"], key=lambda row: row["predicted_position"])[:3]
    block = after[after.index(README_START) : after.index(README_END)]
    assert [line for line in block.splitlines() if line.startswith("|")] == [
        "| Pos | Driver | Team | Qualifying | Win chance | Result |",
        "|---:|---|---|---:|---:|---:|",
        *(
            f"| {row['predicted_position']} | {row['driver_code']} | {row['constructor_id']} "
            f"| P{row['quali_position']} | {format_percent(row['win_probability'])} "
            f"| {result(row['driver_id'])} |"
            for row in top
        ),
    ]
