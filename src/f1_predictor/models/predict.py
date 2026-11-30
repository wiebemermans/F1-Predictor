"""Predict one race after qualifying and write the prediction as JSON.

The final model from the configuration is retrained for every prediction on all races before
the requested race. The prediction is therefore identical to that race in the walk-forward
backtest, also for a race that has already been run, and no separately saved model is needed.
Which race can be predicted now (`f1 predict --next`) is decided by `data/calendar.py`. The
JSON format is described in `docs/usage.md`.
"""

from __future__ import annotations

import logging
import re
from collections.abc import Mapping
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from f1_predictor.config import ProjectConfig
from f1_predictor.data.fetch import fetch_race_entry
from f1_predictor.data.jolpica import JolpicaClient
from f1_predictor.data.load import load_all_results
from f1_predictor.features.build import build_features
from f1_predictor.output import json_ready, read_json, write_atomic, write_json_if_changed
from f1_predictor.paths import PREDICTIONS_DIR, RAW_DIR
from f1_predictor.runinfo import run_metadata, utc_now

from .train import effective_params, training_range

log = logging.getLogger(__name__)

SCHEMA_VERSION = 1
PREDICTION_MOMENT = (
    "after qualifying, before the race (quali_position, without later grid penalties)"
)
# Labels of the race itself. They are erased before the features are built: for a race that is
# still to come they do not exist, for a race already run they must not count.
NUMERIC_LABELS = ("grid", "finish_position", "points", "laps", "sprint_points")
TEXT_LABELS = ("position_text", "status")
PREDICTION_COLUMNS = ["driver_id", "driver_code", "constructor_id", "quali_position"]
LATEST_NAME = "latest.json"
_PREDICTION_FILE = re.compile(r"(\d{4})-(\d{2,})\.json")


class PredictionError(ValueError):
    """This race cannot (yet) be predicted with the local data."""


def _races_before(
    history: pd.DataFrame, season: int, round_number: int, min_train_races: int
) -> pd.DataFrame:
    """The rows of all races before the requested race; a clear error if data is missing."""
    last_season = int(history["season"].max())
    if season > last_season + 1:
        raise PredictionError(
            f"The local data runs up to season {last_season}, too early for {season}; "
            "run `f1 fetch` first"
        )
    rounds = set(history.loc[history["season"] == season, "round"])
    missing = [number for number in range(1, round_number) if number not in rounds]
    if missing:
        raise PredictionError(
            f"Round(s) {missing} of {season} are missing from the local data; run `f1 fetch` first"
        )
    is_earlier = (history["season"] < season) | (
        (history["season"] == season) & (history["round"] < round_number)
    )
    earlier = history.loc[is_earlier]
    races = len(earlier[["season", "round"]].drop_duplicates())
    needed = max(min_train_races, 1)
    if races < needed:
        raise PredictionError(
            f"Too few earlier races to train on: {races}, at least {needed} needed"
        )
    return earlier


def _without_labels(rows: pd.DataFrame) -> pd.DataFrame:
    rows = rows.copy()
    for column in NUMERIC_LABELS:
        rows[column] = np.nan
    for column in TEXT_LABELS:
        rows[column] = None
    return rows


def predict_race(
    season: int,
    round_number: int,
    project: ProjectConfig,
    data_dir: Path = RAW_DIR,
    client: JolpicaClient | None = None,
) -> dict[str, Any]:
    """Predict the finishing order of one race and return the JSON structure.

    If the race is already in the local data (`result_known`), its labels are erased and only
    the history before it counts: a retrospective prediction. Otherwise participants, teams and
    qualifying positions come live from Jolpica; before qualifying that does not work.
    """
    history = load_all_results(data_dir)
    earlier = _races_before(history, season, round_number, project.backtest.min_train_races)
    is_target = (history["season"] == season) & (history["round"] == round_number)
    result_known = bool(is_target.any())
    if result_known:
        log.warning(
            "%d round %d has already been run: retrospective prediction with earlier races only",
            season,
            round_number,
        )
        target = history.loc[is_target]
    else:
        target = fetch_race_entry(season, round_number, client)

    combined = pd.concat([earlier, _without_labels(target)], ignore_index=True)
    table = build_features(combined, project.features)
    is_race = (table["season"] == season) & (table["round"] == round_number)
    # The same order as a fold in `run_backtest`.
    train = table.loc[~is_race].sort_values(["season", "round"], kind="stable")
    race = table.loc[is_race]

    spec = project.final_spec
    predictor = spec.predictor(project.features).fit(train)
    ordered = race.assign(predicted_position=predictor.predict(race)).sort_values(
        "predicted_position"
    )
    first = race.iloc[0]
    payload = {
        "schema_version": SCHEMA_VERSION,
        "generated_at": utc_now(),
        "race": {
            "season": season,
            "round": round_number,
            "race_name": first["race_name"],
            "circuit_id": first["circuit_id"],
            "date": pd.Timestamp(first["date"]).date(),
        },
        "result_known": result_known,
        "prediction_moment": PREDICTION_MOMENT,
        "model": {
            "name": spec.name,
            "family": spec.family,
            "feature_set": spec.feature_set,
            "params": effective_params(spec, predictor),
            "training": training_range(train),
        },
        "predictions": ordered[["predicted_position", *PREDICTION_COLUMNS]].to_dict(
            orient="records"
        ),
        "run": run_metadata(project),
    }
    return json_ready(payload)


def prediction_path(season: int, round_number: int, output_dir: Path = PREDICTIONS_DIR) -> Path:
    return output_dir / f"{season}-{round_number:02d}.json"


def write_prediction(payload: Mapping[str, Any], output_dir: Path = PREDICTIONS_DIR) -> Path:
    """Write the prediction to `{season}-{round}.json` and update `latest.json`.

    The file is only rewritten if the content changes (`generated_at` and `run` do not count),
    so a scheduled run without news makes no commit. A pre-race prediction
    (`result_known: false`) is never replaced by a retrospective one: only the former is a real
    pre-race prediction, and `f1 evaluate` scores exactly that.
    """
    race = payload["race"]
    path = prediction_path(race["season"], race["round"], output_dir)
    existing = read_json(path)
    if payload["result_known"] and existing is not None and existing.get("result_known") is False:
        log.warning(
            "%s contains the pre-race prediction; it stays and the retrospective prediction is "
            "not saved",
            path,
        )
    elif write_json_if_changed(path, payload):
        log.info("Prediction saved: %s", path)
    else:
        log.info("Prediction unchanged, not rewritten: %s", path)
    _update_latest(output_dir)
    return path


def saved_predictions(output_dir: Path = PREDICTIONS_DIR) -> list[tuple[tuple[int, int], Path]]:
    """All saved predictions as ((season, round), path), chronologically."""
    saved = []
    for path in output_dir.glob("*.json"):
        match = _PREDICTION_FILE.fullmatch(path.name)
        if match:
            saved.append(((int(match[1]), int(match[2])), path))
    return sorted(saved)


def _update_latest(output_dir: Path) -> None:
    """`latest.json` follows the chronologically latest predicted race.

    Not the most recently written file: a test on an old race must not replace the prediction
    for the upcoming race. An unchanged copy is not written again.
    """
    saved = saved_predictions(output_dir)
    if not saved:
        return
    _, latest = saved[-1]
    text = latest.read_text(encoding="utf-8")
    latest_path = output_dir / LATEST_NAME
    if latest_path.exists() and latest_path.read_text(encoding="utf-8") == text:
        return
    write_atomic(latest_path, lambda temporary: temporary.write_text(text, encoding="utf-8"))


def format_prediction(payload: Mapping[str, Any]) -> str:
    """Readable table of a prediction for the terminal."""
    race = payload["race"]
    lines = [
        f"{race['race_name']} {race['season']} (round {race['round']}), "
        f"model {payload['model']['name']}",
        f"{'Pos':>3}  {'Driver':<8} {'Team':<16} {'Qual.':>5}",
    ]
    for row in payload["predictions"]:
        quali = "-" if row["quali_position"] is None else str(row["quali_position"])
        driver = row["driver_code"] or row["driver_id"]
        lines.append(
            f"{row['predicted_position']:>3}  {driver:<8} {row['constructor_id']:<16} {quali:>5}"
        )
    if payload["result_known"]:
        lines.append("Retrospective: this race had already been run; only earlier races were used.")
    return "\n".join(lines)
