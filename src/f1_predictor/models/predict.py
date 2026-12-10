"""Predict one race after qualifying and write the prediction as JSON.

The final model from the configuration is retrained for every prediction on all races before
the requested race. The prediction is therefore identical to that race in the walk-forward
backtest, also for a race that has already been run, and no separately saved model is needed.
Which race can be predicted now (`f1 predict --next`) is decided by `data/calendar.py`. With an
`odds` section in the configuration the prediction also carries the Monte Carlo odds of the same
fitted model (`models/odds.py`). The JSON format is described in `docs/usage.md`.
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

from .odds import PROBABILITY_COLUMNS, SEED, SIMULATIONS, race_odds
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

    With `project.odds` every driver also gets `win_probability`, `podium_probability`,
    `top10_probability` and `not_classified_probability` (3 decimals), and the payload an `odds`
    block after `model` with the settings. They come from `race_odds` on the same fitted model
    and the same `train`, so they equal the odds of that race in the odds backtest. Without
    `project.odds` there are neither fields nor block.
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
    columns = ["predicted_position", *PREDICTION_COLUMNS]
    ordered = race.assign(predicted_position=predictor.predict(race))
    if project.odds is not None:
        odds = race_odds(predictor.score(race), train, race, project.odds).round(3)
        ordered = ordered.join(odds)
        columns += PROBABILITY_COLUMNS
    ordered = ordered.sort_values("predicted_position")
    first = race.iloc[0]
    payload: dict[str, Any] = {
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
    }
    if project.odds is not None:
        payload["odds"] = {
            "temperature": project.odds.temperature,
            "retirement": project.odds.retirement,
            "simulations": SIMULATIONS,
            "seed": SEED,
        }
    payload["predictions"] = ordered[columns].to_dict(orient="records")
    payload["run"] = run_metadata(project)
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


def format_percent(probability: float) -> str:
    """A probability as a whole percent, rounded half up; `<1%` below 0.5%, also for 0.

    The JSON stores the odds with 3 decimals, so a simulated chance below 0.05% is saved as 0:
    a shown `0%` could hide a real chance. The rounding works on whole thousandths, so 0.285
    shows as 29% although `0.285 * 100` is slightly below 28.5 in floating point.
    """
    if probability < 0.005:
        return "<1%"
    return f"{(round(probability * 1000) + 5) // 10}%"


def format_prediction(payload: Mapping[str, Any]) -> str:
    """Readable table of a prediction for the terminal.

    A prediction with odds also shows the chance of a win, a podium and the top 10.
    """
    race = payload["race"]
    rows = payload["predictions"]
    with_odds = bool(rows) and all("win_probability" in row for row in rows)
    header = f"{'Pos':>3}  {'Driver':<8} {'Team':<16} {'Qual.':>5}"
    if with_odds:
        header += f" {'Win':>5} {'Podium':>7} {'Top 10':>7}"
    lines = [
        f"{race['race_name']} {race['season']} (round {race['round']}), "
        f"model {payload['model']['name']}",
        header,
    ]
    for row in rows:
        quali = "-" if row["quali_position"] is None else str(row["quali_position"])
        driver = row["driver_code"] or row["driver_id"]
        line = f"{row['predicted_position']:>3}  {driver:<8} {row['constructor_id']:<16} {quali:>5}"
        if with_odds:
            line += "".join(
                f" {format_percent(row[column]):>{width}}"
                for column, width in (
                    ("win_probability", 5),
                    ("podium_probability", 7),
                    ("top10_probability", 7),
                )
            )
        lines.append(line)
    if payload["result_known"]:
        lines.append("Retrospective: this race had already been run; only earlier races were used.")
    return "\n".join(lines)
