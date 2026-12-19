"""Pre-race predictions against the real result (`f1 evaluate`).

The backtest scores every race afterwards. This history scores the predictions that were really
made and saved before the race (`output/predictions/`, `result_known: false`), as soon as their
result is in the local data. Retrospective predictions do not count: they are already in the
backtest. Besides the backtest metrics, every race gets a position score (classified finishers
only, see `metrics.position_score`) and, per driver, the rank and the difference within that
group. A prediction with odds also gets its odds scored per race (Brier score, winner log loss)
next to the `qualifying_lookup` reference forecast, so the live odds can be checked for
calibration. The JSON format is described in `docs/usage.md`.
"""

from __future__ import annotations

import logging
from collections.abc import Mapping
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from f1_predictor.data.load import load_all_results
from f1_predictor.models.baselines import QualifyingPositionBaseline
from f1_predictor.models.common import classified_mask
from f1_predictor.models.odds import PROBABILITY_COLUMNS
from f1_predictor.models.predict import saved_predictions
from f1_predictor.output import json_ready, read_json, write_json_if_changed
from f1_predictor.paths import HISTORY_PATH, PREDICTIONS_DIR, RAW_DIR
from f1_predictor.runinfo import utc_now

from .metrics import classified_ranks, score_race
from .model_selection import summarize_backtest
from .odds import (
    PROBABILITY,
    RACE_SCORE_COLUMNS,
    event_outcomes,
    odds_race_scores,
    qualifying_lookup_odds,
)
from .odds import REFERENCE as ODDS_REFERENCE

log = logging.getLogger(__name__)

HISTORY_SCHEMA_VERSION = 1
# Fixed label for the saved predictions, even if the final model ever changes: the summary then
# compares all pre-race predictions with the qualifying baseline.
PREDICTION_LABEL = "prediction"
REFERENCE = "qualifying_position"
DRIVER_COLUMNS = [
    "driver_id",
    "driver_code",
    "constructor_id",
    "quali_position",
    "predicted_position",
    "finish_position",
    "position_text",
    "status",
    "classified_predicted_rank",
    "classified_finish_rank",
    "classified_error",
]
# Copied after `DRIVER_COLUMNS` when the prediction has odds; older predictions have none.
ODDS_COLUMNS = PROBABILITY_COLUMNS


def score_prediction(
    prediction: Mapping[str, Any],
    race: pd.DataFrame,
    train: pd.DataFrame | None = None,
) -> dict[str, Any] | None:
    """Score one pre-race prediction against the result of that race.

    The field of the prediction (qualifying) and that of the result (including non-starters)
    can differ. Only drivers who are in both count; within that group the predicted and the
    official order are both renumbered to 1..k. The qualifying baseline gets the same drivers
    and the `quali_position` from the prediction, so exactly the information of the prediction
    moment. Without common drivers: `None`.

    Within that, the position score counts only the classified drivers. Their rank within that
    group is stored per driver in `classified_predicted_rank` and `classified_finish_rank`, with
    `classified_error` = result − predicted (positive: further back than predicted); for
    unclassified drivers those three are empty. A prediction with odds keeps the four
    probabilities per driver (`ODDS_COLUMNS`), so the odds can be set against the result.

    With odds and `train` (the results of the races before this one), the race also gets
    `odds_scores`: the odds of the prediction and the `qualifying_lookup` reference, each scored
    by `odds_race_scores`. The outcomes use the official `finish_position` of the result, not
    the renumbered 1..k of the order scores: renumbering would make someone else the winner if
    the real winner is missing from the prediction. In that case, or without earlier races in
    `train`, there are no `odds_scores`. The reference is fitted on `train` only and gets the
    scored drivers with the `quali_position` of the prediction, so it uses exactly the
    information of the prediction moment (nothing of this race's result).
    """
    predicted = pd.DataFrame(prediction["predictions"])
    result = race[["driver_id", "finish_position", "position_text", "status"]]
    not_in_result = sorted(set(predicted["driver_id"]) - set(result["driver_id"]))
    not_in_prediction = sorted(set(result["driver_id"]) - set(predicted["driver_id"]))
    merged = predicted.merge(result, on="driver_id", how="inner", validate="one_to_one")
    if merged.empty:
        log.warning("No driver is in both the prediction and the result")
        return None

    merged = merged.sort_values(["predicted_position", "driver_id"], kind="stable")
    merged = merged.reset_index(drop=True)
    predicted_rank = pd.Series(range(1, len(merged) + 1), index=merged.index)
    official = merged.sort_values(["finish_position", "driver_id"], kind="stable")
    official_rank = pd.Series(range(1, len(merged) + 1), index=official.index)
    scored = merged.assign(finish_position=official_rank.reindex(merged.index))
    scores = {
        PREDICTION_LABEL: score_race(scored, predicted_rank),
        REFERENCE: score_race(scored, QualifyingPositionBaseline().predict(scored)),
    }
    ranks = classified_ranks(scored, predicted_rank).reindex(merged.index).astype("Int64")
    drivers = merged.assign(
        classified_predicted_rank=ranks["predicted_rank"],
        classified_finish_rank=ranks["finish_rank"],
        classified_error=ranks["finish_rank"] - ranks["predicted_rank"],
    )
    with_odds = all(column in drivers for column in ODDS_COLUMNS)
    columns = [*DRIVER_COLUMNS, *(ODDS_COLUMNS if with_odds else [])]
    entry: dict[str, Any] = {
        "drivers_scored": len(merged),
        "not_in_result": not_in_result,
        "not_in_prediction": not_in_prediction,
        "not_classified": sorted(merged.loc[~classified_mask(scored), "driver_id"]),
        "scores": scores,
    }
    if with_odds and train is not None:
        odds_scores = _odds_scores(merged, train, prediction["race"])
        if odds_scores is not None:
            entry["odds_scores"] = odds_scores
    entry["drivers"] = drivers[columns].to_dict(orient="records")
    return entry


def _odds_scores(
    merged: pd.DataFrame, train: pd.DataFrame, race: Mapping[str, Any]
) -> dict[str, dict[str, float | int]] | None:
    """The odds of the prediction and the lookup reference, scored on the official positions.

    `merged` holds the scored drivers with the odds and the official `finish_position`. `None`
    if the winner is not among them or `train` is empty.
    """
    label = f"{race['season']} round {race['round']}"
    if not (merged["finish_position"] == 1).any():
        log.info("%s: the winner is not in the prediction, odds not scored", label)
        return None
    if train.empty:
        log.info("%s: no earlier races for the lookup reference, odds not scored", label)
        return None
    outcomes = event_outcomes(merged)
    probabilities = merged[list(PROBABILITY.values())].astype("float64")
    lookup = qualifying_lookup_odds(train, merged[["quali_position"]])
    return {
        PREDICTION_LABEL: odds_race_scores(probabilities, outcomes),
        ODDS_REFERENCE: odds_race_scores(lookup, outcomes),
    }


def evaluate_predictions(
    predictions_dir: Path = PREDICTIONS_DIR,
    data_dir: Path = RAW_DIR,
    *,
    run: Mapping[str, Any],
) -> dict[str, Any]:
    """The history of all pre-race predictions whose result is now known.

    Per race the model name and the time from the prediction file are kept: a later change of
    the configuration does not rewrite the history. The summary is `summarize_backtest` with the
    qualifying baseline as reference.

    A race whose prediction has odds also keeps `odds_scores` (see `score_prediction`). The
    `qualifying_lookup` reference of a race is fitted on the results strictly before that race
    in (season, round) order, so a prediction is never judged against a reference that has seen
    its own result. `odds_summary` averages these scores per forecast over the races that have
    them, with the paired difference in mean Brier against the reference and its standard error.
    """
    results = load_all_results(data_dir)
    races: list[dict[str, Any]] = []
    records: list[dict[str, Any]] = []
    for (season, round_number), path in saved_predictions(predictions_dir):
        prediction = read_json(path)
        if prediction is None:
            continue
        if prediction.get("result_known") is not False:
            log.debug("%s is retrospective and does not count", path.name)
            continue
        race = results.loc[(results["season"] == season) & (results["round"] == round_number)]
        if race.empty:
            log.info("%d round %d: no result in the local data yet", season, round_number)
            continue
        earlier = (results["season"] < season) | (
            (results["season"] == season) & (results["round"] < round_number)
        )
        scored = score_prediction(prediction, race, results.loc[earlier])
        if scored is None:
            continue
        races.append(
            {
                "race": prediction["race"],
                "prediction_generated_at": prediction.get("generated_at"),
                "model": prediction["model"]["name"],
                **scored,
            }
        )
        for label, scores in scored["scores"].items():
            records.append({"model": label, "season": season, "round": round_number, **scores})

    summary = (
        summarize_backtest(pd.DataFrame(records), reference=REFERENCE).to_dict(orient="records")
        if records
        else []
    )
    return json_ready(
        {
            "schema_version": HISTORY_SCHEMA_VERSION,
            "generated_at": utc_now(),
            "reference": REFERENCE,
            "summary": summary,
            "odds_summary": summarize_odds_history(races),
            "races": races,
            "run": dict(run),
        }
    )


def summarize_odds_history(races: list[Mapping[str, Any]]) -> list[dict[str, Any]]:
    """Mean odds scores per forecast over the races that have `odds_scores`.

    The prediction comes first, then the `qualifying_lookup` reference. Next to the means of
    `RACE_SCORE_COLUMNS` each record has `delta_brier_mean`, the mean over the races of the
    forecast's `brier_mean` minus the reference's (0 for the reference), and its standard error
    `std(ddof=1) / sqrt(races)` (`None` with one race). Empty without such races.
    """
    scored = [entry["odds_scores"] for entry in races if "odds_scores" in entry]
    if not scored:
        return []
    reference_brier = np.array([item[ODDS_REFERENCE]["brier_mean"] for item in scored])
    summary = []
    for forecast in (PREDICTION_LABEL, ODDS_REFERENCE):
        frame = pd.DataFrame([item[forecast] for item in scored])
        delta = frame["brier_mean"].to_numpy(dtype="float64") - reference_brier
        summary.append(
            {
                "forecast": forecast,
                "races": len(scored),
                **{column: float(frame[column].mean()) for column in RACE_SCORE_COLUMNS},
                "delta_brier_mean": float(delta.mean()),
                "delta_brier_mean_se": (
                    float(delta.std(ddof=1) / np.sqrt(len(delta))) if len(delta) > 1 else None
                ),
            }
        )
    return summary


def write_prediction_history(payload: Mapping[str, Any], output_path: Path = HISTORY_PATH) -> Path:
    """Write the history, also without races; only on a substantive change."""
    if write_json_if_changed(output_path, payload):
        log.info("History saved: %s", output_path)
    else:
        log.info("History unchanged, not rewritten: %s", output_path)
    return output_path


def format_position_score(value: float | None) -> str:
    """Position score rounded to an integer, or "-" without a score."""
    return "-" if value is None else str(round(value))


def _race_label(race: Mapping[str, Any]) -> str:
    return f"{race['season']} R{race['round']} {race['race_name']}"


def _races_label(count: int, noun: str = "race") -> str:
    return f"{count} {noun}" if count == 1 else f"{count} {noun}s"


def average_position_score(races: list[Mapping[str, Any]], label: str) -> tuple[float | None, int]:
    """Average position score of `label` over the races with a score, and their number.

    Races without a score (fewer than two classified drivers, or a history from before the
    position score) do not count.
    """
    scores = [
        value
        for entry in races
        if (value := entry["scores"][label].get("position_score")) is not None
    ]
    return (sum(scores) / len(scores) if scores else None), len(scores)


def format_history(payload: Mapping[str, Any]) -> str:
    """Readable table of the history for the terminal."""
    races = payload["races"]
    if not races:
        return "No pre-race predictions with a known result yet."
    lines = [
        f"Pre-race predictions against the result ({_races_label(len(races))})",
        f"{'Race':<34} {'MAE':>5} {'Qual.':>6} {'Score':>6} {'Qual.':>6} {'Winner':>8} "
        f"{'Podium':>7}",
    ]
    for entry in races:
        model = entry["scores"][PREDICTION_LABEL]
        reference = entry["scores"][REFERENCE]
        name = _race_label(entry["race"])
        winner = "hit" if model["winner_hit"] else "miss"
        lines.append(
            f"{name[:34]:<34} {model['mae_positions']:>5.2f} {reference['mae_positions']:>6.2f} "
            f"{format_position_score(model.get('position_score')):>6} "
            f"{format_position_score(reference.get('position_score')):>6} "
            f"{winner:>8} {model['podium_overlap']:>5}/3"
        )
    rows = {row["model"]: row for row in payload["summary"]}
    model, reference = rows[PREDICTION_LABEL], rows[REFERENCE]
    lines.append(
        f"Average: MAE {model['mae_positions']:.2f} against {reference['mae_positions']:.2f} "
        f"for the qualifying order (ΔMAE {model['delta_mae']:+.2f})"
    )
    model_score, count = average_position_score(races, PREDICTION_LABEL)
    reference_score, _ = average_position_score(races, REFERENCE)
    lines.append(
        f"Average: position score {format_position_score(model_score)} against "
        f"{format_position_score(reference_score)} for the qualifying order "
        f"({_races_label(count)} with a score)"
    )
    odds = {row["forecast"]: row for row in payload.get("odds_summary") or []}
    if odds:
        live, lookup = odds[PREDICTION_LABEL], odds[ODDS_REFERENCE]
        lines.append(
            f"Odds over {_races_label(live['races'])}: mean Brier {live['brier_mean']:.4f} "
            f"({ODDS_REFERENCE} {lookup['brier_mean']:.4f}), winner log loss "
            f"{live['log_loss_win']:.2f} ({lookup['log_loss_win']:.2f})"
        )
    return "\n".join(lines)


def format_race(entry: Mapping[str, Any]) -> str:
    """Per classified driver the predicted place, the result and the difference, for the terminal.

    The places are those within the classified drivers, so exactly what the position score
    counts. Unclassified drivers are on the last line, with their `position_text`.
    """
    model = entry["scores"][PREDICTION_LABEL]
    reference = entry["scores"][REFERENCE]
    drivers = entry["drivers"]
    classified = sorted(
        (row for row in drivers if row["classified_predicted_rank"] is not None),
        key=lambda row: row["classified_predicted_rank"],
    )
    lines = [
        f"{_race_label(entry['race'])}: position score "
        f"{format_position_score(model.get('position_score'))} against "
        f"{format_position_score(reference.get('position_score'))} for the qualifying order",
        f"Places within the {len(classified)} classified drivers; difference = result − predicted",
        f"{'Driver':<8} {'Predicted':>9} {'Result':>8} {'Difference':>10}",
    ]
    for row in classified:
        error = row["classified_error"]
        lines.append(
            f"{row['driver_code'] or row['driver_id']:<8} {row['classified_predicted_rank']:>9} "
            f"{row['classified_finish_rank']:>8} {'0' if error == 0 else f'{error:+d}':>10}"
        )
    not_classified = [
        f"{row['driver_code'] or row['driver_id']} ({row['position_text']})"
        for row in drivers
        if row["classified_predicted_rank"] is None
    ]
    if not_classified:
        lines.append(f"Not classified, does not count: {', '.join(not_classified)}")
    return "\n".join(lines)
