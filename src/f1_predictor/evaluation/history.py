"""Voorspellingen van vóór de race tegen de echte uitslag (`f1 evaluate`).

De backtest scoort elke race achteraf. Deze historiek scoort de voorspellingen die echt vóór
de race gemaakt en bewaard zijn (`output/predictions/`, `result_known: false`), zodra hun
uitslag in de lokale data staat. Retrospectieve voorspellingen tellen niet mee: die staan al
in de backtest. Naast de backtestmetrics krijgt elke race een positiescore (alleen geklasseerde
finishers, zie `metrics.position_score`) en per coureur de rang en het verschil binnen die
groep. Het JSON-formaat staat in `docs/usage.md`.
"""

from __future__ import annotations

import logging
from collections.abc import Mapping
from pathlib import Path
from typing import Any

import pandas as pd

from f1_predictor.data.load import load_all_results
from f1_predictor.models.baselines import QualifyingPositionBaseline
from f1_predictor.models.predict import saved_predictions
from f1_predictor.output import json_ready, read_json, write_json_if_changed
from f1_predictor.paths import HISTORY_PATH, PREDICTIONS_DIR, RAW_DIR
from f1_predictor.runinfo import utc_now

from .metrics import classified_mask, classified_ranks, score_race
from .model_selection import summarize_backtest

log = logging.getLogger(__name__)

HISTORY_SCHEMA_VERSION = 1
# Vast label voor de bewaarde voorspellingen, ook als het eindmodel ooit wisselt: de
# samenvatting vergelijkt dan alle voorspellingen vooraf met de kwalificatiebaseline.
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


def score_prediction(prediction: Mapping[str, Any], race: pd.DataFrame) -> dict[str, Any] | None:
    """Score één voorspelling vooraf tegen de uitslag van die race.

    Het veld van de voorspelling (de kwalificatie) en dat van de uitslag (inclusief
    niet-starters) kunnen verschillen. Alleen coureurs die in beide staan tellen; binnen die
    groep worden de voorspelde en de officiële volgorde allebei hernummerd tot 1..k. De
    kwalificatiebaseline krijgt dezelfde coureurs en de `quali_position` uit de voorspelling,
    dus precies de informatie van het voorspelmoment. Zonder gemeenschappelijke coureurs:
    `None`.

    De positiescore telt daarbinnen alleen de geklasseerde coureurs. Hun rang binnen die groep
    staat per coureur in `classified_predicted_rank` en `classified_finish_rank`, met
    `classified_error` = uitslag − voorspeld (positief: verder achteraan dan voorspeld); voor
    niet-geklasseerde coureurs zijn die drie leeg.
    """
    predicted = pd.DataFrame(prediction["predictions"])
    result = race[["driver_id", "finish_position", "position_text", "status"]]
    not_in_result = sorted(set(predicted["driver_id"]) - set(result["driver_id"]))
    not_in_prediction = sorted(set(result["driver_id"]) - set(predicted["driver_id"]))
    merged = predicted.merge(result, on="driver_id", how="inner", validate="one_to_one")
    if merged.empty:
        log.warning("Geen enkele coureur staat zowel in de voorspelling als in de uitslag")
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
    return {
        "drivers_scored": len(merged),
        "not_in_result": not_in_result,
        "not_in_prediction": not_in_prediction,
        "not_classified": sorted(merged.loc[~classified_mask(scored), "driver_id"]),
        "scores": scores,
        "drivers": drivers[DRIVER_COLUMNS].to_dict(orient="records"),
    }


def evaluate_predictions(
    predictions_dir: Path = PREDICTIONS_DIR,
    data_dir: Path = RAW_DIR,
    *,
    run: Mapping[str, Any],
) -> dict[str, Any]:
    """De historiek van alle voorspellingen vooraf waarvan de uitslag nu bekend is.

    Per race blijven de modelnaam en het tijdstip uit het voorspellingsbestand staan: een
    latere wijziging van de configuratie herschrijft de historiek niet. De samenvatting is
    `summarize_backtest` met de kwalificatiebaseline als referentie.
    """
    results = load_all_results(data_dir)
    races: list[dict[str, Any]] = []
    records: list[dict[str, Any]] = []
    for (season, round_number), path in saved_predictions(predictions_dir):
        prediction = read_json(path)
        if prediction is None:
            continue
        if prediction.get("result_known") is not False:
            log.debug("%s is retrospectief en telt niet mee", path.name)
            continue
        race = results.loc[(results["season"] == season) & (results["round"] == round_number)]
        if race.empty:
            log.info("%d ronde %d: nog geen uitslag in de lokale data", season, round_number)
            continue
        scored = score_prediction(prediction, race)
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
            "races": races,
            "run": dict(run),
        }
    )


def write_prediction_history(payload: Mapping[str, Any], output_path: Path = HISTORY_PATH) -> Path:
    """Schrijf de historiek, ook zonder races; alleen bij een inhoudelijke wijziging."""
    if write_json_if_changed(output_path, payload):
        log.info("Historiek opgeslagen: %s", output_path)
    else:
        log.info("Historiek ongewijzigd, niet herschreven: %s", output_path)
    return output_path


def format_position_score(value: float | None) -> str:
    """Positiescore afgerond op een geheel getal, of "-" zonder score."""
    return "-" if value is None else str(round(value))


def _race_label(race: Mapping[str, Any]) -> str:
    return f"{race['season']} R{race['round']} {race['race_name']}"


def _races_label(count: int, noun: str = "race") -> str:
    return f"{count} {noun}" if count == 1 else f"{count} {noun}s"


def average_position_score(races: list[Mapping[str, Any]], label: str) -> tuple[float | None, int]:
    """Gemiddelde positiescore van `label` over de races mét een score, en hun aantal.

    Races zonder score (minder dan twee geklasseerde coureurs, of een historiek van vóór de
    positiescore) tellen niet mee.
    """
    scores = [
        value
        for entry in races
        if (value := entry["scores"][label].get("position_score")) is not None
    ]
    return (sum(scores) / len(scores) if scores else None), len(scores)


def format_history(payload: Mapping[str, Any]) -> str:
    """Leesbare tabel van de historiek voor de terminal."""
    races = payload["races"]
    if not races:
        return "Nog geen voorspellingen van vóór de race met een bekende uitslag."
    lines = [
        f"Voorspellingen vooraf tegen de uitslag ({_races_label(len(races))})",
        f"{'Race':<34} {'MAE':>5} {'Kwal.':>6} {'Score':>6} {'Kwal.':>6} {'Winnaar':>8} "
        f"{'Podium':>7}",
    ]
    for entry in races:
        model = entry["scores"][PREDICTION_LABEL]
        reference = entry["scores"][REFERENCE]
        name = _race_label(entry["race"])
        winner = "goed" if model["winner_hit"] else "fout"
        lines.append(
            f"{name[:34]:<34} {model['mae_positions']:>5.2f} {reference['mae_positions']:>6.2f} "
            f"{format_position_score(model.get('position_score')):>6} "
            f"{format_position_score(reference.get('position_score')):>6} "
            f"{winner:>8} {model['podium_overlap']:>5}/3"
        )
    rows = {row["model"]: row for row in payload["summary"]}
    model, reference = rows[PREDICTION_LABEL], rows[REFERENCE]
    lines.append(
        f"Gemiddeld: MAE {model['mae_positions']:.2f} tegen {reference['mae_positions']:.2f} "
        f"voor de kwalificatievolgorde (ΔMAE {model['delta_mae']:+.2f})"
    )
    model_score, count = average_position_score(races, PREDICTION_LABEL)
    reference_score, _ = average_position_score(races, REFERENCE)
    lines.append(
        f"Gemiddeld: positiescore {format_position_score(model_score)} tegen "
        f"{format_position_score(reference_score)} voor de kwalificatievolgorde "
        f"({_races_label(count)} met een score)"
    )
    return "\n".join(lines)


def format_race(entry: Mapping[str, Any]) -> str:
    """Per geklasseerde coureur de voorspelde plaats, de uitslag en het verschil, voor de terminal.

    De plaatsen zijn die binnen de geklasseerde coureurs, dus precies wat de positiescore telt.
    Niet-geklasseerde coureurs staan op de laatste regel, met hun `position_text`.
    """
    model = entry["scores"][PREDICTION_LABEL]
    reference = entry["scores"][REFERENCE]
    drivers = entry["drivers"]
    classified = sorted(
        (row for row in drivers if row["classified_predicted_rank"] is not None),
        key=lambda row: row["classified_predicted_rank"],
    )
    lines = [
        f"{_race_label(entry['race'])}: positiescore "
        f"{format_position_score(model.get('position_score'))} tegen "
        f"{format_position_score(reference.get('position_score'))} voor de kwalificatievolgorde",
        f"Plaatsen binnen de {len(classified)} geklasseerde coureurs; "
        "verschil = uitslag − voorspeld",
        f"{'Coureur':<8} {'Voorspeld':>9} {'Uitslag':>8} {'Verschil':>9}",
    ]
    for row in classified:
        error = row["classified_error"]
        lines.append(
            f"{row['driver_code'] or row['driver_id']:<8} {row['classified_predicted_rank']:>9} "
            f"{row['classified_finish_rank']:>8} {'0' if error == 0 else f'{error:+d}':>9}"
        )
    not_classified = [
        f"{row['driver_code'] or row['driver_id']} ({row['position_text']})"
        for row in drivers
        if row["classified_predicted_rank"] is None
    ]
    if not_classified:
        lines.append(f"Niet geklasseerd, telt niet mee: {', '.join(not_classified)}")
    return "\n".join(lines)
