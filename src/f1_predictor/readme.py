"""De twee automatische blokken in README.md (`f1 readme`).

- Tussen `README_START` en `README_END`: de top 3 van de chronologisch laatste voorspelling van
  vóór de race (`result_known: false`). Retrospectieve voorspellingen tellen niet mee.
- Tussen `SCORE_START` en `SCORE_END`: de positiescore van de laatst gescoorde race en het
  gemiddelde over alle gescoorde races, voor de voorspelling en voor de kwalificatievolgorde,
  uit `output/prediction_history.json` (`f1 evaluate`).

Een blok zonder bron (nog geen voorspelling vooraf, nog geen gescoorde race) blijft staan zoals
het is. Het bestand wordt alleen herschreven als een blok verandert: bij een nieuwe voorspelling,
een andere top 3 (een gecorrigeerde kwalificatie) of een nieuwe gescoorde race. Een geplande
run zonder nieuws maakt zo geen commit.
"""

import logging
import re
from collections.abc import Mapping
from pathlib import Path
from typing import Any

from f1_predictor.evaluation.history import (
    PREDICTION_LABEL,
    REFERENCE,
    average_position_score,
    format_position_score,
)
from f1_predictor.models.predict import saved_predictions
from f1_predictor.output import read_json, write_atomic
from f1_predictor.paths import HISTORY_PATH, PREDICTIONS_DIR, README_PATH

log = logging.getLogger(__name__)

README_START = "<!-- voorspelling:start -->"
README_END = "<!-- voorspelling:end -->"
SCORE_START = "<!-- score:start -->"
SCORE_END = "<!-- score:end -->"
TOP = 3


def _pattern(start: str, end: str) -> re.Pattern[str]:
    return re.compile(re.escape(start) + ".*?" + re.escape(end), re.DOTALL)


_BLOCK = _pattern(README_START, README_END)
_SCORE_BLOCK = _pattern(SCORE_START, SCORE_END)


class ReadmeError(ValueError):
    """README.md heeft geen bruikbare blokken voor de voorspelling en de score."""


def latest_pre_race_prediction(
    predictions_dir: Path = PREDICTIONS_DIR,
) -> tuple[Path, dict[str, Any]] | None:
    """Pad en inhoud van de chronologisch laatste voorspelling van vóór de race, of `None`."""
    for _, path in reversed(saved_predictions(predictions_dir)):
        payload = read_json(path)
        if payload is not None and payload.get("result_known") is False:
            return path, payload
    return None


def format_top(payload: Mapping[str, Any], link: str) -> list[str]:
    """De Markdown-regels voor de top 3 van één voorspelling, met een link naar de JSON."""
    race = payload["race"]
    rows = sorted(payload["predictions"], key=lambda row: row["predicted_position"])[:TOP]
    lines = [
        f"**{race['race_name']} {race['season']}** (ronde {race['round']}, race op "
        f"{race['date']}), voorspeld na de kwalificatie met model `{payload['model']['name']}`:",
        "",
        "| Pos | Coureur | Team | Kwalificatie |",
        "|---:|---|---|---:|",
    ]
    for row in rows:
        quali = "-" if row["quali_position"] is None else f"P{row['quali_position']}"
        driver = row["driver_code"] or row["driver_id"]
        lines.append(
            f"| {row['predicted_position']} | {driver} | {row['constructor_id']} | {quali} |"
        )
    lines += ["", f"[Volledige voorspelling]({link})"]
    return lines


def format_score(history: Mapping[str, Any], link: str) -> list[str] | None:
    """De Markdown-regels voor het scoreblok, of `None` als er nog geen race een score heeft.

    "Vorige race" is de laatste race met een positiescore; het gemiddelde en het aantal races
    tellen alleen races met een score. Een historiek van vóór de positiescore geeft `None`.
    """
    races = history.get("races") or []
    scored = [
        entry
        for entry in races
        if entry["scores"][PREDICTION_LABEL].get("position_score") is not None
    ]
    if not scored:
        return None
    last = scored[-1]
    race = last["race"]
    model_average, count = average_position_score(races, PREDICTION_LABEL)
    reference_average, _ = average_position_score(races, REFERENCE)
    races_label = "1 race" if count == 1 else f"{count} races"
    return [
        "| Positiescore | Voorspelling | Kwalificatievolgorde |",
        "|---|---:|---:|",
        f"| Vorige race: {race['race_name']} {race['season']} (ronde {race['round']}) "
        f"| {format_position_score(last['scores'][PREDICTION_LABEL]['position_score'])} "
        f"| {format_position_score(last['scores'][REFERENCE].get('position_score'))} |",
        f"| Gemiddelde ({races_label}) | {format_position_score(model_average)} "
        f"| {format_position_score(reference_average)} |",
        "",
        f"[Alle scores per race]({link})",
    ]


def _block_span(
    text: str, start: str, end: str, pattern: re.Pattern[str], path: Path
) -> tuple[int, int]:
    match = pattern.search(text)
    if text.count(start) != 1 or text.count(end) != 1 or match is None:
        raise ReadmeError(f"{path} moet precies één blok tussen {start} en {end} bevatten")
    return match.span()


def _replace_block(
    text: str, pattern: re.Pattern[str], start: str, end: str, lines: list[str], newline: str
) -> str:
    block = newline.join([start, *lines, end])
    # Een functie als vervanging: backslashes in de tekst zijn dan geen escapes.
    return pattern.sub(lambda _: block, text)


def update_readme(
    readme_path: Path = README_PATH,
    predictions_dir: Path = PREDICTIONS_DIR,
    history_path: Path = HISTORY_PATH,
) -> bool:
    """Werk beide blokken in README.md bij; `True` als er geschreven is.

    Beide markeringsparen moeten precies één keer voorkomen (start vóór einde) en de blokken
    mogen niet overlappen; anders volgt een `ReadmeError`, ook als er niets te schrijven is.
    De regeleinden van het bestand blijven behouden (CRLF in een Windows-checkout, LF in de
    workflow).
    """
    text = readme_path.read_text(encoding="utf-8", newline="")
    prediction_span = _block_span(text, README_START, README_END, _BLOCK, readme_path)
    score_span = _block_span(text, SCORE_START, SCORE_END, _SCORE_BLOCK, readme_path)
    if prediction_span[0] < score_span[1] and score_span[0] < prediction_span[1]:
        raise ReadmeError(f"{readme_path}: de blokken {README_START} en {SCORE_START} overlappen")

    newline = "\r\n" if "\r\n" in text else "\n"
    updated = text
    latest = latest_pre_race_prediction(predictions_dir)
    if latest is None:
        log.info("Nog geen voorspelling van vóór een race; het voorspellingsblok blijft staan")
    else:
        path, payload = latest
        link = path.relative_to(readme_path.parent, walk_up=True).as_posix()
        top = format_top(payload, link)
        updated = _replace_block(updated, _BLOCK, README_START, README_END, top, newline)

    history = read_json(history_path)
    link = history_path.relative_to(readme_path.parent, walk_up=True).as_posix()
    score = None if history is None else format_score(history, link)
    if score is None:
        log.info("Nog geen gescoorde race in %s; het scoreblok blijft staan", history_path)
    else:
        updated = _replace_block(updated, _SCORE_BLOCK, SCORE_START, SCORE_END, score, newline)

    if updated == text:
        log.info("%s is al bijgewerkt; niet herschreven", readme_path)
        return False
    write_atomic(
        readme_path,
        lambda temporary: temporary.write_text(updated, encoding="utf-8", newline=""),
    )
    log.info("%s bijgewerkt", readme_path)
    return True
