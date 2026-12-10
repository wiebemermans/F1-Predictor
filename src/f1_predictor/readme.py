"""The two automatic blocks in README.md (`f1 readme`).

- Between `README_START` and `README_END`: the top 3 of the chronologically latest pre-race
  prediction (`result_known: false`). Retrospective predictions do not count. Once that race
  has been scored in `output/prediction_history.json` (`f1 evaluate`), the table gets a `Result`
  column with the official result of each predicted driver (`result_label`).
- Between `SCORE_START` and `SCORE_END`: the position score of the last scored race and the
  average over all scored races, for the prediction and for the qualifying order, from
  `output/prediction_history.json` (`f1 evaluate`).

A block without a source (no pre-race prediction yet, no scored race yet) stays as it is. The
file is only rewritten when a block changes: on a new prediction, a different top 3 (a corrected
qualifying) or a newly scored race (its score and the `Result` column). A scheduled run without
news therefore makes no commit.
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
from f1_predictor.models.common import NOT_CLASSIFIED_STATUSES
from f1_predictor.models.predict import format_percent, saved_predictions
from f1_predictor.output import read_json, write_atomic
from f1_predictor.paths import HISTORY_PATH, PREDICTIONS_DIR, README_PATH

log = logging.getLogger(__name__)

README_START = "<!-- prediction:start -->"
README_END = "<!-- prediction:end -->"
SCORE_START = "<!-- score:start -->"
SCORE_END = "<!-- score:end -->"
TOP = 3
# Non-numeric `position_text` codes of the source (retired, withdrawn, disqualified, excluded).
CODE_LABELS = {"R": "DNF", "W": "DNS", "D": "DSQ", "E": "DSQ"}


def _pattern(start: str, end: str) -> re.Pattern[str]:
    return re.compile(re.escape(start) + ".*?" + re.escape(end), re.DOTALL)


_BLOCK = _pattern(README_START, README_END)
_SCORE_BLOCK = _pattern(SCORE_START, SCORE_END)


class ReadmeError(ValueError):
    """README.md has no usable blocks for the prediction and the score."""


def latest_pre_race_prediction(
    predictions_dir: Path = PREDICTIONS_DIR,
) -> tuple[Path, dict[str, Any]] | None:
    """Path and content of the chronologically latest pre-race prediction, or `None`."""
    for _, path in reversed(saved_predictions(predictions_dir)):
        payload = read_json(path)
        if payload is not None and payload.get("result_known") is False:
            return path, payload
    return None


def result_label(position_text: str, status: str) -> str:
    """The official result of one driver as a short label for the table.

    A disqualification comes first: a status in `NOT_CLASSIFIED_STATUSES` is `DSQ`, also when the
    source keeps a number as position text. Otherwise a number is the official place (`P17`, also
    for a late retirement that was still classified), "R" is `DNF`, "W" is `DNS` and "D"/"E" are
    `DSQ`. Any other code is shown as it is.
    """
    if status in NOT_CLASSIFIED_STATUSES:
        return "DSQ"
    if position_text.isdecimal():
        return f"P{position_text}"
    return CODE_LABELS.get(position_text, position_text)


def result_labels(
    history: Mapping[str, Any] | None, race: Mapping[str, Any]
) -> dict[str, str] | None:
    """The result label per `driver_id` of `race` from the history, or `None` if it has none.

    `None` means: the history is missing, has no entry for this race yet (before the race), or
    the entry has no `drivers` (a history from before that field existed). The table then has
    no `Result` column.
    """
    races = [] if history is None else history.get("races") or []
    key = (race["season"], race["round"])
    for entry in races:
        if (entry["race"]["season"], entry["race"]["round"]) == key and entry.get("drivers"):
            return {
                row["driver_id"]: result_label(row["position_text"], row["status"])
                for row in entry["drivers"]
            }
    return None


def format_top(
    payload: Mapping[str, Any], link: str, results: Mapping[str, str] | None = None
) -> list[str]:
    """The Markdown lines for the top 3 of one prediction, with a link to the JSON.

    With odds in the prediction (`win_probability`) the table gets a right-aligned `Win chance`
    column after `Qualifying`, in whole percents (`format_percent`). With `results`
    (`driver_id` -> label, see `result_labels`) it gets a right-aligned `Result` column after
    that; a predicted driver without a label there shows `-`.
    """
    race = payload["race"]
    rows = sorted(payload["predictions"], key=lambda row: row["predicted_position"])[:TOP]
    header, divider = "| Pos | Driver | Team | Qualifying |", "|---:|---|---|---:|"
    with_odds = bool(rows) and all("win_probability" in row for row in rows)
    if with_odds:
        header, divider = f"{header} Win chance |", f"{divider}---:|"
    if results is not None:
        header, divider = f"{header} Result |", f"{divider}---:|"
    lines = [
        f"**{race['race_name']} {race['season']}** (round {race['round']}, race on "
        f"{race['date']}), predicted after qualifying with model `{payload['model']['name']}`:",
        "",
        header,
        divider,
    ]
    for row in rows:
        quali = "-" if row["quali_position"] is None else f"P{row['quali_position']}"
        driver = row["driver_code"] or row["driver_id"]
        line = f"| {row['predicted_position']} | {driver} | {row['constructor_id']} | {quali} |"
        if with_odds:
            line += f" {format_percent(row['win_probability'])} |"
        if results is not None:
            line += f" {results.get(row['driver_id'], '-')} |"
        lines.append(line)
    lines += ["", f"[Full prediction]({link})"]
    return lines


def format_score(history: Mapping[str, Any], link: str) -> list[str] | None:
    """The Markdown lines for the score block, or `None` if no race has a score yet.

    "Previous race" is the last race with a position score; the average and the number of races
    only count races with a score. A history from before the position score gives `None`.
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
        "| Position score | Prediction | Qualifying order |",
        "|---|---:|---:|",
        f"| Previous race: {race['race_name']} {race['season']} (round {race['round']}) "
        f"| {format_position_score(last['scores'][PREDICTION_LABEL]['position_score'])} "
        f"| {format_position_score(last['scores'][REFERENCE].get('position_score'))} |",
        f"| Average ({races_label}) | {format_position_score(model_average)} "
        f"| {format_position_score(reference_average)} |",
        "",
        f"[All scores per race]({link})",
    ]


def _block_span(
    text: str, start: str, end: str, pattern: re.Pattern[str], path: Path
) -> tuple[int, int]:
    match = pattern.search(text)
    if text.count(start) != 1 or text.count(end) != 1 or match is None:
        raise ReadmeError(f"{path} must contain exactly one block between {start} and {end}")
    return match.span()


def _replace_block(
    text: str, pattern: re.Pattern[str], start: str, end: str, lines: list[str], newline: str
) -> str:
    block = newline.join([start, *lines, end])
    # A function as replacement: backslashes in the text are then not treated as escapes.
    return pattern.sub(lambda _: block, text)


def update_readme(
    readme_path: Path = README_PATH,
    predictions_dir: Path = PREDICTIONS_DIR,
    history_path: Path = HISTORY_PATH,
) -> bool:
    """Update both blocks in README.md; `True` if the file was written.

    Both marker pairs must occur exactly once (start before end) and the blocks must not
    overlap; otherwise a `ReadmeError` follows, even if there is nothing to write. The line
    endings of the file are preserved (CRLF in a Windows checkout, LF in the workflow). The
    history is read once: the score block comes from it, and so does the `Result` column of the
    prediction block once the race of that prediction has been scored.
    """
    text = readme_path.read_text(encoding="utf-8", newline="")
    prediction_span = _block_span(text, README_START, README_END, _BLOCK, readme_path)
    score_span = _block_span(text, SCORE_START, SCORE_END, _SCORE_BLOCK, readme_path)
    if prediction_span[0] < score_span[1] and score_span[0] < prediction_span[1]:
        raise ReadmeError(f"{readme_path}: the blocks {README_START} and {SCORE_START} overlap")

    newline = "\r\n" if "\r\n" in text else "\n"
    updated = text
    history = read_json(history_path)
    latest = latest_pre_race_prediction(predictions_dir)
    if latest is None:
        log.info("No pre-race prediction yet; the prediction block stays as it is")
    else:
        path, payload = latest
        link = path.relative_to(readme_path.parent, walk_up=True).as_posix()
        top = format_top(payload, link, result_labels(history, payload["race"]))
        updated = _replace_block(updated, _BLOCK, README_START, README_END, top, newline)

    link = history_path.relative_to(readme_path.parent, walk_up=True).as_posix()
    score = None if history is None else format_score(history, link)
    if score is None:
        log.info("No scored race in %s yet; the score block stays as it is", history_path)
    else:
        updated = _replace_block(updated, _SCORE_BLOCK, SCORE_START, SCORE_END, score, newline)

    if updated == text:
        log.info("%s is already up to date; not rewritten", readme_path)
        return False
    write_atomic(
        readme_path,
        lambda temporary: temporary.write_text(updated, encoding="utf-8", newline=""),
    )
    log.info("%s updated", readme_path)
    return True
