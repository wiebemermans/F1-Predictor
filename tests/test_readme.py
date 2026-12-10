"""The two blocks in README.md (`f1 readme`).

The predicted top 3 (with a `Result` column once the race has been scored) and the position
score.
"""

import logging

import pytest
from helpers import save_prediction
from typer.testing import CliRunner

from f1_predictor import cli
from f1_predictor.output import write_json
from f1_predictor.paths import ROOT
from f1_predictor.readme import (
    README_END,
    README_START,
    SCORE_END,
    SCORE_START,
    ReadmeError,
    format_top,
    latest_pre_race_prediction,
    result_label,
    update_readme,
)

PLACEHOLDER = "No prediction yet."
SCORE_PLACEHOLDER = "No scored race yet."
DRIVERS = [  # (code, team, qualifying) in predicted order
    ("NOR", "mclaren", 2),
    ("VER", "red_bull", 1),
    ("PIA", "mclaren", None),
    ("LEC", "ferrari", 3),
]


def _readme(tmp_path, newline: str = "\n"):
    path = tmp_path / "README.md"
    lines = [
        "# F1 Predictor",
        "",
        README_START,
        PLACEHOLDER,
        README_END,
        "",
        SCORE_START,
        SCORE_PLACEHOLDER,
        SCORE_END,
        "",
        "## Verder",
        "",
    ]
    path.write_text(newline.join(lines), encoding="utf-8", newline="")
    return path


def _prediction(season=2026, round_=22, known=False, drivers=DRIVERS, name="Qatar Grand Prix"):
    return {
        "schema_version": 1,
        "generated_at": "2026-11-28T19:47:00+00:00",
        "race": {
            "season": season,
            "round": round_,
            "race_name": name,
            "circuit_id": "losail",
            "date": "2026-11-29",
        },
        "result_known": known,
        "model": {"name": "xgb_ranker"},
        # Deliberately not in order: the top 3 follows `predicted_position`.
        "predictions": [
            {
                "predicted_position": position,
                "driver_id": code.lower(),
                "driver_code": code,
                "constructor_id": team,
                "quali_position": quali,
            }
            for position, (code, team, quali) in reversed(list(enumerate(drivers, start=1)))
        ],
        "run": {"git_commit": "abc"},
    }


def _scored_race(round_, name, model_score, reference_score):
    """A race from prediction_history.json, with only the fields the score block reads."""
    return {
        "race": {"season": 2026, "round": round_, "race_name": name},
        "scores": {
            "prediction": {"mae_positions": 3.0, "position_score": model_score},
            "qualifying_position": {"mae_positions": 3.5, "position_score": reference_score},
        },
    }


QATAR = _scored_race(22, "Qatar Grand Prix", 59.4, 51.2)
ABU_DHABI = _scored_race(23, "Abu Dhabi Grand Prix", 48.0, 55.0)


def _with_drivers(entry, *drivers):
    """`entry` plus the `drivers` of `f1 evaluate`, as (driver_id, position_text, status)."""
    rows = [
        {"driver_id": driver_id, "position_text": position_text, "status": status}
        for driver_id, position_text, status in drivers
    ]
    return {**entry, "drivers": rows}


# The official result for the drivers of `DRIVERS`. LEC (predicted 4th) is in it too, but
# outside the top 3.
RESULT = [
    ("ver", "1", "Finished"),
    ("lec", "2", "Finished"),
    ("pia", "3", "Finished"),
    ("nor", "5", "Lapped"),
]
QATAR_RESULT = _with_drivers(QATAR, *RESULT)
# The same result in another round and in another season: it does not belong to this race.
LAS_VEGAS_RESULT = _with_drivers(_scored_race(21, "Las Vegas Grand Prix", 70.0, 60.0), *RESULT)
LAST_SEASON_RESULT = {**QATAR_RESULT, "race": {**QATAR["race"], "season": 2025}}
TABLE = [
    "| Pos | Driver | Team | Qualifying |",
    "|---:|---|---|---:|",
    "| 1 | NOR | mclaren | P2 |",
    "| 2 | VER | red_bull | P1 |",
    "| 3 | PIA | mclaren | - |",
]
RESULT_TABLE = [
    "| Pos | Driver | Team | Qualifying | Result |",
    "|---:|---|---|---:|---:|",
    "| 1 | NOR | mclaren | P2 | P5 |",
    "| 2 | VER | red_bull | P1 | P1 |",
    "| 3 | PIA | mclaren | - | P3 |",
]


def _save_history(history_path, races):
    write_json(history_path, {"schema_version": 1, "summary": [], "races": races})


@pytest.fixture
def predictions_dir(tmp_path):
    return tmp_path / "output" / "predictions"


@pytest.fixture
def history_path(tmp_path):
    # Always a separate path: otherwise update_readme reads the real history of the repo.
    return tmp_path / "output" / "prediction_history.json"


def _block(text, start, end):
    return text[text.index(start) : text.index(end)]


def _table(readme):
    """The table lines of the prediction block in the README file."""
    text = readme.read_text(encoding="utf-8")
    return [
        line for line in _block(text, README_START, README_END).splitlines() if line.startswith("|")
    ]


def test_readme_shows_the_top_three_with_a_link_to_the_json(
    tmp_path, predictions_dir, history_path
):
    readme = _readme(tmp_path)
    save_prediction(predictions_dir, _prediction())

    assert update_readme(readme, predictions_dir, history_path) is True

    text = readme.read_text(encoding="utf-8")
    block = _block(text, README_START, README_END)
    assert "**Qatar Grand Prix 2026** (round 22, race on 2026-11-29)" in block
    assert "`xgb_ranker`" in block
    assert "| 1 | NOR | mclaren | P2 |" in block
    assert "| 2 | VER | red_bull | P1 |" in block
    assert "| 3 | PIA | mclaren | - |" in block  # without qualifying result
    assert "LEC" not in block
    assert "[Full prediction](output/predictions/2026-22.json)" in block
    assert PLACEHOLDER not in text
    # Without history the score block stays, like the rest of the README.
    assert SCORE_PLACEHOLDER in text
    assert text.startswith("# F1 Predictor\n\n")
    assert text.endswith(f"{SCORE_END}\n\n## Verder\n")


def test_readme_is_not_rewritten_without_news(tmp_path, predictions_dir, history_path, caplog):
    caplog.set_level(logging.INFO)
    readme = _readme(tmp_path)
    save_prediction(predictions_dir, _prediction())
    _save_history(history_path, [QATAR])
    update_readme(readme, predictions_dir, history_path)
    before = readme.stat().st_mtime_ns

    # A later run with a rewritten prediction: only time, provenance and
    # positions outside the top 3 differ. The history is unchanged.
    later = _prediction(drivers=[*DRIVERS[:3], ("HAM", "ferrari", 4)])
    later["generated_at"] = "2026-11-28T21:17:00+00:00"
    save_prediction(predictions_dir, later)

    assert update_readme(readme, predictions_dir, history_path) is False
    assert readme.stat().st_mtime_ns == before
    assert "not rewritten" in caplog.text


def test_a_new_grand_prix_replaces_the_top_three(tmp_path, predictions_dir, history_path):
    readme = _readme(tmp_path)
    save_prediction(predictions_dir, _prediction())
    update_readme(readme, predictions_dir, history_path)
    save_prediction(predictions_dir, _prediction(round_=23, name="Abu Dhabi Grand Prix"))

    assert update_readme(readme, predictions_dir, history_path) is True

    text = readme.read_text(encoding="utf-8")
    assert "Abu Dhabi Grand Prix 2026" in text
    assert "Qatar" not in text
    assert text.count(README_START) == text.count(README_END) == 1


def test_a_corrected_pre_race_prediction_with_another_top_three_is_shown(
    tmp_path, predictions_dir, history_path
):
    readme = _readme(tmp_path)
    save_prediction(predictions_dir, _prediction())
    update_readme(readme, predictions_dir, history_path)
    # E.g. a disqualification in qualifying, before the race.
    save_prediction(predictions_dir, _prediction(drivers=[DRIVERS[1], DRIVERS[0], DRIVERS[3]]))

    assert update_readme(readme, predictions_dir, history_path) is True
    assert "| 1 | VER | red_bull | P1 |" in readme.read_text(encoding="utf-8")


def test_retrospective_predictions_are_skipped(tmp_path, predictions_dir):
    save_prediction(predictions_dir, _prediction(round_=21, name="Las Vegas Grand Prix"))
    save_prediction(predictions_dir, _prediction(known=True))

    path, payload = latest_pre_race_prediction(predictions_dir)

    assert path.name == "2026-21.json"
    assert payload["race"]["race_name"] == "Las Vegas Grand Prix"


def test_without_a_pre_race_prediction_or_history_the_readme_is_untouched(
    tmp_path, predictions_dir, history_path
):
    readme = _readme(tmp_path)
    before = readme.read_bytes()
    save_prediction(predictions_dir, _prediction(known=True))

    assert update_readme(readme, predictions_dir, history_path) is False
    assert update_readme(readme, tmp_path / "does_not_exist", history_path) is False
    assert readme.read_bytes() == before


def test_readme_keeps_windows_line_endings(tmp_path, predictions_dir, history_path):
    readme = _readme(tmp_path, newline="\r\n")
    save_prediction(predictions_dir, _prediction())
    _save_history(history_path, [QATAR])

    update_readme(readme, predictions_dir, history_path)

    content = readme.read_bytes()
    assert b"| 1 | NOR | mclaren | P2 |\r\n" in content
    assert b"| Average (1 race) | 59 | 51 |\r\n" in content
    assert content.count(b"\n") == content.count(b"\r\n")


# --- Result column ---


@pytest.mark.parametrize(
    ("position_text", "status", "label"),
    [
        ("1", "Finished", "P1"),
        ("17", "Retired", "P17"),  # classified late retirement: the official place
        ("17", "+3 Laps", "P17"),  # the same in the older status vocabulary
        ("R", "Retired", "DNF"),
        ("R", "Engine", "DNF"),
        ("W", "Did not start", "DNS"),
        ("D", "Disqualified", "DSQ"),
        ("D", "Finished", "DSQ"),  # the position text alone is enough
        ("E", "Finished", "DSQ"),
        ("19", "Disqualified", "DSQ"),  # the source keeps a number for some disqualifications
        ("19", "Excluded", "DSQ"),
        ("N", "Not classified", "N"),  # any other code stays as it is
    ],
)
def test_result_label(position_text, status, label):
    assert result_label(position_text, status) == label


def test_readme_shows_the_result_of_the_predicted_drivers_once_the_race_is_scored(
    tmp_path, predictions_dir, history_path
):
    readme = _readme(tmp_path)
    save_prediction(predictions_dir, _prediction())
    _save_history(history_path, [LAS_VEGAS_RESULT])  # only the previous race is scored
    update_readme(readme, predictions_dir, history_path)
    assert _table(readme) == TABLE

    _save_history(history_path, [LAS_VEGAS_RESULT, QATAR_RESULT])

    assert update_readme(readme, predictions_dir, history_path) is True

    text = readme.read_text(encoding="utf-8")
    block = _block(text, README_START, README_END)
    assert block.splitlines()[1:] == [
        "**Qatar Grand Prix 2026** (round 22, race on 2026-11-29), predicted after "
        "qualifying with model `xgb_ranker`:",
        "",
        *RESULT_TABLE,
        "",
        "[Full prediction](output/predictions/2026-22.json)",
    ]
    assert "LEC" not in block  # in the result, but not in the predicted top 3
    # The score block does not depend on the drivers.
    score = _block(text, SCORE_START, SCORE_END)
    assert "| Previous race: Qatar Grand Prix 2026 (round 22) | 59 | 51 |" in score
    assert "| Average (2 races) | 65 | 56 |" in score
    assert text.startswith("# F1 Predictor\n\n")
    assert text.endswith(f"{SCORE_END}\n\n## Verder\n")


def test_result_column_shows_retirements_disqualifications_and_absent_drivers(
    tmp_path, predictions_dir, history_path
):
    readme = _readme(tmp_path)
    save_prediction(predictions_dir, _prediction())
    # nor retired, ver was disqualified (the source keeps his 19th place as the text) and pia
    # qualified but is not in the result at all.
    entry = _with_drivers(QATAR, ("nor", "R", "Retired"), ("ver", "19", "Disqualified"))
    _save_history(history_path, [entry])

    update_readme(readme, predictions_dir, history_path)

    assert _table(readme)[2:] == [
        "| 1 | NOR | mclaren | P2 | DNF |",
        "| 2 | VER | red_bull | P1 | DSQ |",
        "| 3 | PIA | mclaren | - | - |",
    ]


@pytest.mark.parametrize(
    "history",
    [
        pytest.param(None, id="no history"),
        pytest.param("{broken", id="unreadable history"),
        pytest.param([], id="no races"),
        pytest.param([LAS_VEGAS_RESULT], id="only another round"),
        pytest.param([LAST_SEASON_RESULT], id="only another season"),
        pytest.param([QATAR], id="entry without drivers"),
        pytest.param([{**QATAR, "drivers": []}], id="entry with empty drivers"),
    ],
)
def test_table_has_no_result_column_without_a_result_for_that_race(
    tmp_path, predictions_dir, history_path, history
):
    readme = _readme(tmp_path)
    save_prediction(predictions_dir, _prediction())
    if isinstance(history, str):
        history_path.parent.mkdir(parents=True, exist_ok=True)
        history_path.write_text(history, encoding="utf-8")
    elif history is not None:
        _save_history(history_path, history)

    update_readme(readme, predictions_dir, history_path)

    assert _table(readme) == TABLE


def test_readme_is_written_once_when_the_result_arrives(
    tmp_path, predictions_dir, history_path, caplog
):
    caplog.set_level(logging.INFO)
    readme = _readme(tmp_path)
    save_prediction(predictions_dir, _prediction())
    _save_history(history_path, [QATAR_RESULT])
    assert update_readme(readme, predictions_dir, history_path) is True
    content, modified = readme.read_bytes(), readme.stat().st_mtime_ns

    assert update_readme(readme, predictions_dir, history_path) is False
    assert readme.read_bytes() == content
    assert readme.stat().st_mtime_ns == modified
    assert "not rewritten" in caplog.text


def test_prediction_of_the_next_race_has_no_result_column(tmp_path, predictions_dir, history_path):
    readme = _readme(tmp_path)
    save_prediction(predictions_dir, _prediction())
    _save_history(history_path, [QATAR_RESULT])
    update_readme(readme, predictions_dir, history_path)
    assert _table(readme) == RESULT_TABLE

    # The history only has the previous race until the result of round 23 comes in.
    save_prediction(predictions_dir, _prediction(round_=23, name="Abu Dhabi Grand Prix"))

    assert update_readme(readme, predictions_dir, history_path) is True

    assert "**Abu Dhabi Grand Prix 2026**" in readme.read_text(encoding="utf-8")
    assert _table(readme) == TABLE


def test_readme_keeps_windows_line_endings_with_the_result_column(
    tmp_path, predictions_dir, history_path
):
    readme = _readme(tmp_path, newline="\r\n")
    save_prediction(predictions_dir, _prediction())
    _save_history(history_path, [QATAR_RESULT])

    update_readme(readme, predictions_dir, history_path)

    content = readme.read_bytes()
    assert b"| Pos | Driver | Team | Qualifying | Result |\r\n" in content
    assert b"|---:|---|---|---:|---:|\r\n" in content
    assert b"| 1 | NOR | mclaren | P2 | P5 |\r\n" in content
    assert content.count(b"\n") == content.count(b"\r\n")


# --- Score block ---


def test_readme_shows_the_score_of_the_previous_race_and_the_average(
    tmp_path, predictions_dir, history_path
):
    readme = _readme(tmp_path)
    save_prediction(predictions_dir, _prediction())
    _save_history(history_path, [QATAR, ABU_DHABI])

    assert update_readme(readme, predictions_dir, history_path) is True

    text = readme.read_text(encoding="utf-8")
    block = _block(text, SCORE_START, SCORE_END)
    assert block.splitlines()[1:] == [
        "| Position score | Prediction | Qualifying order |",
        "|---|---:|---:|",
        "| Previous race: Abu Dhabi Grand Prix 2026 (round 23) | 48 | 55 |",
        # (59.4 + 48.0) / 2 = 53.7 en (51.2 + 55.0) / 2 = 53.1
        "| Average (2 races) | 54 | 53 |",
        "",
        "[All scores per race](output/prediction_history.json)",
    ]
    assert SCORE_PLACEHOLDER not in text
    assert "| 1 | NOR | mclaren | P2 |" in _block(text, README_START, README_END)


def test_score_block_skips_races_without_a_score(tmp_path, predictions_dir, history_path):
    readme = _readme(tmp_path)
    _save_history(history_path, [QATAR, _scored_race(23, "Abu Dhabi Grand Prix", None, None)])

    update_readme(readme, predictions_dir, history_path)

    block = _block(readme.read_text(encoding="utf-8"), SCORE_START, SCORE_END)
    assert "| Previous race: Qatar Grand Prix 2026 (round 22) | 59 | 51 |" in block
    assert "| Average (1 race) | 59 | 51 |" in block


@pytest.mark.parametrize(
    "content",
    [
        None,  # no file
        "{broken",
        {"races": []},
        # A history from before the position score: no `position_score`.
        {"races": [{**QATAR, "scores": {"prediction": {}, "qualifying_position": {}}}]},
    ],
)
def test_score_block_is_untouched_without_a_scored_race(
    tmp_path, predictions_dir, history_path, content
):
    readme = _readme(tmp_path)
    before = readme.read_bytes()
    if isinstance(content, str):
        history_path.parent.mkdir(parents=True)
        history_path.write_text(content, encoding="utf-8")
    elif content is not None:
        write_json(history_path, content)

    assert update_readme(readme, predictions_dir, history_path) is False
    assert readme.read_bytes() == before


def test_score_block_is_updated_without_a_pre_race_prediction(
    tmp_path, predictions_dir, history_path
):
    readme = _readme(tmp_path)
    _save_history(history_path, [QATAR])

    assert update_readme(readme, predictions_dir, history_path) is True

    text = readme.read_text(encoding="utf-8")
    assert PLACEHOLDER in text
    assert "Qatar Grand Prix 2026 (round 22)" in _block(text, SCORE_START, SCORE_END)


def test_score_block_rounds_to_whole_numbers(tmp_path, predictions_dir, history_path):
    readme = _readme(tmp_path)
    _save_history(history_path, [_scored_race(22, "Qatar Grand Prix", -0.4, -12.6)])

    update_readme(readme, predictions_dir, history_path)

    assert "| Average (1 race) | 0 | -13 |" in readme.read_text(encoding="utf-8")


# --- Markers ---


def _with_blocks(prediction_block, score_block):
    return ["# Titel", *prediction_block, "", *score_block]


VALID_PREDICTION = [README_START, PLACEHOLDER, README_END]
VALID_SCORE = [SCORE_START, SCORE_PLACEHOLDER, SCORE_END]


@pytest.mark.parametrize(
    "lines",
    [
        ["# Without blocks"],
        _with_blocks([], VALID_SCORE),
        _with_blocks([README_START, README_END, README_START, README_END], VALID_SCORE),
        _with_blocks([README_END, README_START], VALID_SCORE),
        _with_blocks(VALID_PREDICTION, []),
        _with_blocks(VALID_PREDICTION, [SCORE_START, SCORE_END, SCORE_START, SCORE_END]),
        _with_blocks(VALID_PREDICTION, [SCORE_END, SCORE_START]),
    ],
)
def test_readme_without_exactly_one_of_each_block_is_an_error(
    tmp_path, predictions_dir, history_path, lines
):
    readme = tmp_path / "README.md"
    readme.write_text("\n".join(lines), encoding="utf-8")
    save_prediction(predictions_dir, _prediction())

    with pytest.raises(ReadmeError, match="exactly one block"):
        update_readme(readme, predictions_dir, history_path)


def test_overlapping_blocks_are_an_error(tmp_path, predictions_dir, history_path):
    readme = tmp_path / "README.md"
    readme.write_text(
        "\n".join([README_START, SCORE_START, README_END, SCORE_END]), encoding="utf-8"
    )

    with pytest.raises(ReadmeError, match="overlap"):
        update_readme(readme, predictions_dir, history_path)


@pytest.mark.parametrize(("start", "end"), [(README_START, README_END), (SCORE_START, SCORE_END)])
def test_project_readme_has_both_blocks_once(start, end):
    text = (ROOT / "README.md").read_text(encoding="utf-8")

    assert text.count(start) == 1
    assert text.count(end) == 1
    assert text.index(start) < text.index(end)


def test_cli_readme_reports_a_missing_block(tmp_path, monkeypatch, caplog, history_path):
    readme = tmp_path / "README.md"
    readme.write_text("# Without block\n", encoding="utf-8")
    monkeypatch.setattr(cli, "update_readme", lambda: update_readme(readme, tmp_path, history_path))

    result = CliRunner().invoke(cli.app, ["readme"])

    assert result.exit_code == 1
    assert "exactly one block" in caplog.text


# --- Win chance column (odds) ---

WINS = {"NOR": 0.312, "VER": 0.004, "PIA": 0.0, "LEC": 0.5}
ODDS_TABLE = [
    "| Pos | Driver | Team | Qualifying | Win chance |",
    "|---:|---|---|---:|---:|",
    "| 1 | NOR | mclaren | P2 | 31% |",
    "| 2 | VER | red_bull | P1 | <1% |",
    "| 3 | PIA | mclaren | - | <1% |",
]
ODDS_RESULT_TABLE = [
    "| Pos | Driver | Team | Qualifying | Win chance | Result |",
    "|---:|---|---|---:|---:|---:|",
    "| 1 | NOR | mclaren | P2 | 31% | P5 |",
    "| 2 | VER | red_bull | P1 | <1% | P1 |",
    "| 3 | PIA | mclaren | - | <1% | P3 |",
]


def _with_odds(payload, wins=WINS):
    """`payload` with the four probability fields per driver; only the win chance varies."""
    rows = [
        {
            **row,
            "win_probability": wins[row["driver_code"]],
            "podium_probability": 0.9,
            "top10_probability": 1.0,
            "not_classified_probability": 0.1,
        }
        for row in payload["predictions"]
    ]
    return {**payload, "predictions": rows}


def test_readme_shows_the_win_chance_after_qualifying_when_the_prediction_has_odds(
    tmp_path, predictions_dir, history_path
):
    readme = _readme(tmp_path)
    save_prediction(predictions_dir, _with_odds(_prediction()))

    assert update_readme(readme, predictions_dir, history_path) is True

    assert _table(readme) == ODDS_TABLE
    assert "LEC" not in readme.read_text(encoding="utf-8")


def test_win_chance_column_comes_before_the_result_once_the_race_is_scored(
    tmp_path, predictions_dir, history_path
):
    readme = _readme(tmp_path)
    save_prediction(predictions_dir, _with_odds(_prediction()))
    update_readme(readme, predictions_dir, history_path)
    assert _table(readme) == ODDS_TABLE

    _save_history(history_path, [QATAR_RESULT])

    assert update_readme(readme, predictions_dir, history_path) is True
    assert _table(readme) == ODDS_RESULT_TABLE
    # Nothing new: no rewrite.
    assert update_readme(readme, predictions_dir, history_path) is False


def test_table_without_odds_has_no_win_chance_column_also_with_a_result(
    tmp_path, predictions_dir, history_path
):
    readme = _readme(tmp_path)
    save_prediction(predictions_dir, _prediction())
    _save_history(history_path, [QATAR_RESULT])

    update_readme(readme, predictions_dir, history_path)

    assert _table(readme) == RESULT_TABLE
    assert "Win chance" not in readme.read_text(encoding="utf-8")


@pytest.mark.parametrize(
    ("probability", "label"),
    [(0.0, "<1%"), (0.0049, "<1%"), (0.005, "1%"), (0.499, "50%"), (0.994, "99%"), (1.0, "100%")],
)
def test_win_chance_is_shown_in_whole_percents_with_a_label_below_one_percent(probability, label):
    payload = _with_odds(_prediction(), {**WINS, "NOR": probability})

    lines = format_top(payload, "link.json")

    assert lines[4] == f"| 1 | NOR | mclaren | P2 | {label} |"
