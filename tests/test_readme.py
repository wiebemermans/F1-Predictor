"""De twee blokken in README.md (`f1 readme`): de voorspelde top 3 en de positiescore."""

import logging

import pytest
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
    latest_pre_race_prediction,
    update_readme,
)

PLACEHOLDER = "Nog geen voorspelling."
SCORE_PLACEHOLDER = "Nog geen gescoorde race."
DRIVERS = [  # (code, team, kwalificatie) in voorspelde volgorde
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
        # Bewust niet op volgorde: de top 3 volgt `predicted_position`.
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


def _save(predictions_dir, payload):
    race = payload["race"]
    write_json(predictions_dir / f"{race['season']}-{race['round']:02d}.json", payload)


def _scored_race(round_, name, model_score, reference_score):
    """Een race uit prediction_history.json, met alleen de velden die het scoreblok leest."""
    return {
        "race": {"season": 2026, "round": round_, "race_name": name},
        "scores": {
            "prediction": {"mae_positions": 3.0, "position_score": model_score},
            "qualifying_position": {"mae_positions": 3.5, "position_score": reference_score},
        },
    }


QATAR = _scored_race(22, "Qatar Grand Prix", 59.4, 51.2)
ABU_DHABI = _scored_race(23, "Abu Dhabi Grand Prix", 48.0, 55.0)


def _save_history(history_path, races):
    write_json(history_path, {"schema_version": 1, "summary": [], "races": races})


@pytest.fixture
def predictions_dir(tmp_path):
    return tmp_path / "output" / "predictions"


@pytest.fixture
def history_path(tmp_path):
    # Altijd een eigen pad: anders leest update_readme de echte historiek van de repo.
    return tmp_path / "output" / "prediction_history.json"


def _block(text, start, end):
    return text[text.index(start) : text.index(end)]


def test_readme_shows_the_top_three_with_a_link_to_the_json(
    tmp_path, predictions_dir, history_path
):
    readme = _readme(tmp_path)
    _save(predictions_dir, _prediction())

    assert update_readme(readme, predictions_dir, history_path) is True

    text = readme.read_text(encoding="utf-8")
    block = _block(text, README_START, README_END)
    assert "**Qatar Grand Prix 2026** (ronde 22, race op 2026-11-29)" in block
    assert "`xgb_ranker`" in block
    assert "| 1 | NOR | mclaren | P2 |" in block
    assert "| 2 | VER | red_bull | P1 |" in block
    assert "| 3 | PIA | mclaren | - |" in block  # zonder kwalificatieresultaat
    assert "LEC" not in block
    assert "[Volledige voorspelling](output/predictions/2026-22.json)" in block
    assert PLACEHOLDER not in text
    # Zonder historiek blijft het scoreblok staan, net als de rest van de README.
    assert SCORE_PLACEHOLDER in text
    assert text.startswith("# F1 Predictor\n\n")
    assert text.endswith(f"{SCORE_END}\n\n## Verder\n")


def test_readme_is_not_rewritten_without_news(tmp_path, predictions_dir, history_path, caplog):
    caplog.set_level(logging.INFO)
    readme = _readme(tmp_path)
    _save(predictions_dir, _prediction())
    _save_history(history_path, [QATAR])
    update_readme(readme, predictions_dir, history_path)
    before = readme.stat().st_mtime_ns

    # Een latere run met een herschreven voorspelling: alleen tijdstip, herkomst en
    # posities buiten de top 3 verschillen. De historiek is ongewijzigd.
    later = _prediction(drivers=[*DRIVERS[:3], ("HAM", "ferrari", 4)])
    later["generated_at"] = "2026-11-28T21:17:00+00:00"
    _save(predictions_dir, later)

    assert update_readme(readme, predictions_dir, history_path) is False
    assert readme.stat().st_mtime_ns == before
    assert "niet herschreven" in caplog.text


def test_a_new_grand_prix_replaces_the_top_three(tmp_path, predictions_dir, history_path):
    readme = _readme(tmp_path)
    _save(predictions_dir, _prediction())
    update_readme(readme, predictions_dir, history_path)
    _save(predictions_dir, _prediction(round_=23, name="Abu Dhabi Grand Prix"))

    assert update_readme(readme, predictions_dir, history_path) is True

    text = readme.read_text(encoding="utf-8")
    assert "Abu Dhabi Grand Prix 2026" in text
    assert "Qatar" not in text
    assert text.count(README_START) == text.count(README_END) == 1


def test_a_corrected_pre_race_prediction_with_another_top_three_is_shown(
    tmp_path, predictions_dir, history_path
):
    readme = _readme(tmp_path)
    _save(predictions_dir, _prediction())
    update_readme(readme, predictions_dir, history_path)
    # Bv. een diskwalificatie in de kwalificatie, nog vóór de race.
    _save(predictions_dir, _prediction(drivers=[DRIVERS[1], DRIVERS[0], DRIVERS[3]]))

    assert update_readme(readme, predictions_dir, history_path) is True
    assert "| 1 | VER | red_bull | P1 |" in readme.read_text(encoding="utf-8")


def test_retrospective_predictions_are_skipped(tmp_path, predictions_dir):
    _save(predictions_dir, _prediction(round_=21, name="Las Vegas Grand Prix"))
    _save(predictions_dir, _prediction(known=True))

    path, payload = latest_pre_race_prediction(predictions_dir)

    assert path.name == "2026-21.json"
    assert payload["race"]["race_name"] == "Las Vegas Grand Prix"


def test_without_a_pre_race_prediction_or_history_the_readme_is_untouched(
    tmp_path, predictions_dir, history_path
):
    readme = _readme(tmp_path)
    before = readme.read_bytes()
    _save(predictions_dir, _prediction(known=True))

    assert update_readme(readme, predictions_dir, history_path) is False
    assert update_readme(readme, tmp_path / "bestaat_niet", history_path) is False
    assert readme.read_bytes() == before


def test_readme_keeps_windows_line_endings(tmp_path, predictions_dir, history_path):
    readme = _readme(tmp_path, newline="\r\n")
    _save(predictions_dir, _prediction())
    _save_history(history_path, [QATAR])

    update_readme(readme, predictions_dir, history_path)

    content = readme.read_bytes()
    assert b"| 1 | NOR | mclaren | P2 |\r\n" in content
    assert b"| Gemiddelde (1 race) | 59 | 51 |\r\n" in content
    assert content.count(b"\n") == content.count(b"\r\n")


# --- Scoreblok ---


def test_readme_shows_the_score_of_the_previous_race_and_the_average(
    tmp_path, predictions_dir, history_path
):
    readme = _readme(tmp_path)
    _save(predictions_dir, _prediction())
    _save_history(history_path, [QATAR, ABU_DHABI])

    assert update_readme(readme, predictions_dir, history_path) is True

    text = readme.read_text(encoding="utf-8")
    block = _block(text, SCORE_START, SCORE_END)
    assert block.splitlines()[1:] == [
        "| Positiescore | Voorspelling | Kwalificatievolgorde |",
        "|---|---:|---:|",
        "| Vorige race: Abu Dhabi Grand Prix 2026 (ronde 23) | 48 | 55 |",
        # (59.4 + 48.0) / 2 = 53.7 en (51.2 + 55.0) / 2 = 53.1
        "| Gemiddelde (2 races) | 54 | 53 |",
        "",
        "[Alle scores per race](output/prediction_history.json)",
    ]
    assert SCORE_PLACEHOLDER not in text
    assert "| 1 | NOR | mclaren | P2 |" in _block(text, README_START, README_END)


def test_score_block_skips_races_without_a_score(tmp_path, predictions_dir, history_path):
    readme = _readme(tmp_path)
    _save_history(history_path, [QATAR, _scored_race(23, "Abu Dhabi Grand Prix", None, None)])

    update_readme(readme, predictions_dir, history_path)

    block = _block(readme.read_text(encoding="utf-8"), SCORE_START, SCORE_END)
    assert "| Vorige race: Qatar Grand Prix 2026 (ronde 22) | 59 | 51 |" in block
    assert "| Gemiddelde (1 race) | 59 | 51 |" in block


@pytest.mark.parametrize(
    "content",
    [
        None,  # geen bestand
        "{kapot",
        {"races": []},
        # Een historiek van vóór de positiescore: geen `position_score`.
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
    assert "Qatar Grand Prix 2026 (ronde 22)" in _block(text, SCORE_START, SCORE_END)


def test_score_block_rounds_to_whole_numbers(tmp_path, predictions_dir, history_path):
    readme = _readme(tmp_path)
    _save_history(history_path, [_scored_race(22, "Qatar Grand Prix", -0.4, -12.6)])

    update_readme(readme, predictions_dir, history_path)

    assert "| Gemiddelde (1 race) | 0 | -13 |" in readme.read_text(encoding="utf-8")


# --- Markeringen ---


def _with_blocks(prediction_block, score_block):
    return ["# Titel", *prediction_block, "", *score_block]


VALID_PREDICTION = [README_START, PLACEHOLDER, README_END]
VALID_SCORE = [SCORE_START, SCORE_PLACEHOLDER, SCORE_END]


@pytest.mark.parametrize(
    "lines",
    [
        ["# Zonder blokken"],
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
    _save(predictions_dir, _prediction())

    with pytest.raises(ReadmeError, match="precies één blok"):
        update_readme(readme, predictions_dir, history_path)


def test_overlapping_blocks_are_an_error(tmp_path, predictions_dir, history_path):
    readme = tmp_path / "README.md"
    readme.write_text(
        "\n".join([README_START, SCORE_START, README_END, SCORE_END]), encoding="utf-8"
    )

    with pytest.raises(ReadmeError, match="overlappen"):
        update_readme(readme, predictions_dir, history_path)


@pytest.mark.parametrize(("start", "end"), [(README_START, README_END), (SCORE_START, SCORE_END)])
def test_project_readme_has_both_blocks_once(start, end):
    text = (ROOT / "README.md").read_text(encoding="utf-8")

    assert text.count(start) == 1
    assert text.count(end) == 1
    assert text.index(start) < text.index(end)


def test_cli_readme_reports_a_missing_block(tmp_path, monkeypatch, caplog, history_path):
    readme = tmp_path / "README.md"
    readme.write_text("# Zonder blok\n", encoding="utf-8")
    monkeypatch.setattr(cli, "update_readme", lambda: update_readme(readme, tmp_path, history_path))

    result = CliRunner().invoke(cli.app, ["readme"])

    assert result.exit_code == 1
    assert "precies één blok" in caplog.text
