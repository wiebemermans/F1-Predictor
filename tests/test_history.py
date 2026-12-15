"""Pre-race predictions against the result: `f1 evaluate` and prediction_history.json."""

import json
import logging
from functools import partial

import pandas as pd
import pytest
from helpers import save_prediction
from typer.testing import CliRunner

from f1_predictor import cli
from f1_predictor.evaluation.history import (
    evaluate_predictions,
    format_history,
    format_race,
    score_prediction,
    write_prediction_history,
)
from f1_predictor.evaluation.metrics import position_score
from f1_predictor.output import write_json

RUN = {"git_commit": "abc"}


def _prediction(
    season: int,
    round_: int,
    order: list[str],
    quali: dict[str, int | None],
    result_known: bool = False,
    model: str = "xgb_ranker_d2_n50_all",
) -> dict:
    """A prediction as `f1 predict` saves it (only the fields that count)."""
    return {
        "schema_version": 1,
        "generated_at": f"{season}-03-0{round_}T18:17:00+00:00",
        "race": {"season": season, "round": round_, "race_name": f"Race {round_}"},
        "result_known": result_known,
        "model": {"name": model},
        "predictions": [
            {
                "predicted_position": position,
                "driver_id": driver,
                "driver_code": driver.upper(),
                "constructor_id": "team",
                "quali_position": quali[driver],
            }
            for position, driver in enumerate(order, start=1)
        ],
        "run": RUN,
    }


def _result(
    season: int,
    round_: int,
    order: list[str],
    texts: list[str] | None = None,
    statuses: list[str] | None = None,
) -> pd.DataFrame:
    """A result in official order; by default everyone is classified ("Finished")."""
    positions = range(1, len(order) + 1)
    return pd.DataFrame(
        {
            "season": season,
            "round": round_,
            "driver_id": order,
            "finish_position": positions,
            "position_text": texts or [str(position) for position in positions],
            "status": statuses or ["Finished"] * len(order),
        }
    )


def _raw_dir(tmp_path, results: list[pd.DataFrame]):
    raw_dir = tmp_path / "raw"
    raw_dir.mkdir()
    pd.concat(results, ignore_index=True).to_parquet(raw_dir / "results_2026.parquet")
    return raw_dir


QUALI = {"a": 1, "b": 2, "c": 3, "d": 4}


def test_score_prediction_uses_only_drivers_in_prediction_and_result():
    # Predicted b, a, c, d (qualifying a, b, c, d); result b, a, e, c. d dropped out before the
    # race, e drove without a qualifying result: only a, b and c count, renumbered to 1..3.
    prediction = _prediction(2026, 1, ["b", "a", "c", "d"], QUALI)

    scored = score_prediction(prediction, _result(2026, 1, ["b", "a", "e", "c"]))

    assert scored["drivers_scored"] == 3
    assert scored["not_in_result"] == ["d"]
    assert scored["not_in_prediction"] == ["e"]
    model = scored["scores"]["prediction"]
    assert model["mae_positions"] == pytest.approx(0.0)
    assert model["spearman"] == pytest.approx(1.0)
    assert (model["winner_hit"], model["podium_overlap"]) == (1, 3)
    # Qualifying order a, b, c against official b, a, c (c was P4, but e does not count).
    reference = scored["scores"]["qualifying_position"]
    assert reference["mae_positions"] == pytest.approx(2 / 3)
    assert reference["spearman"] == pytest.approx(0.5)
    assert (reference["winner_hit"], reference["podium_overlap"]) == (0, 3)
    # Position score: MAE 0 for the model, 2/3 against MAE_random 8/9 for qualifying.
    assert model["position_score"] == pytest.approx(100.0)
    assert reference["position_score"] == pytest.approx(25.0)
    assert scored["not_classified"] == []
    # The rows show the real positions, not the renumbered ones, plus the rank within the
    # classified drivers.
    rows = {row["driver_id"]: row for row in scored["drivers"]}
    assert rows["c"]["finish_position"] == 4
    assert (
        rows["c"]["classified_predicted_rank"],
        rows["c"]["classified_finish_rank"],
        rows["c"]["classified_error"],
    ) == (3, 3, 0)
    assert [row["driver_id"] for row in scored["drivers"]] == ["b", "a", "c"]


def test_score_prediction_keeps_the_odds_of_a_prediction_with_odds():
    prediction = _prediction(2026, 1, ["a", "b"], QUALI)
    odds = {
        "a": (0.6, 0.9, 1.0, 0.1),
        "b": (0.4, 0.8, 1.0, 0.1),
    }
    for row in prediction["predictions"]:
        win, podium, top10, not_classified = odds[row["driver_id"]]
        row.update(
            win_probability=win,
            podium_probability=podium,
            top10_probability=top10,
            not_classified_probability=not_classified,
        )

    with_odds = score_prediction(prediction, _result(2026, 1, ["b", "a"]))
    without_odds = score_prediction(
        _prediction(2026, 1, ["a", "b"], QUALI), _result(2026, 1, ["b", "a"])
    )

    rows = {row["driver_id"]: row for row in with_odds["drivers"]}
    assert rows["a"]["win_probability"] == pytest.approx(0.6)
    assert rows["b"]["podium_probability"] == pytest.approx(0.8)
    assert rows["b"]["not_classified_probability"] == pytest.approx(0.1)
    # A prediction from before the odds gets no odds fields, not empty ones.
    assert all("win_probability" not in row for row in without_odds["drivers"])
    assert with_odds["scores"] == without_odds["scores"]


def test_score_prediction_scores_only_classified_finishers():
    # Predicted a, c, b, d (qualifying a, b, c, d); a retired and is last in the
    # result ("R"). The position score counts only b, c and d: result b, c, d.
    prediction = _prediction(2026, 1, ["a", "c", "b", "d"], QUALI)
    result = _result(
        2026, 1, ["b", "c", "d", "a"], texts=["1", "2", "3", "R"],
        statuses=["Finished", "Finished", "Lapped", "Retired"],
    )  # fmt: skip

    scored = score_prediction(prediction, result)

    assert scored["not_classified"] == ["a"]
    model = scored["scores"]["prediction"]
    reference = scored["scores"]["qualifying_position"]
    # Model: c, b, d against b, c, d -> deviations 1, 1, 0. Qualifying: b, c, d -> perfect.
    assert model["position_score"] == pytest.approx(position_score(2 / 3, 3))
    assert model["position_score"] == pytest.approx(25.0)
    assert reference["position_score"] == pytest.approx(100.0)
    # The ordinary metrics do count the retirement, at the official position.
    assert model["mae_positions"] == pytest.approx(1.5)
    assert reference["mae_positions"] == pytest.approx(1.5)
    rows = {row["driver_id"]: row for row in scored["drivers"]}
    assert rows["a"]["classified_predicted_rank"] is None
    assert rows["a"]["classified_error"] is None
    assert rows["a"]["status"] == "Retired"
    assert (rows["c"]["classified_predicted_rank"], rows["c"]["classified_finish_rank"]) == (1, 2)
    assert rows["c"]["classified_error"] == 1
    errors = [abs(row["classified_error"]) for row in scored["drivers"] if row["driver_id"] != "a"]
    assert position_score(sum(errors) / len(errors), len(errors)) == model["position_score"]


def test_score_prediction_excludes_a_disqualification_with_a_numeric_position_text():
    # d was classified 4th and then disqualified; the source keeps "4" as text.
    prediction = _prediction(2026, 1, ["d", "a", "b", "c"], QUALI)
    result = _result(
        2026, 1, ["a", "b", "c", "d"],
        statuses=["Finished", "Finished", "Finished", "Disqualified"],
    )  # fmt: skip

    scored = score_prediction(prediction, result)

    assert scored["not_classified"] == ["d"]
    assert scored["scores"]["prediction"]["position_score"] == pytest.approx(100.0)


def test_score_prediction_with_mostly_retirements_has_no_position_score():
    prediction = _prediction(2026, 1, ["a", "b", "c"], QUALI)
    result = _result(2026, 1, ["a", "b", "c"], texts=["1", "R", "R"])

    scored = score_prediction(prediction, result)

    assert scored["scores"]["prediction"]["position_score"] is None
    assert scored["scores"]["qualifying_position"]["position_score"] is None
    assert scored["not_classified"] == ["b", "c"]


def test_score_prediction_without_common_drivers_returns_none(caplog):
    prediction = _prediction(2026, 1, ["a", "b"], QUALI)

    assert score_prediction(prediction, _result(2026, 1, ["x", "y"])) is None
    assert "No driver is in both" in caplog.text


def test_evaluate_predictions_scores_only_pre_race_predictions_with_a_result(tmp_path, caplog):
    caplog.set_level(logging.INFO)
    raw_dir = _raw_dir(tmp_path, [_result(2026, 1, ["a", "b", "c"]), _result(2026, 2, ["c"])])
    predictions_dir = tmp_path / "predictions"
    save_prediction(predictions_dir, _prediction(2026, 1, ["b", "a", "c"], QUALI))
    save_prediction(predictions_dir, _prediction(2026, 2, ["c"], QUALI, result_known=True))
    save_prediction(predictions_dir, _prediction(2026, 3, ["a", "b"], QUALI))  # not run yet
    (predictions_dir / "2026-04.json").write_text("{broken", encoding="utf-8")
    write_json(predictions_dir / "latest.json", _prediction(2026, 3, ["a", "b"], QUALI))

    payload = evaluate_predictions(predictions_dir, raw_dir, run=RUN)

    assert [entry["race"]["round"] for entry in payload["races"]] == [1]
    entry = payload["races"][0]
    assert entry["model"] == "xgb_ranker_d2_n50_all"
    assert entry["prediction_generated_at"] == "2026-03-01T18:17:00+00:00"
    assert payload["reference"] == "qualifying_position"
    summary = {row["model"]: row for row in payload["summary"]}
    assert summary["prediction"]["races"] == 1
    # Predicted b, a, c; the qualifying order a, b, c was exactly right here.
    assert summary["prediction"]["delta_mae"] == pytest.approx(2 / 3)
    assert payload["run"] == RUN
    assert "2026 round 3: no result" in caplog.text
    assert "not valid JSON" in caplog.text


def test_evaluate_predictions_keeps_each_prediction_model_name(tmp_path):
    raw_dir = _raw_dir(tmp_path, [_result(2026, 1, ["a", "b"]), _result(2026, 2, ["b", "a"])])
    predictions_dir = tmp_path / "predictions"
    save_prediction(predictions_dir, _prediction(2026, 1, ["a", "b"], QUALI, model="old_model"))
    save_prediction(predictions_dir, _prediction(2026, 2, ["a", "b"], QUALI, model="new_model"))

    payload = evaluate_predictions(predictions_dir, raw_dir, run=RUN)

    assert [entry["model"] for entry in payload["races"]] == ["old_model", "new_model"]
    summary = {row["model"]: row for row in payload["summary"]}
    assert summary["prediction"]["races"] == 2
    assert summary["prediction"]["winner_hit"] == pytest.approx(0.5)


def test_history_without_evaluated_races_is_still_written(tmp_path):
    raw_dir = _raw_dir(tmp_path, [_result(2026, 1, ["a", "b"])])
    output_path = tmp_path / "out" / "prediction_history.json"

    payload = evaluate_predictions(tmp_path / "no_predictions", raw_dir, run=RUN)
    write_prediction_history(payload, output_path)

    saved = json.loads(output_path.read_text(encoding="utf-8"))
    assert saved["races"] == []
    assert saved["summary"] == []
    assert format_history(saved).startswith("No pre-race predictions")


def test_unchanged_history_is_not_rewritten(tmp_path):
    raw_dir = _raw_dir(tmp_path, [_result(2026, 1, ["a", "b"])])
    predictions_dir = tmp_path / "predictions"
    save_prediction(predictions_dir, _prediction(2026, 1, ["a", "b"], QUALI))
    output_path = tmp_path / "prediction_history.json"
    write_prediction_history(evaluate_predictions(predictions_dir, raw_dir, run=RUN), output_path)
    before = output_path.stat().st_mtime_ns

    later = evaluate_predictions(predictions_dir, raw_dir, run={"git_commit": "def"})
    write_prediction_history({**later, "generated_at": "2099-01-01T00:00:00+00:00"}, output_path)

    assert output_path.stat().st_mtime_ns == before


def test_format_history_lists_each_race_and_the_average(tmp_path):
    raw_dir = _raw_dir(tmp_path, [_result(2026, 1, ["b", "a", "c"])])
    predictions_dir = tmp_path / "predictions"
    save_prediction(predictions_dir, _prediction(2026, 1, ["b", "a", "c"], QUALI))

    lines = format_history(evaluate_predictions(predictions_dir, raw_dir, run=RUN)).splitlines()

    assert lines[0] == "Pre-race predictions against the result (1 race)"
    assert lines[2].split() == [
        "2026", "R1", "Race", "1", "0.00", "0.67", "100", "25", "hit", "3/3"
    ]  # fmt: skip
    assert lines[-2].startswith("Average: MAE 0.00 against 0.67")
    assert lines[-1] == (
        "Average: position score 100 against 25 for the qualifying order (1 race with a score)"
    )


def test_summary_averages_position_score_only_over_races_with_a_score(tmp_path):
    raw_dir = _raw_dir(
        tmp_path,
        [
            _result(2026, 1, ["a", "b", "c"], texts=["1", "R", "R"]),  # k = 1: no score
            _result(2026, 2, ["b", "a", "c"]),
        ],
    )
    predictions_dir = tmp_path / "predictions"
    save_prediction(predictions_dir, _prediction(2026, 1, ["a", "b", "c"], QUALI))
    save_prediction(predictions_dir, _prediction(2026, 2, ["b", "a", "c"], QUALI))

    payload = evaluate_predictions(predictions_dir, raw_dir, run=RUN)

    summary = {row["model"]: row for row in payload["summary"]}
    assert summary["prediction"]["races"] == 2
    assert summary["prediction"]["position_score"] == pytest.approx(100.0)
    assert summary["qualifying_position"]["position_score"] == pytest.approx(25.0)
    lines = format_history(payload).splitlines()
    assert lines[2].split()[6:8] == ["-", "-"]
    assert lines[-1].endswith("(1 race with a score)")


def test_format_race_shows_each_classified_driver_and_the_score():
    prediction = _prediction(2026, 1, ["a", "c", "b", "d"], QUALI)
    result = _result(2026, 1, ["b", "c", "d", "a"], texts=["1", "2", "3", "R"])
    entry = {"race": prediction["race"], **score_prediction(prediction, result)}

    lines = format_race(entry).splitlines()

    assert lines[0] == "2026 R1 Race 1: position score 25 against 100 for the qualifying order"
    assert lines[1].startswith("Places within the 3 classified drivers")
    assert lines[2].split() == ["Driver", "Predicted", "Result", "Difference"]
    assert [line.split() for line in lines[3:6]] == [
        ["C", "1", "2", "+1"],
        ["B", "2", "1", "-1"],
        ["D", "3", "3", "0"],
    ]
    assert lines[6] == "Not classified, does not count: A (R)"


def test_format_race_without_retirements_has_no_not_classified_line():
    prediction = _prediction(2026, 1, ["a", "b"], QUALI)
    result = _result(2026, 1, ["a", "b"])
    entry = {"race": prediction["race"], **score_prediction(prediction, result)}

    assert "Not classified" not in format_race(entry)


def test_cli_evaluate_writes_history_and_prints_table(tmp_path, monkeypatch):
    raw_dir = _raw_dir(tmp_path, [_result(2026, 1, ["a", "b"])])
    predictions_dir = tmp_path / "predictions"
    save_prediction(predictions_dir, _prediction(2026, 1, ["a", "b"], QUALI))
    output_path = tmp_path / "prediction_history.json"
    monkeypatch.setattr(
        cli,
        "evaluate_predictions",
        partial(evaluate_predictions, predictions_dir=predictions_dir, data_dir=raw_dir),
    )
    monkeypatch.setattr(
        cli, "write_prediction_history", partial(write_prediction_history, output_path=output_path)
    )

    result = CliRunner().invoke(cli.app, ["evaluate"])

    assert result.exit_code == 0, result.output
    assert result.stdout.startswith("Pre-race predictions against the result (1 race)")
    assert "Average: position score 100 against 100" in result.stdout
    assert "Driver   Predicted   Result Difference" in result.stdout
    saved = json.loads(output_path.read_text(encoding="utf-8"))
    assert saved["run"]["config"]["model"]["final"] == "xgb_ranker"
