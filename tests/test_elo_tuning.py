"""The Elo tuning stage (`f1 tune --elo-only`): grid, fast scorer, stage run, rule and CLI."""

import logging
from functools import partial

import numpy as np
import pandas as pd
import pytest
from helpers import write_raw_dir
from typer.testing import CliRunner

from f1_predictor import cli
from f1_predictor.config import load_config
from f1_predictor.data.load import load_all_results
from f1_predictor.evaluation.backtest import run_backtest
from f1_predictor.evaluation.elo_tuning import (
    ELO_K_FACTORS,
    ELO_REVERSIONS,
    PARAMETER_COLUMNS,
    TUNING_COLUMNS,
    EloBacktest,
    _log_choice,
    elo_candidates,
    elo_name,
    run_elo_tuning,
    select_elo,
)
from f1_predictor.evaluation.metrics import METRIC_COLUMNS
from f1_predictor.evaluation.model_selection import summarize_backtest
from f1_predictor.features.elo import EloParams
from f1_predictor.models.baselines import QualifyingPositionBaseline
from f1_predictor.models.elo import EloPredictor

MIN_TRAIN_RACES = 3
PARAMETER_SETS = [
    EloParams(32.0, 32.0, 0.25, 0.25),
    EloParams(8.0, 128.0, 0.0, 0.5),
    EloParams(128.0, 8.0, 0.5, 0.0),
    EloParams(64.0, 16.0, 0.25, 0.0),
]
SMALL_GRID = [PARAMETER_SETS[0], PARAMETER_SETS[1], PARAMETER_SETS[2]]


def _synthetic(seasons=(2019, 2020, 2021), rounds: int = 5, seed: int = 0) -> pd.DataFrame:
    """Raw-like results with a changing field, retirements, disqualifications and renamed teams.

    Race 2 of 2020 has a single classified driver (no position score). Team ids change per season
    (also at the Racing Point -> Aston Martin rename), so the ratings really move between seasons.
    """
    rng = np.random.default_rng(seed)
    pool = [f"d{index}" for index in range(8)]
    frames = []
    for season in seasons:
        team_ids = ["alpha", "racing_point" if season < 2021 else "aston_martin", "beta"]
        team_of = {driver: team_ids[rng.integers(len(team_ids))] for driver in pool}
        for round_ in range(1, rounds + 1):
            size = int(rng.integers(4, len(pool) + 1))
            field = sorted(rng.choice(pool, size=size, replace=False))
            finish = rng.permutation(size) + 1
            quali = rng.permutation(size) + 1
            draw = rng.random(size)
            retired = draw < 0.25
            disqualified = draw > 0.9
            if (season, round_) == (2020, 2):
                retired, disqualified = finish != 1, np.zeros(size, dtype=bool)
            frames.append(
                pd.DataFrame(
                    {
                        "season": season,
                        "round": round_,
                        "race_name": f"Race {season}-{round_}",
                        "driver_id": field,
                        "constructor_id": [team_of[driver] for driver in field],
                        "quali_position": pd.array(quali, dtype="Int64"),
                        "finish_position": finish,
                        "position_text": np.where(
                            disqualified, "D", np.where(retired, "R", finish.astype(str))
                        ),
                        "status": np.where(
                            disqualified, "Disqualified", np.where(retired, "Retired", "Finished")
                        ),
                        "points": 0.0,
                        "sprint_points": 0.0,
                    }
                )
            )
    return pd.concat(frames, ignore_index=True)


def _slow(data: pd.DataFrame, params: EloParams, min_train_races: int) -> pd.DataFrame:
    """The reference: the backtest of the real predictor, one fit per fold."""
    return run_backtest(
        data, {elo_name(params): partial(EloPredictor, params)}, min_train_races=min_train_races
    )


# --- The grid ---


def test_the_grid_has_225_unique_candidates_in_a_fixed_order():
    candidates = elo_candidates()

    assert len(candidates) == 5 * 5 * 3 * 3 == 225
    assert len(set(candidates)) == 225
    assert len({elo_name(params) for params in candidates}) == 225
    assert candidates == elo_candidates()
    for params in candidates:
        assert params.k_driver in ELO_K_FACTORS
        assert params.k_team in ELO_K_FACTORS
        assert params.reversion_driver in ELO_REVERSIONS
        assert params.reversion_team in ELO_REVERSIONS
    # `k_driver` varies slowest, `reversion_team` fastest.
    assert candidates[0] == EloParams(8.0, 8.0, 0.0, 0.0)
    assert candidates[1] == EloParams(8.0, 8.0, 0.0, 0.25)
    assert candidates[3] == EloParams(8.0, 8.0, 0.25, 0.0)
    assert candidates[9] == EloParams(8.0, 16.0, 0.0, 0.0)
    assert candidates[-1] == EloParams(128.0, 128.0, 0.5, 0.5)
    assert ELO_K_FACTORS == (8, 16, 32, 64, 128)
    assert ELO_REVERSIONS == (0.0, 0.25, 0.5)


def test_the_model_name_has_a_fixed_format_and_is_not_the_baseline_name():
    assert elo_name(EloParams(32.0, 16.0, 0.25, 0.0)) == "elo_kd32_kt16_rd0.25_rt0"
    assert elo_name(EloParams(128, 8, 0.5, 1)) == "elo_kd128_kt8_rd0.5_rt1"
    assert "elo" not in {elo_name(params) for params in elo_candidates()}


# --- The fast scorer ---


@pytest.mark.parametrize(
    ("params", "min_train_races"),
    [(params, (0, MIN_TRAIN_RACES)[index % 2]) for index, params in enumerate(PARAMETER_SETS)],
)
def test_the_fast_scorer_equals_the_backtest_of_the_predictor(params, min_train_races):
    data = _synthetic()

    fast = EloBacktest(data, min_train_races).score(params)
    slow = _slow(data, params, min_train_races)

    assert len(fast) == 15 - min_train_races
    assert fast["position_score"].isna().any()  # the race with a single classified driver
    pd.testing.assert_frame_equal(fast, slow, check_exact=True)


def test_the_fast_scorer_does_not_depend_on_the_row_order_or_the_index():
    data = _synthetic()
    shuffled = data.sample(frac=1, random_state=1)
    shuffled.index = 100 + 7 * np.arange(len(shuffled))
    params = PARAMETER_SETS[1]

    fast = EloBacktest(shuffled, MIN_TRAIN_RACES).score(params)

    pd.testing.assert_frame_equal(fast, _slow(shuffled, params, MIN_TRAIN_RACES), check_exact=True)
    pd.testing.assert_frame_equal(fast, _slow(data, params, MIN_TRAIN_RACES), check_exact=True)


def test_the_fast_scorer_breaks_ties_on_the_driver_id():
    # Before the first race all ratings are equal: the order is alphabetical on driver_id.
    data = _synthetic().sort_values(["season", "round", "driver_id"], ascending=False)

    fast = EloBacktest(data, 0).score(PARAMETER_SETS[0])

    pd.testing.assert_frame_equal(fast, _slow(data, PARAMETER_SETS[0], 0), check_exact=True)


def test_the_scorer_rejects_too_few_races():
    with pytest.raises(ValueError, match="Insufficient races"):
        EloBacktest(_synthetic(rounds=1), min_train_races=3)


# --- The stage run ---


def test_run_elo_tuning_scores_the_candidates_and_writes_the_summary(tmp_path, caplog):
    caplog.set_level(logging.INFO)
    raw_dir = write_raw_dir(tmp_path, [2020, 2021], rounds=5, retirements=True)
    output = tmp_path / "out" / "elo_tuning.csv"

    tuning = run_elo_tuning(raw_dir, output, MIN_TRAIN_RACES, candidates=SMALL_GRID)

    assert list(tuning.columns) == TUNING_COLUMNS
    assert TUNING_COLUMNS == [
        "model",
        "k_driver",
        "k_team",
        "reversion_driver",
        "reversion_team",
        "races",
        *METRIC_COLUMNS,
        "delta_mae",
        "delta_mae_se",
    ]
    assert tuning["model"].tolist() == [elo_name(params) for params in SMALL_GRID]
    assert (tuning["races"] == 10 - MIN_TRAIN_RACES).all()
    assert tuning[PARAMETER_COLUMNS].values.tolist() == [
        [params.k_driver, params.k_team, params.reversion_driver, params.reversion_team]
        for params in SMALL_GRID
    ]
    # Written atomically to the given path, in full precision.
    assert not output.with_suffix(".csv.tmp").exists()
    pd.testing.assert_frame_equal(pd.read_csv(output), tuning, check_dtype=False)
    assert "Scored 3/3 Elo candidates" in caplog.text
    assert "elapsed" in caplog.text
    assert "Elo rule:" in caplog.text


def test_run_elo_tuning_means_and_paired_difference_match_the_slow_backtest(tmp_path):
    raw_dir = write_raw_dir(tmp_path, [2020, 2021], rounds=5, retirements=True)
    data = load_all_results(raw_dir)

    tuning = run_elo_tuning(raw_dir, tmp_path / "t.csv", MIN_TRAIN_RACES, candidates=SMALL_GRID)

    results = run_backtest(
        data,
        {
            "qualifying_position": QualifyingPositionBaseline,
            **{elo_name(params): partial(EloPredictor, params) for params in SMALL_GRID},
        },
        min_train_races=MIN_TRAIN_RACES,
    )
    expected = summarize_backtest(results).iloc[1:].reset_index(drop=True)
    columns = ["model", "races", *METRIC_COLUMNS, "delta_mae", "delta_mae_se"]
    pd.testing.assert_frame_equal(tuning[columns], expected[columns], check_exact=True)
    assert tuning["delta_mae_se"].notna().all()


def test_run_elo_tuning_only_uses_the_seasons_up_to_last_season(tmp_path):
    # The first two seasons of both folders are identical (one generator, in season order).
    with_holdout = write_raw_dir(tmp_path, [2020, 2021, 2022], rounds=5, name="with_holdout")
    validation_only = write_raw_dir(tmp_path, [2020, 2021], rounds=5, name="validation_only")
    path = tmp_path / "t.csv"

    filtered = run_elo_tuning(with_holdout, path, MIN_TRAIN_RACES, 2021, candidates=SMALL_GRID)
    only = run_elo_tuning(validation_only, path, MIN_TRAIN_RACES, 2021, candidates=SMALL_GRID)
    everything = run_elo_tuning(with_holdout, path, MIN_TRAIN_RACES, 2022, candidates=SMALL_GRID)

    assert (filtered["races"] == 7).all()
    pd.testing.assert_frame_equal(filtered, only)
    assert (everything["races"] == 12).all()
    assert not filtered["mae_positions"].equals(everything["mae_positions"])


def test_run_elo_tuning_scores_the_whole_grid_by_default(tmp_path):
    raw_dir = write_raw_dir(tmp_path, [2020, 2021], rounds=2, n_drivers=4)
    output = tmp_path / "elo_tuning.csv"

    tuning = run_elo_tuning(raw_dir, output, min_train_races=2)

    assert len(tuning) == 225
    assert len(pd.read_csv(output)) == 225
    assert tuning["model"].is_unique
    assert {tuple(row) for row in tuning[PARAMETER_COLUMNS].values.tolist()} == {
        (params.k_driver, params.k_team, params.reversion_driver, params.reversion_team)
        for params in elo_candidates()
    }
    assert (tuning["races"] == 2).all()
    # The rule can be applied to what the stage wrote.
    assert select_elo(pd.read_csv(output)) in elo_candidates()


def test_run_elo_tuning_rejects_no_or_repeated_candidates(tmp_path):
    raw_dir = write_raw_dir(tmp_path, [2020, 2021], rounds=3)

    for candidates in ([], [SMALL_GRID[0], SMALL_GRID[0]]):
        with pytest.raises(ValueError, match="at least one candidate"):
            run_elo_tuning(raw_dir, tmp_path / "t.csv", 2, candidates=candidates)

    assert not (tmp_path / "t.csv").exists()


def test_run_elo_tuning_without_data_raises_file_not_found(tmp_path):
    with pytest.raises(FileNotFoundError):
        run_elo_tuning(tmp_path / "no_data", tmp_path / "t.csv")


# --- The rule ---


def _summary(better: dict[EloParams, float] | None = None, default: float = 3.0) -> pd.DataFrame:
    """A tuning summary of the whole grid in which `better` have another mean MAE."""
    better = better or {}
    rows = [
        {
            "model": elo_name(params),
            "k_driver": params.k_driver,
            "k_team": params.k_team,
            "reversion_driver": params.reversion_driver,
            "reversion_team": params.reversion_team,
            "races": 100,
            "mae_positions": better.get(params, default),
            "delta_mae": -0.1,
        }
        for params in elo_candidates()
    ]
    return pd.DataFrame(rows)


def test_select_elo_takes_the_lowest_mae():
    best = EloParams(64.0, 16.0, 0.25, 0.5)

    chosen = select_elo(_summary({best: 2.9, EloParams(8.0, 8.0, 0.0, 0.0): 2.95}))

    assert chosen == best
    # The rows of the CSV can come in any order, and in any numeric type.
    shuffled = _summary({best: 2.9}).sample(frac=1, random_state=0)
    assert select_elo(shuffled) == best
    integers = _summary({best: 2.9}).astype({"k_driver": int, "k_team": int})
    assert select_elo(integers) == best


@pytest.mark.parametrize(
    ("worse", "better", "level"),
    [
        # Equal MAE: the smaller number of the first level that differs wins, whatever follows.
        (EloParams(16.0, 8.0, 0.0, 0.0), EloParams(8.0, 128.0, 0.5, 0.5), "k_driver"),
        (EloParams(8.0, 64.0, 0.0, 0.0), EloParams(8.0, 16.0, 0.5, 0.5), "k_team"),
        (EloParams(8.0, 16.0, 0.5, 0.0), EloParams(8.0, 16.0, 0.25, 0.5), "reversion_driver"),
        (EloParams(8.0, 16.0, 0.25, 0.5), EloParams(8.0, 16.0, 0.25, 0.0), "reversion_team"),
    ],
)
def test_select_elo_breaks_a_tie_on_the_smaller_number_per_level(worse, better, level):
    summary = _summary({worse: 2.5, better: 2.5})

    # Also in the reversed order of the candidates: the rule does not rely on the grid order.
    for candidates in (None, elo_candidates()[::-1]):
        assert select_elo(summary, candidates) == better, level


def test_select_elo_compares_the_mae_rounded_to_nine_decimals():
    small, large = EloParams(8.0, 8.0, 0.0, 0.0), EloParams(16.0, 8.0, 0.0, 0.0)

    # A difference of rounding errors is a tie: the smaller number wins, not the lower MAE.
    assert select_elo(_summary({large: 2.5, small: 2.5 + 1e-12})) == small
    # A real difference decides.
    assert select_elo(_summary({large: 2.5, small: 2.5 + 1e-6})) == large


def test_select_elo_rejects_a_summary_that_lacks_candidates():
    summary = _summary()

    with pytest.raises(ValueError, match=r"lacks 1 of 225 candidates"):
        select_elo(summary.iloc[1:])
    with pytest.raises(ValueError, match=r"lacks 220 of 225 candidates.*rerun `f1 tune"):
        select_elo(summary.iloc[:5])
    with pytest.raises(ValueError, match="no MAE"):
        select_elo(summary.assign(mae_positions=np.where(summary.index == 7, np.nan, 3.0)))
    with pytest.raises(ValueError, match="lacks columns"):
        select_elo(summary.drop(columns="reversion_team"))
    with pytest.raises(ValueError, match="more than once"):
        select_elo(pd.concat([summary, summary.iloc[:1]]))


def test_select_elo_ignores_rows_that_are_no_candidate():
    extra = _summary().iloc[:1].assign(k_driver=256.0, mae_positions=1.0)

    assert select_elo(pd.concat([_summary(), extra])) == EloParams(8.0, 8.0, 0.0, 0.0)


def test_select_elo_reads_a_recorded_csv_like_the_one_the_stage_writes(tmp_path):
    best = EloParams(32.0, 64.0, 0.25, 0.0)
    path = tmp_path / "elo_tuning.csv"
    _summary({best: 2.123456789012345}).to_csv(path, index=False)

    assert select_elo(pd.read_csv(path)) == best


@pytest.mark.parametrize(
    ("chosen", "edge"),
    [
        (EloParams(8.0, 32.0, 0.25, 0.25), "k_driver 8"),
        (EloParams(32.0, 8.0, 0.25, 0.25), "k_team 8"),
        (EloParams(128.0, 32.0, 0.25, 0.25), "k_driver 128"),
        (EloParams(32.0, 128.0, 0.25, 0.25), "k_team 128"),
        (EloParams(32.0, 32.0, 0.5, 0.25), "reversion_driver 0.5"),
        (EloParams(32.0, 32.0, 0.25, 0.5), "reversion_team 0.5"),
        (EloParams(8.0, 128.0, 0.5, 0.5), "k_driver 8, k_team 128, reversion_driver 0.5"),
    ],
)
def test_a_choice_at_the_edge_of_the_grid_gives_a_warning(caplog, chosen, edge):
    caplog.set_level(logging.INFO)

    _log_choice(_summary({chosen: 2.9}))

    assert "Elo rule: k_driver" in caplog.text
    [warning] = [record for record in caplog.records if record.levelno == logging.WARNING]
    assert "edge of the grid" in warning.getMessage()
    assert edge in warning.getMessage()


@pytest.mark.parametrize(
    "chosen",
    [
        EloParams(16.0, 64.0, 0.25, 0.25),
        # 0 is a natural bound of the reversion, not an edge of the grid.
        EloParams(32.0, 32.0, 0.0, 0.0),
    ],
)
def test_a_choice_inside_the_grid_gives_no_warning(caplog, chosen):
    caplog.set_level(logging.INFO)

    _log_choice(_summary({chosen: 2.9}))

    assert "Elo rule: k_driver" in caplog.text
    assert not [record for record in caplog.records if record.levelno >= logging.WARNING]


# --- The command ---


@pytest.fixture
def stub_elo_stage(monkeypatch, tmp_path):
    """`f1 tune --elo-only` with a stub for the stage (it reads data/ and writes output/).

    The tuning checkpoint folder is a temporary one with a file in it, to check that the stage
    leaves it alone. `calls` records the keyword arguments of the stage, `summary` is the result.
    """
    checkpoint_dir = tmp_path / "checkpoints"
    stored = checkpoint_dir / "0123456789abcdef" / "model.parquet"
    stored.parent.mkdir(parents=True)
    stored.write_bytes(b"scores of an interrupted run")
    monkeypatch.setattr(cli, "TUNING_CHECKPOINT_DIR", checkpoint_dir)
    state = {
        "calls": [],
        "summary": _summary({load_config().features.elo_params: 2.9}),
        "stored": stored,
    }

    def stage(**kwargs):
        state["calls"].append(kwargs)
        return state["summary"]

    monkeypatch.setattr(cli, "run_elo_tuning", stage)
    for name in ("run_model_tuning", "run_half_life_tuning", "run_odds_tuning"):
        monkeypatch.setattr(cli, name, lambda *a, **kw: pytest.fail("only the Elo stage"))
    return state


def test_tune_elo_only_runs_only_the_elo_stage_and_reports_that_the_config_follows(
    stub_elo_stage, caplog
):
    caplog.set_level(logging.INFO)

    result = CliRunner().invoke(cli.app, ["tune", "--elo-only"])

    assert result.exit_code == 0, result.output
    assert stub_elo_stage["calls"] == [{"min_train_races": load_config().backtest.min_train_races}]
    assert stub_elo_stage["stored"].exists()
    assert "The Elo configuration follows the selection rule" in caplog.text
    assert "Copy that choice" not in caplog.text


def test_tune_elo_only_tells_which_values_to_copy_when_the_config_differs(stub_elo_stage, caplog):
    caplog.set_level(logging.INFO)
    stub_elo_stage["summary"] = _summary({EloParams(64.0, 16.0, 0.5, 0.0): 2.9})

    result = CliRunner().invoke(cli.app, ["tune", "--elo-only"])

    assert result.exit_code == 0, result.output
    [warning] = [record for record in caplog.records if record.levelno == logging.WARNING]
    message = warning.getMessage()
    assert (
        "The Elo rule chooses k_driver 64, k_team 16, reversion_driver 0.5, reversion_team 0"
        in (message)
    )
    configured = load_config().features.elo_params
    assert (
        f"has {configured.k_driver:g}, {configured.k_team:g}, "
        f"{configured.reversion_driver:g}, {configured.reversion_team:g}"
    ) in message
    assert "features section" in message
    assert (
        "elo_k_driver: 64\n  elo_k_team: 16\n  elo_reversion_driver: 0.5\n  elo_reversion_team: 0"
        in message
    )
    assert "follows the selection rule" not in caplog.text
    assert stub_elo_stage["stored"].exists()


def test_tune_elo_only_cannot_be_combined_with_the_other_stage_options(stub_elo_stage):
    for other in ("--half-life-only", "--odds-only"):
        result = CliRunner().invoke(cli.app, ["tune", "--elo-only", other])

        assert result.exit_code == 2, other

    assert stub_elo_stage["calls"] == []


def test_tune_elo_only_asks_to_fetch_the_data_first(stub_elo_stage, monkeypatch, caplog):
    def no_data(**kwargs):
        raise FileNotFoundError("No results_*.parquet files found in data/raw")

    monkeypatch.setattr(cli, "run_elo_tuning", no_data)

    result = CliRunner().invoke(cli.app, ["tune", "--elo-only"])

    assert result.exit_code == 1
    assert "No results_*.parquet files found" in caplog.text
    assert cli.MISSING_DATA_HINT in caplog.text
    assert stub_elo_stage["stored"].exists()
