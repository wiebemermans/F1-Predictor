"""Tuning of the four Elo numbers (`f1 tune --elo-only`): a grid on the validation races.

`EloParams` (`features/elo.py`) has two K-factors and two season reversions. This stage scores
every combination of `ELO_K_FACTORS` and `ELO_REVERSIONS` as a predictor of its own, on the
validation races (seasons up to `VALIDATION_LAST_SEASON`), next to the qualifying baseline, and
`select_elo` applies the rule that was fixed before any result: the lowest mean MAE, on a tie the
smaller `k_driver`, then `k_team`, `reversion_driver` and `reversion_team`.

The `elo` baseline is a ranking by `elo_driver + elo_team` of the race itself, and `elo_pre_race`
gives exactly those pre-race ratings for every race in one chronological pass. A candidate is
therefore scored from one pass over all data instead of one `EloPredictor` fit per fold: the rows
equal those of `run_backtest` with that predictor (`tests/test_elo_tuning.py`), but 225 candidates
take about a minute instead of hours.
"""

from __future__ import annotations

import itertools
import logging
import time
from collections.abc import Iterable, Sequence
from dataclasses import asdict
from pathlib import Path

import numpy as np
import pandas as pd

from f1_predictor.data.load import load_all_results
from f1_predictor.features.elo import ELO_COLUMNS, EloParams, elo_pre_race
from f1_predictor.models.baselines import QualifyingPositionBaseline
from f1_predictor.paths import BACKTESTS_DIR, RAW_DIR

from .backtest import BACKTEST_COLUMNS, _write_csv, run_backtest, walk_forward_folds
from .metrics import METRIC_COLUMNS, score_race
from .model_selection import VALIDATION_LAST_SEASON, _elapsed, summarize_backtest

log = logging.getLogger(__name__)

ELO_K_FACTORS = (8, 16, 32, 64, 128)
ELO_REVERSIONS = (0.0, 0.25, 0.5)

PARAMETER_COLUMNS = ["k_driver", "k_team", "reversion_driver", "reversion_team"]
TUNING_COLUMNS = [
    "model",
    *PARAMETER_COLUMNS,
    "races",
    *METRIC_COLUMNS,
    "delta_mae",
    "delta_mae_se",
]
# The reference of the paired MAE difference: the qualifying order, scored on the same races.
REFERENCE = "qualifying_position"
# The columns of a race that `score_race` reads.
_SCORED_COLUMNS = ["driver_id", "finish_position", "position_text", "status"]
# A progress line per this many candidates.
_PROGRESS_EVERY = 25


def elo_candidates() -> list[EloParams]:
    """Every combination of `ELO_K_FACTORS` (twice) and `ELO_REVERSIONS` (twice): 5 x 5 x 3 x 3.

    The order is fixed: `k_driver` varies slowest, then `k_team`, `reversion_driver` and
    `reversion_team`.
    """
    return [
        EloParams(float(k_driver), float(k_team), float(reversion_driver), float(reversion_team))
        for k_driver, k_team, reversion_driver, reversion_team in itertools.product(
            ELO_K_FACTORS, ELO_K_FACTORS, ELO_REVERSIONS, ELO_REVERSIONS
        )
    ]


def elo_name(params: EloParams) -> str:
    """The model name of a candidate in the tuning CSV, e.g. `elo_kd32_kt16_rd0.25_rt0`.

    `kd` and `kt` are the K-factors of the driver and the team, `rd` and `rt` the season
    reversions, all as `%g` (no trailing zeros). It never equals the baseline name `elo`.
    """
    return (
        f"elo_kd{params.k_driver:g}_kt{params.k_team:g}"
        f"_rd{params.reversion_driver:g}_rt{params.reversion_team:g}"
    )


class EloBacktest:
    """The walk-forward test races of `data`, scored for any number of Elo parameter sets.

    The test races are those of `walk_forward_folds(data, min_train_races)`, the same as
    `run_backtest`. `score(params)` computes the pre-race ratings of all of `data` once
    (`elo_pre_race`) and ranks every test race by `elo_driver + elo_team` descending, ties by
    `driver_id` ascending. That is the order of `EloPredictor(params).fit(train).predict(race)`
    for the training data of that race, because a rating only uses earlier races.
    """

    def __init__(self, data: pd.DataFrame, min_train_races: int = 20) -> None:
        self.data = data.reset_index(drop=True)
        self._races: list[tuple[int, int, str, pd.DataFrame, np.ndarray, np.ndarray]] = []
        for season, round_number, _, race in walk_forward_folds(self.data, min_train_races):
            driver_ids = np.asarray(race["driver_id"].astype(str), dtype=str)
            self._races.append(
                (
                    int(season),
                    int(round_number),
                    str(race["race_name"].iloc[0]),
                    race[_SCORED_COLUMNS],
                    # Rows (as positions in `data`) in the order of `driver_id`: the tie-break.
                    race.index.to_numpy(),
                    np.argsort(driver_ids, kind="stable"),
                )
            )

    def score(self, params: EloParams) -> pd.DataFrame:
        """The scores per test race, in the format of `run_backtest` (`BACKTEST_COLUMNS`)."""
        pre_race = elo_pre_race(self.data, params)
        strength = (pre_race[ELO_COLUMNS[0]] + pre_race[ELO_COLUMNS[1]]).to_numpy()
        name = elo_name(params)
        records = []
        for season, round_number, race_name, race, rows, by_driver in self._races:
            race_strength = strength[rows]
            # A stable sort on -strength of the rows in driver order: equal strengths keep it.
            order = by_driver[np.argsort(-race_strength[by_driver], kind="stable")]
            rank = np.empty(len(rows), dtype="int64")
            rank[order] = np.arange(1, len(rows) + 1)
            records.append(
                {
                    "model": name,
                    "season": season,
                    "round": round_number,
                    "race_name": race_name,
                    **score_race(race, pd.Series(rank, index=race.index)),
                }
            )
        return pd.DataFrame.from_records(records, columns=BACKTEST_COLUMNS)


def run_elo_tuning(
    data_dir: Path = RAW_DIR,
    output_path: Path = BACKTESTS_DIR / "elo_tuning.csv",
    min_train_races: int = 20,
    last_season: int = VALIDATION_LAST_SEASON,
    *,
    candidates: Iterable[EloParams] | None = None,
) -> pd.DataFrame:
    """Score every candidate (default `elo_candidates()`) on the validation races; write the CSV.

    Only seasons up to and including `last_season` are used, filtered before anything is
    computed, so the holdout stays outside the choice. The folds are those of `run_backtest`:
    the first `min_train_races` races are only history. The qualifying baseline is scored on the
    same races, for the paired difference `delta_mae` (negative is better, as in the other
    tuning stages).

    Returns and writes one row per candidate (`TUNING_COLUMNS`): `model` (`elo_name`), the four
    numbers, the number of `races`, the mean of every metric and the paired difference with its
    standard error. The rule that picks one is `select_elo`.
    """
    start = time.perf_counter()
    grid = list(elo_candidates() if candidates is None else candidates)
    names = [elo_name(params) for params in grid]
    if not grid or len(set(names)) != len(names):
        raise ValueError("Give at least one candidate, and every candidate only once")

    data = load_all_results(data_dir)
    data = data.loc[data["season"] <= last_season]
    reference = run_backtest(data, {REFERENCE: QualifyingPositionBaseline}, min_train_races)
    backtest = EloBacktest(data, min_train_races)
    log.info(
        "Scoring %d Elo candidates on %d validation races (seasons up to %d)",
        len(grid),
        len(reference),
        last_season,
    )

    frames = [reference]
    for done, params in enumerate(grid, start=1):
        frames.append(backtest.score(params))
        if done % _PROGRESS_EVERY == 0 or done == len(grid):
            log.info("Scored %d/%d Elo candidates (%s elapsed)", done, len(grid), _elapsed(start))
    summary = summarize_backtest(pd.concat(frames, ignore_index=True), REFERENCE)

    by_name = dict(zip(names, grid, strict=True))
    scored = summary.loc[summary["model"] != REFERENCE].reset_index(drop=True)
    parameters = pd.DataFrame([asdict(by_name[model]) for model in scored["model"]])
    tuning = pd.concat([scored[["model"]], parameters, scored.drop(columns="model")], axis=1)
    tuning = tuning[TUNING_COLUMNS]
    _write_csv(tuning, output_path)
    _log_choice(tuning, grid)
    return tuning


def _numbers(params: EloParams) -> tuple[float, ...]:
    """The four numbers in the order of `PARAMETER_COLUMNS`."""
    return tuple(float(getattr(params, column)) for column in PARAMETER_COLUMNS)


def select_elo(summary: pd.DataFrame, candidates: Iterable[EloParams] | None = None) -> EloParams:
    """Selection rule: the lowest mean MAE; on a tie the smaller numbers.

    "Smaller" is compared in the order `k_driver`, `k_team`, `reversion_driver`,
    `reversion_team`. MAEs are compared rounded to 9 decimals, so that equal means with
    different rounding errors also count as equal (as in `select_final_model`).

    `summary` is the output of `run_elo_tuning`. Every candidate (default `elo_candidates()`) must
    be in it exactly once with a finite `mae_positions`; a summary from another grid is rejected.
    Rows that are no candidate are ignored.
    """
    required = [*PARAMETER_COLUMNS, "mae_positions"]
    missing = [column for column in required if column not in summary.columns]
    if missing:
        raise ValueError(f"The Elo summary lacks columns: {missing}")
    grid = list(elo_candidates() if candidates is None else candidates)
    columns = [summary[column].astype(float).tolist() for column in PARAMETER_COLUMNS]
    keys = list(zip(*columns, strict=True))
    if len(set(keys)) != len(keys):
        raise ValueError("The Elo summary has a parameter set more than once")
    mae = dict(zip(keys, summary["mae_positions"].astype(float).tolist(), strict=True))

    absent = [params for params in grid if not np.isfinite(mae.get(_numbers(params), np.nan))]
    if absent:
        raise ValueError(
            f"The Elo summary lacks {len(absent)} of {len(grid)} candidates (for example "
            f"{elo_name(absent[0])}) or has no MAE for them; it is from another grid, rerun "
            "`f1 tune --elo-only`"
        )
    # Round, so that equal means with different rounding errors also count as equal.
    return min(grid, key=lambda params: (round(mae[_numbers(params)], 9), *_numbers(params)))


def _edges(params: EloParams) -> list[str]:
    """The numbers of `params` at the edge of the grid; 0 is a natural bound, not an edge."""
    found = [
        f"{column} {getattr(params, column):g}"
        for column in ("k_driver", "k_team")
        if getattr(params, column) in (min(ELO_K_FACTORS), max(ELO_K_FACTORS))
    ]
    found += [
        f"{column} {getattr(params, column):g}"
        for column in ("reversion_driver", "reversion_team")
        if getattr(params, column) == max(ELO_REVERSIONS)
    ]
    return found


def _log_choice(tuning: pd.DataFrame, candidates: Sequence[EloParams] | None = None) -> None:
    chosen = select_elo(tuning, candidates)
    row = tuning.loc[
        (tuning[PARAMETER_COLUMNS].astype(float) == pd.Series(asdict(chosen))).all(axis=1)
    ].iloc[0]
    log.info(
        "Elo rule: k_driver %g, k_team %g, reversion_driver %g, reversion_team %g (%s), "
        "validation MAE %.4f, %+.4f against the qualifying order",
        chosen.k_driver,
        chosen.k_team,
        chosen.reversion_driver,
        chosen.reversion_team,
        row["model"],
        row["mae_positions"],
        row["delta_mae"],
    )
    edges = _edges(chosen)
    if edges:
        log.warning(
            "The chosen Elo numbers are at the edge of the grid (%s): the best value may lie "
            "outside it; consider widening ELO_K_FACTORS or ELO_REVERSIONS",
            ", ".join(edges),
        )
