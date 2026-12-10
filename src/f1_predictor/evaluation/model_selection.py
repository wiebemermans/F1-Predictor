"""Choose hyperparameters on validation races and compare models on the holdout.

The validation period is the test races up to and including `VALIDATION_LAST_SEASON`; on those
the hyperparameters, feature set and final model are chosen. The holdout (from
`HOLDOUT_FIRST_SEASON`) is only scored afterwards and gives the honest comparison with the
baselines.
"""

from __future__ import annotations

import hashlib
import json
import logging
import math
import os
import time
from collections.abc import Callable, Iterable, Iterator, Mapping, Sequence
from dataclasses import asdict
from functools import partial
from pathlib import Path
from typing import Any

import pandas as pd
from joblib import Parallel, delayed, parallel_config

from f1_predictor.data.load import load_all_results
from f1_predictor.features.build import FeatureConfig, build_features
from f1_predictor.models.baselines import RacePredictor
from f1_predictor.models.common import CLASSIFIED, check_threads
from f1_predictor.models.train import FEATURE_SETS, ModelSpec
from f1_predictor.output import write_atomic, write_json_if_changed
from f1_predictor.paths import BACKTESTS_DIR, OUTPUT_DIR, RAW_DIR
from f1_predictor.runinfo import git_revision, library_versions, utc_now

from .backtest import BASELINE_FACTORIES, _write_csv, run_backtest
from .metrics import METRIC_COLUMNS

log = logging.getLogger(__name__)

VALIDATION_LAST_SEASON = 2021
HOLDOUT_FIRST_SEASON = 2022

RIDGE_ALPHAS = (0.1, 1.0, 10.0, 100.0)
# Depth 1 and 50 trees were added after the first tuning run gave the smallest settings
# (depth 2, 100 trees) on the edge of the grid as best; see docs/model.md.
XGB_MAX_DEPTHS = (1, 2, 3, 4)
XGB_N_ESTIMATORS = (50, 100, 300)
# Second tuning stage: the winner of every family with these half-lives (in races) and without.
HALF_LIVES = (12, 24, 48, 96)

SUMMARY_COLUMNS = [
    "model",
    "races",
    *METRIC_COLUMNS,
    "delta_mae",
    "delta_mae_se",
    "better_share",
    "worse_share",
]


def summarize_backtest(
    results: pd.DataFrame, reference: str = "qualifying_position"
) -> pd.DataFrame:
    """Mean scores per model, plus the paired MAE difference with the reference.

    `delta_mae` is the per-race mean of (MAE model − MAE reference); negative is better.
    `delta_mae_se` is the standard error of that mean. `better_share` and `worse_share` are
    the shares of races in which the model has a lower or higher MAE than the reference.
    Empty scores (`spearman` or `position_score` with too few drivers) do not count towards the
    mean of that metric; `races` counts all races. Every model must have been scored on exactly
    the same races as the reference.
    """
    missing = {"model", "season", "round", *METRIC_COLUMNS}.difference(results.columns)
    if missing:
        raise ValueError(f"Backtest results lack columns: {sorted(missing)}")
    if reference not in set(results["model"]):
        raise ValueError(f"Reference model is missing from the results: {reference}")

    keys = ["season", "round"]
    reference_mae = results.loc[results["model"] == reference].set_index(keys)["mae_positions"]
    rows = []
    for model, scores in results.groupby("model", sort=False):
        mae = scores.set_index(keys)["mae_positions"]
        if not mae.index.is_unique or set(mae.index) != set(reference_mae.index):
            raise ValueError(f"{model} was not scored on exactly the same races as {reference}")
        difference = mae - reference_mae.reindex(mae.index)
        count = len(difference)
        rows.append(
            {
                "model": model,
                "races": count,
                **scores[METRIC_COLUMNS].astype("float64").mean().to_dict(),
                "delta_mae": difference.mean(),
                "delta_mae_se": difference.std(ddof=1) / math.sqrt(count) if count > 1 else None,
                "better_share": (difference < 0).mean(),
                "worse_share": (difference > 0).mean(),
            }
        )
    return pd.DataFrame.from_records(rows, columns=SUMMARY_COLUMNS)


def tuning_candidates() -> list[ModelSpec]:
    """The tuning grid: every family with every feature set and conservative parameters.

    Every configuration appears twice, one after the other: first trained on the official finish
    position, then with `label="classified"` (classified finishers only, see `training_rows`).
    """
    candidates: list[ModelSpec] = []
    for family in ("ridge", "xgb_regressor", "xgb_ranker", "xgb_ranker_ndcg"):
        for feature_set in FEATURE_SETS:
            if family == "ridge":
                grid = [{"alpha": alpha} for alpha in RIDGE_ALPHAS]
            else:
                grid = [
                    {"max_depth": depth, "n_estimators": trees}
                    for depth in XGB_MAX_DEPTHS
                    for trees in XGB_N_ESTIMATORS
                ]
            for params in grid:
                candidates.append(ModelSpec(family, feature_set, params))
                candidates.append(ModelSpec(family, feature_set, {**params, "label": CLASSIFIED}))
    return candidates


def _check_unique_names(specs: Sequence[ModelSpec]) -> None:
    names = [spec.name for spec in specs]
    if len(set(names)) != len(names) or set(names) & set(BASELINE_FACTORIES):
        raise ValueError("Model names must be unique and must not clash with a baseline")


def _predictors(
    specs: Iterable[ModelSpec], config: FeatureConfig, threads: int | None = None
) -> dict[str, Callable[[], RacePredictor]]:
    specs = list(specs)
    _check_unique_names(specs)
    return {**BASELINE_FACTORIES, **{spec.name: spec.factory(config, threads) for spec in specs}}


def _score_spec(
    data: pd.DataFrame,
    spec: ModelSpec,
    config: FeatureConfig,
    min_train_races: int,
    threads: int | None,
) -> pd.DataFrame:
    """The backtest of one configuration; runs in a worker process when tuning in parallel."""
    return run_backtest(data, {spec.name: spec.factory(config, threads)}, min_train_races)


def _cost(spec: ModelSpec) -> int:
    """Rough relative training cost, so the slowest configurations start first (Ridge is cheap)."""
    return int(spec.params.get("max_depth", 0)) * int(spec.params.get("n_estimators", 0))


def _scored_specs(
    data: pd.DataFrame,
    specs: Sequence[ModelSpec],
    config: FeatureConfig,
    min_train_races: int,
    workers: int,
    threads: int | None,
) -> Iterator[pd.DataFrame]:
    """The backtest frame per configuration, in order of completion.

    With one worker everything runs in this process. Otherwise every configuration is a task for
    a pool of `workers` processes; loky caps the OpenMP and BLAS threads of each worker at
    `threads`. Leaving the `with` block (also on an error or Ctrl+C) shuts the pool down.
    """
    if workers == 1 or not specs:
        for spec in specs:
            yield _score_spec(data, spec, config, min_train_races, threads)
        return
    tasks = (delayed(_score_spec)(data, spec, config, min_train_races, threads) for spec in specs)
    with (
        parallel_config(backend="loky", inner_max_num_threads=threads),
        Parallel(
            n_jobs=min(workers, len(specs)),
            batch_size=1,
            # The feature table is small; without memory mapping workers get ordinary arrays.
            max_nbytes=None,
            return_as="generator_unordered",
        ) as parallel,
    ):
        yield from parallel(tasks)


def _merge_results(frames: Iterable[pd.DataFrame], order: Sequence[str]) -> pd.DataFrame:
    """Combine backtest frames in the row order of one sequential `run_backtest` call.

    That order is race by race and within a race the models in `order`. `summarize_backtest`
    keeps the order in which models first appear, so its summary is the same as well.
    """
    position = {name: index for index, name in enumerate(order)}
    results = pd.concat(list(frames), ignore_index=True)
    return (
        results.assign(_position=results["model"].map(position))
        .sort_values(["season", "round", "_position"], kind="stable")
        .drop(columns="_position")
        .reset_index(drop=True)
    )


def _elapsed(start: float) -> str:
    minutes, seconds = divmod(int(time.perf_counter() - start), 60)
    return f"{minutes}:{seconds:02d}"


def _checkpoint_folder(
    checkpoint_dir: Path,
    data: pd.DataFrame,
    config: FeatureConfig,
    min_train_races: int,
    last_season: int,
) -> Path:
    """The subfolder of `checkpoint_dir` for exactly this data, these settings and this code.

    Its name is a hash of the validation table, the feature configuration, `min_train_races`,
    `last_season`, the library versions and the git commit, so stored scores are only reused for
    the same run. Uncommitted code changes are not part of it: resume without changing the code.
    """
    git = git_revision()
    settings = {
        "columns": list(data.columns),
        "config": asdict(config),
        "min_train_races": min_train_races,
        "last_season": last_season,
        "versions": library_versions(),
        "commit": git["commit"] if git else None,
    }
    digest = hashlib.sha256(pd.util.hash_pandas_object(data, index=False).to_numpy().tobytes())
    digest.update(json.dumps(settings, sort_keys=True, default=str).encode("utf-8"))
    return checkpoint_dir / digest.hexdigest()[:16]


def _run_specs(
    data: pd.DataFrame,
    specs: Sequence[ModelSpec],
    config: FeatureConfig,
    min_train_races: int,
    workers: int,
    threads: int | None,
    checkpoints: Path | None = None,
) -> pd.DataFrame:
    """Score the baselines and `specs` on the same races; equal to one `run_backtest` call.

    The baselines run in this process (they are fast); the configurations run costliest first,
    so a slow one does not start last. The progress is logged per finished configuration.

    With `checkpoints` every finished configuration is stored there as parquet (exact floats and
    types), and configurations already stored there are not scored again.
    """
    frames = [run_backtest(data, BASELINE_FACTORIES, min_train_races)]
    pending = []
    for spec in sorted(specs, key=_cost, reverse=True):
        stored = None if checkpoints is None else checkpoints / f"{spec.name}.parquet"
        if stored is not None and stored.exists():
            frames.append(pd.read_parquet(stored))
        else:
            pending.append(spec)
    if len(pending) < len(specs):
        log.info(
            "Reused %d of %d configurations already scored in %s",
            len(specs) - len(pending),
            len(specs),
            checkpoints,
        )
    start = time.perf_counter()
    scored = _scored_specs(data, pending, config, min_train_races, workers, threads)
    for done, frame in enumerate(scored, start=1):
        if checkpoints is not None:
            path = checkpoints / f"{frame['model'].iloc[0]}.parquet"
            write_atomic(path, partial(frame.to_parquet, index=False))
        frames.append(frame)
        log.info("Scored %d/%d configurations (%s elapsed)", done, len(pending), _elapsed(start))
    return _merge_results(frames, [*BASELINE_FACTORIES, *(spec.name for spec in specs)])


def select_tuned_models(summary: pd.DataFrame, specs: Iterable[ModelSpec]) -> dict[str, str]:
    """Selection rule: per family the lowest mean MAE; on a tie the simplest.

    "Simpler" means: fewer features, then shallower trees, fewer trees, stronger
    Ridge regularization, the official finish position before training on the classified
    finishers only, and no recency weights before a longer half-life. Returns the name of the
    chosen configuration per family.

    Every configuration in `specs` must be in `summary`; a summary from an older grid is rejected.
    """
    specs = list(specs)
    mae = summary.set_index("model")["mae_positions"]
    absent = [spec.name for spec in specs if spec.name not in mae.index]
    if absent:
        raise ValueError(
            f"The summary lacks {len(absent)} of {len(specs)} configurations (for example "
            f"{absent[0]}); it is from an older grid, rerun `f1 tune`"
        )
    chosen: dict[str, tuple[tuple[float, ...], str]] = {}
    for spec in specs:
        params = spec.params
        key = (
            float(mae[spec.name]),
            float(len(FEATURE_SETS[spec.feature_set])),
            float(params.get("max_depth", 0)),
            float(params.get("n_estimators", 0)),
            -float(params.get("alpha", 0)),
            1.0 if params.get("label") == CLASSIFIED else 0.0,
            1 / float(params["half_life"]) if "half_life" in params else 0.0,
        )
        if spec.family not in chosen or key < chosen[spec.family][0]:
            chosen[spec.family] = (key, spec.name)
    return {family: name for family, (_, name) in chosen.items()}


def stage_one_winners(summary: pd.DataFrame) -> dict[str, ModelSpec]:
    """The chosen configuration per family from a tuning run of the grid (`tuning_candidates`)."""
    candidates = tuning_candidates()
    specs = {spec.name: spec for spec in candidates}
    chosen = select_tuned_models(summary, candidates)
    return {family: specs[name] for family, name in chosen.items()}


def half_life_candidates(winners: Mapping[str, ModelSpec]) -> list[ModelSpec]:
    """Per family the winner as it is, followed by one variant per half-life in `HALF_LIVES`."""
    candidates: list[ModelSpec] = []
    for spec in winners.values():
        candidates.append(spec)
        candidates.extend(
            ModelSpec(spec.family, spec.feature_set, {**spec.params, "half_life": half_life})
            for half_life in HALF_LIVES
        )
    return candidates


def select_final_model(summary: pd.DataFrame, tuned: Mapping[str, str]) -> str:
    """Choose the final model from the chosen configuration per family (`tuned`: family -> name).

    Rule: the highest mean podium overlap in `summary` (the validation races). On a tie the
    highest share of correct winners decides, then the lowest MAE. Returns the family.
    """
    if not tuned:
        raise ValueError("Give at least one chosen model")
    scores = summary.set_index("model")
    missing = set(tuned.values()).difference(scores.index)
    if missing:
        raise ValueError(f"Summary lacks chosen models: {sorted(missing)}")

    def key(family: str) -> tuple[float, float, float]:
        row = scores.loc[tuned[family]]
        # Round, so that equal means with different rounding errors also count as equal.
        return (
            -round(float(row["podium_overlap"]), 9),
            -round(float(row["winner_hit"]), 9),
            round(float(row["mae_positions"]), 9),
        )

    return min(tuned, key=key)


def select_configured_models(
    tuning_summary: pd.DataFrame, half_life_summary: pd.DataFrame | None = None
) -> tuple[dict[str, str], str]:
    """The chosen model name per family and the final family that the selection rules give.

    Without `half_life_summary` only the grid run (`tuning_summary`) counts. With it, the second
    stage chooses among the winners of the grid with and without a half-life; rows of the two
    stages are never mixed. A second stage that was not run on the winners of `tuning_summary`
    is rejected.
    """
    if half_life_summary is None:
        tuned = select_tuned_models(tuning_summary, tuning_candidates())
        return tuned, select_final_model(tuning_summary, tuned)

    candidates = half_life_candidates(stage_one_winners(tuning_summary))
    expected = {spec.name for spec in candidates}
    scored = set(half_life_summary["model"]).difference(BASELINE_FACTORIES)
    if scored != expected:
        raise ValueError(
            "The half-life tuning was not run on the winners of the tuning grid; "
            "rerun `f1 tune --half-life-only`"
        )
    tuned = select_tuned_models(half_life_summary, candidates)
    return tuned, select_final_model(half_life_summary, tuned)


def run_model_tuning(
    data_dir: Path = RAW_DIR,
    output_path: Path = BACKTESTS_DIR / "model_tuning.csv",
    min_train_races: int = 20,
    candidates: Iterable[ModelSpec] | None = None,
    last_season: int = VALIDATION_LAST_SEASON,
    config: FeatureConfig | None = None,
    workers: int = 1,
    threads: int | None = None,
    checkpoint_dir: Path | None = None,
) -> pd.DataFrame:
    """Score the tuning grid and the baselines on the validation races and write the summary.

    The backtest only gets seasons up to and including `last_season`. That gives the same folds
    as on all data, because features only use earlier races and every fold trains only on
    earlier races; the holdout thus stays outside the choice.

    `workers` configurations are scored at the same time, each with `threads` XGBoost threads
    (`None`: the predictors' default). The outcome does not depend on either setting.

    With `checkpoint_dir` the scores of every finished configuration are stored there, and
    configurations already stored for the same data, settings and commit are reused
    (`_checkpoint_folder`): an interrupted run continues where it stopped.
    """
    check_threads(workers, "workers")
    if threads is not None:
        check_threads(threads)
    config = config or FeatureConfig()
    specs = list(candidates or tuning_candidates())
    _check_unique_names(specs)
    cpus = os.cpu_count() or 1
    if threads is not None and workers * threads > cpus:
        log.warning(
            "%d workers x %d threads is more than the %d logical CPUs; that slows the run down",
            workers,
            threads,
            cpus,
        )
    log.info(
        "Scoring %d configurations with %d worker(s) x %s XGBoost thread(s)",
        len(specs),
        workers,
        "default" if threads is None else threads,
    )
    data = build_features(load_all_results(data_dir), config)
    validation = data.loc[data["season"] <= last_season]
    checkpoints = (
        None
        if checkpoint_dir is None
        else _checkpoint_folder(checkpoint_dir, validation, config, min_train_races, last_season)
    )
    results = _run_specs(validation, specs, config, min_train_races, workers, threads, checkpoints)

    summary = summarize_backtest(results)
    details = {
        spec.name: (spec.family, spec.feature_set, json.dumps(spec.params)) for spec in specs
    }
    summary[["family", "feature_set", "params"]] = [
        details.get(model, ("baseline", "", "")) for model in summary["model"]
    ]
    _write_csv(summary, output_path)
    tuned = select_tuned_models(summary, specs)
    for family, name in tuned.items():
        log.info("Best %s on the validation races: %s", family, name)
    log.info(
        "Final model according to the podium rule: %s", tuned[select_final_model(summary, tuned)]
    )
    return summary


def run_half_life_tuning(
    stage_one_summary: pd.DataFrame,
    data_dir: Path = RAW_DIR,
    output_path: Path = BACKTESTS_DIR / "model_tuning_half_life.csv",
    min_train_races: int = 20,
    last_season: int = VALIDATION_LAST_SEASON,
    config: FeatureConfig | None = None,
    workers: int = 1,
    threads: int | None = None,
    checkpoint_dir: Path | None = None,
) -> pd.DataFrame:
    """Second tuning stage: the winner per family of `stage_one_summary`, with and without recency.

    Scores the winners of the grid and a variant per half-life (`half_life_candidates`) on the
    validation races, in the same format and with the same settings as `run_model_tuning`. With
    the same `checkpoint_dir` the unweighted winners are reused from the grid run.
    """
    candidates = half_life_candidates(stage_one_winners(stage_one_summary))
    return run_model_tuning(
        data_dir,
        output_path,
        min_train_races,
        candidates,
        last_season,
        config,
        workers=workers,
        threads=threads,
        checkpoint_dir=checkpoint_dir,
    )


def summarize_periods(
    results: pd.DataFrame,
    validation_last_season: int = VALIDATION_LAST_SEASON,
    holdout_first_season: int = HOLDOUT_FIRST_SEASON,
) -> pd.DataFrame:
    """Summary per period: validation, holdout and all test races."""
    periods = {
        "validation": results["season"] <= validation_last_season,
        "holdout": results["season"] >= holdout_first_season,
        "all": pd.Series(True, index=results.index),
    }
    frames = [
        summarize_backtest(results.loc[mask]).assign(period=period)
        for period, mask in periods.items()
        if mask.any()
    ]
    summary = pd.concat(frames, ignore_index=True)
    return summary[["period", *SUMMARY_COLUMNS]]


def run_model_backtest(
    data_dir: Path = RAW_DIR,
    output_path: Path = BACKTESTS_DIR / "backtest_models.csv",
    summary_path: Path = BACKTESTS_DIR / "model_comparison.csv",
    min_train_races: int = 20,
    *,
    models: Mapping[str, ModelSpec],
    config: FeatureConfig | None = None,
) -> pd.DataFrame:
    """Score the baselines and the chosen models on exactly the same races (all test races).

    Writes the scores per race to `output_path` and the summary per period
    (validation, holdout, all) to `summary_path`. The CLI (`f1 backtest`) takes `models`
    from `config/config.yaml`.
    """
    config = config or FeatureConfig()
    data = build_features(load_all_results(data_dir), config)
    results = run_backtest(data, _predictors(models.values(), config), min_train_races)
    _write_csv(results, output_path)
    _write_csv(summarize_periods(results), summary_path)
    return results


COMPARISON_SCHEMA_VERSION = 1


def comparison_payload(
    summary: pd.DataFrame,
    models: Mapping[str, ModelSpec],
    final_model: str,
    run: Mapping[str, Any],
    reference: str = "qualifying_position",
    odds: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """The summary per period (`summarize_periods`) as a JSON structure for a website.

    Every model row gets a `family` (`baseline` for the baselines); `final_model` is the
    name of the final model, so that a website can highlight it. With `odds` (the calibration of
    the Monte Carlo odds, see `odds_payload`) the structure gets a top-level `odds` field after
    `periods`; without it the field is absent.
    """
    families = {spec.name: spec.family for spec in models.values()}
    periods: dict[str, list[dict[str, Any]]] = {}
    for period, rows in summary.groupby("period", sort=False):
        records = rows.drop(columns="period").to_dict(orient="records")
        periods[str(period)] = [
            {"model": row["model"], "family": families.get(row["model"], "baseline"), **row}
            for row in records
        ]
    payload: dict[str, Any] = {
        "schema_version": COMPARISON_SCHEMA_VERSION,
        "generated_at": utc_now(),
        "final_model": final_model,
        "reference": reference,
        "periods": periods,
    }
    if odds is not None:
        payload["odds"] = dict(odds)
    payload["run"] = dict(run)
    return payload


def write_comparison_json(
    summary: pd.DataFrame,
    models: Mapping[str, ModelSpec],
    final_model: str,
    run: Mapping[str, Any],
    output_path: Path = OUTPUT_DIR / "model_comparison.json",
    odds: Mapping[str, Any] | None = None,
) -> Path:
    """Write `comparison_payload` (with the optional `odds` block) to `output_path`.

    The default is `output/model_comparison.json`, at the top of `output/` for a website; the
    CSV summary is in `output/backtests/`. Only on a substantive change: without new races the
    file is left alone.
    """
    if not write_json_if_changed(
        output_path, comparison_payload(summary, models, final_model, run, odds=odds)
    ):
        log.info("%s unchanged, not rewritten", output_path)
    return output_path
