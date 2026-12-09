"""Command line interface: from Jolpica data to a prediction after qualifying.

Every command reads `config/config.yaml` (or the file behind `--config`). Commands,
configuration fields and output files are described in `docs/usage.md`.
"""

import logging
import shutil
from enum import StrEnum
from pathlib import Path
from typing import Annotated, NoReturn

import pandas as pd
import requests
import typer

from f1_predictor.config import ConfigError, ProjectConfig, load_config
from f1_predictor.data.calendar import race_to_predict
from f1_predictor.data.fetch import QualifyingNotAvailableError, fetch_seasons
from f1_predictor.data.jolpica import JolpicaError
from f1_predictor.evaluation.backtest import run_baseline_backtest, run_feature_backtest
from f1_predictor.evaluation.history import (
    evaluate_predictions,
    format_history,
    format_race,
    write_prediction_history,
)
from f1_predictor.evaluation.model_selection import (
    run_half_life_tuning,
    run_model_backtest,
    run_model_tuning,
    select_configured_models,
    stage_one_winners,
    summarize_periods,
    write_comparison_json,
)
from f1_predictor.features.build import write_feature_table
from f1_predictor.models.predict import (
    PredictionError,
    format_prediction,
    predict_race,
    write_prediction,
)
from f1_predictor.models.train import train_final_model
from f1_predictor.paths import BACKTESTS_DIR, CONFIG_PATH, TUNING_CHECKPOINT_DIR
from f1_predictor.readme import ReadmeError, update_readme
from f1_predictor.runinfo import run_metadata

app = typer.Typer(help="F1 predictor", no_args_is_help=True)
log = logging.getLogger(__name__)

MISSING_DATA_HINT = "Fetch the data first with `f1 fetch`."


class Suite(StrEnum):
    models = "models"
    features = "features"
    baselines = "baselines"


class Power(StrEnum):
    low = "low"
    high = "high"


# Worker processes and XGBoost threads per worker for `f1 tune --power` (docs/usage.md). Machine
# settings, not project configuration: the tuning outcome does not depend on them. High comes from
# a timing run (docs/model.md): one thread per worker beats several, 8 workers about as fast as 12.
POWER_PRESETS: dict[Power, tuple[int, int]] = {Power.low: (4, 1), Power.high: (8, 1)}


@app.callback()
def main(
    ctx: typer.Context,
    verbose: Annotated[bool, typer.Option("--verbose", "-v", help="More logging")] = False,
    config: Annotated[
        Path, typer.Option("--config", "-c", help="Configuration file (YAML)")
    ] = CONFIG_PATH,
) -> None:
    logging.basicConfig(
        level=logging.DEBUG if verbose else logging.INFO,
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
    )
    ctx.obj = config


def _fail(message: str) -> NoReturn:
    log.error("%s", message)
    raise typer.Exit(code=1)


def _project(ctx: typer.Context) -> ProjectConfig:
    try:
        return load_config(ctx.obj)
    except ConfigError as error:
        _fail(str(error))


@app.command()
def fetch(
    ctx: typer.Context,
    start: Annotated[
        int | None, typer.Option(help="First season (default data.start_season)")
    ] = None,
    end: Annotated[
        int | None,
        typer.Option(help="Last season (default data.end_season, otherwise the current year)"),
    ] = None,
    force: Annotated[bool, typer.Option(help="Also fetch existing seasons again")] = False,
) -> None:
    """Fetch season data from Jolpica and save it as parquet in data/raw/."""
    data = _project(ctx).data
    start = data.start_season if start is None else start
    end = data.resolved_end_season() if end is None else end
    if start > end:
        raise typer.BadParameter("start must be less than or equal to end")
    failed = fetch_seasons(start, end, force=force)
    if failed:
        _fail(f"Failed seasons: {failed}")


@app.command()
def features(ctx: typer.Context) -> None:
    """Build the feature table from data/raw/ and save it as data/processed/features.parquet."""
    project = _project(ctx)
    try:
        write_feature_table(config=project.features)
    except FileNotFoundError as error:
        _fail(f"{error}. {MISSING_DATA_HINT}")


@app.command()
def backtest(
    ctx: typer.Context,
    suite: Annotated[
        Suite,
        typer.Option(
            help="models: baselines and the chosen models; features: the feature groups; "
            "baselines: only the baselines"
        ),
    ] = Suite.models,
) -> None:
    """Walk-forward backtest; writes CSVs to output/backtests/ and the JSON summary to output/."""
    project = _project(ctx)
    min_train_races = project.backtest.min_train_races
    try:
        if suite is Suite.baselines:
            run_baseline_backtest(min_train_races=min_train_races)
        elif suite is Suite.features:
            run_feature_backtest(min_train_races=min_train_races, config=project.features)
        else:
            models = project.model.tuned
            results = run_model_backtest(
                min_train_races=min_train_races, models=models, config=project.features
            )
            path = write_comparison_json(
                summarize_periods(results), models, project.final_spec.name, run_metadata(project)
            )
            log.info("Summary per period as JSON: %s", path)
    except FileNotFoundError as error:
        _fail(f"{error}. {MISSING_DATA_HINT}")


@app.command()
def tune(
    ctx: typer.Context,
    half_life_only: Annotated[
        bool,
        typer.Option(
            "--half-life-only",
            help="Only the second stage (half-lives, about 1 minute) on the winners in the "
            "recorded output/backtests/model_tuning.csv",
        ),
    ] = False,
    power: Annotated[
        Power,
        typer.Option(
            help="low: 4 workers x 1 thread, the machine stays usable; high: "
            f"{POWER_PRESETS[Power.high][0]} workers x {POWER_PRESETS[Power.high][1]} threads"
        ),
    ] = Power.low,
    workers: Annotated[
        int | None,
        typer.Option(min=1, help="Configurations scored at the same time; overrides --power"),
    ] = None,
    threads: Annotated[
        int | None,
        typer.Option(min=1, help="XGBoost threads per worker; overrides --power"),
    ] = None,
    resume: Annotated[
        bool,
        typer.Option(
            "--resume",
            help="Continue an interrupted run: reuse the configurations it already scored "
            "(data/cache/tuning; only for the same data, settings and git commit)",
        ),
    ] = False,
) -> None:
    """Choose hyperparameters on the validation races (2015-2021), in parallel worker processes.

    The grid is followed by a second stage that scores the winner per family with and without
    recency weights (half-life). The outcome does not depend on --power, --workers or --threads.
    """
    project = _project(ctx)
    min_train_races = project.backtest.min_train_races
    preset_workers, preset_threads = POWER_PRESETS[power]
    settings = {
        "workers": preset_workers if workers is None else workers,
        "threads": preset_threads if threads is None else threads,
        "checkpoint_dir": TUNING_CHECKPOINT_DIR,
    }
    grid_path = BACKTESTS_DIR / "model_tuning.csv"
    if half_life_only and not grid_path.exists():
        _fail(f"{grid_path} not found. Run `f1 tune` first to record the grid.")
    if not resume and TUNING_CHECKPOINT_DIR.exists():
        shutil.rmtree(TUNING_CHECKPOINT_DIR)
    try:
        if half_life_only:
            summary = pd.read_csv(grid_path)
            try:
                stage_one_winners(summary)
            except ValueError as error:  # a grid recorded before the grid changed
                _fail(f"{grid_path}: {error}")
        else:
            summary = run_model_tuning(
                min_train_races=min_train_races, config=project.features, **settings
            )
        half_life_summary = run_half_life_tuning(
            summary, min_train_races=min_train_races, config=project.features, **settings
        )
    except FileNotFoundError as error:
        _fail(f"{error}. {MISSING_DATA_HINT}")
    # Both stages are written: the stored scores are no longer needed.
    if TUNING_CHECKPOINT_DIR.exists():
        shutil.rmtree(TUNING_CHECKPOINT_DIR)
    chosen, final = select_configured_models(summary, half_life_summary)
    configured = {family: spec.name for family, spec in project.model.tuned.items()}
    if chosen != configured or final != project.model.final:
        log.warning(
            "The selection rules choose different models than %s: %s, final model %s. Copy that "
            "choice into model.tuned and model.final if you want to use them.",
            ctx.obj,
            chosen,
            final,
        )
    else:
        log.info("The configuration follows the selection rules")


@app.command()
def train(ctx: typer.Context) -> None:
    """Train the final model on all races; writes the model, metadata and feature importance."""
    project = _project(ctx)
    try:
        train_final_model(spec=project.final_spec, config=project.features)
    except FileNotFoundError as error:
        _fail(f"{error}. {MISSING_DATA_HINT}")


@app.command()
def predict(
    ctx: typer.Context,
    season: Annotated[int | None, typer.Option(help="Season, e.g. 2026")] = None,
    round_number: Annotated[
        int | None, typer.Option("--round", help="Round in the season", min=1)
    ] = None,
    upcoming: Annotated[
        bool,
        typer.Option(
            "--next",
            help="The next race according to the calendar; ends without an error if there is "
            "nothing to predict yet (before qualifying or after the last race)",
        ),
    ] = False,
) -> None:
    """Predict one race after qualifying; writes JSON to output/predictions/."""
    if upcoming and (season is not None or round_number is not None):
        raise typer.BadParameter("--next cannot be combined with --season and --round")
    if not upcoming and (season is None or round_number is None):
        raise typer.BadParameter("give --season and --round, or --next")
    project = _project(ctx)
    try:
        if upcoming:
            race = race_to_predict()
            if race is None:
                return
            season, round_number = race
        payload = predict_race(season, round_number, project)
    except FileNotFoundError as error:
        _fail(f"{error}. {MISSING_DATA_HINT}")
    except QualifyingNotAvailableError as error:
        if upcoming:
            # Qualifying has started but is not processed yet; a later run tries again.
            log.info(
                "The qualifying result of %d round %d is not in Jolpica yet; nothing to predict",
                season,
                round_number,
            )
            return
        _fail(str(error))
    except PredictionError as error:
        _fail(str(error))
    except (JolpicaError, requests.RequestException) as error:
        _fail(f"Jolpica API not reachable: {error}")
    write_prediction(payload)
    typer.echo(format_prediction(payload))


@app.command()
def readme() -> None:
    """Update the two blocks in README.md: the predicted top 3 and the position score."""
    try:
        update_readme()
    except ReadmeError as error:
        _fail(str(error))


@app.command()
def evaluate(ctx: typer.Context) -> None:
    """Compare the pre-race predictions with the result; writes the history.

    Shows the scores per race and a table per driver for the last scored race.
    """
    project = _project(ctx)
    try:
        payload = evaluate_predictions(run=run_metadata(project))
    except FileNotFoundError as error:
        _fail(f"{error}. {MISSING_DATA_HINT}")
    write_prediction_history(payload)
    typer.echo(format_history(payload))
    if payload["races"]:
        typer.echo("")
        typer.echo(format_race(payload["races"][-1]))
