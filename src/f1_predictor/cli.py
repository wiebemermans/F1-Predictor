"""Command line interface: from Jolpica data to a prediction after qualifying.

Every command reads `config/config.yaml` (or the file behind `--config`). Commands,
configuration fields and output files are described in `docs/usage.md`.
"""

import logging
import math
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
from f1_predictor.data.load import load_all_results
from f1_predictor.elo_ratings import elo_ratings_payload, format_elo_ratings, write_elo_ratings
from f1_predictor.evaluation.backtest import run_baseline_backtest, run_feature_backtest
from f1_predictor.evaluation.elo_tuning import run_elo_tuning, select_elo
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
from f1_predictor.evaluation.odds import select_odds
from f1_predictor.evaluation.odds_backtest import (
    odds_payload,
    run_odds_backtest,
    run_odds_tuning,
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
            odds = None
            if project.odds is None:
                log.info("The configuration has no odds section; the odds are not backtested")
            else:
                _, odds_summary, reliability = run_odds_backtest(
                    min_train_races=min_train_races,
                    spec=project.final_spec,
                    odds=project.odds,
                    config=project.features,
                )
                odds = odds_payload(
                    odds_summary, reliability, project.final_spec.name, project.odds
                )
            path = write_comparison_json(
                summarize_periods(results),
                models,
                project.final_spec.name,
                run_metadata(project),
                odds=odds,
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
            "recorded output/backtests/model_tuning.csv, followed by the odds stage (about 3 "
            "minutes, rewrites output/backtests/odds_tuning.csv)",
        ),
    ] = False,
    odds_only: Annotated[
        bool,
        typer.Option(
            "--odds-only",
            help="Only the odds stage, on the final model of the recorded "
            "output/backtests/model_tuning.csv and model_tuning_half_life.csv",
        ),
    ] = False,
    elo_only: Annotated[
        bool,
        typer.Option(
            "--elo-only",
            help="Only the Elo stage: scores the 225 Elo parameter sets on the validation races "
            "and rewrites output/backtests/elo_tuning.csv (about 2.5 minutes on a Linux VM with "
            "4 vCPUs; run it before the grid, whose feature table uses the configured Elo "
            "values). Not part of a plain `f1 tune`; ignores --power, --workers, --threads and "
            "--resume",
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
    recency weights (half-life) and a third that chooses the temperature of the odds for the
    final model. The outcome does not depend on --power, --workers or --threads. The Elo stage
    is separate (--elo-only).
    """
    if elo_only and (half_life_only or odds_only):
        raise typer.BadParameter(
            "--elo-only cannot be combined with --half-life-only or --odds-only"
        )
    if half_life_only and odds_only:
        raise typer.BadParameter("--odds-only cannot be combined with --half-life-only")
    project = _project(ctx)
    min_train_races = project.backtest.min_train_races
    if elo_only:
        # Only reads the raw data; the tuning checkpoints of the other stages are left alone.
        try:
            elo_summary = run_elo_tuning(min_train_races=min_train_races)
        except FileNotFoundError as error:
            _fail(f"{error}. {MISSING_DATA_HINT}")
        _check_elo_config(ctx.obj, project, elo_summary)
        return
    preset_workers, preset_threads = POWER_PRESETS[power]
    settings = {
        "workers": preset_workers if workers is None else workers,
        "threads": preset_threads if threads is None else threads,
        "checkpoint_dir": TUNING_CHECKPOINT_DIR,
    }
    grid_path = BACKTESTS_DIR / "model_tuning.csv"
    half_life_path = BACKTESTS_DIR / "model_tuning_half_life.csv"
    recorded = half_life_only or odds_only
    if recorded and not grid_path.exists():
        _fail(f"{grid_path} not found. Run `f1 tune` first to record the grid.")
    if odds_only and not half_life_path.exists():
        _fail(f"{half_life_path} not found. Run `f1 tune` first to record the half-life stage.")
    # `--odds-only` only reads the recorded CSVs; it leaves the checkpoints of a tuning run alone.
    if not odds_only and not resume and TUNING_CHECKPOINT_DIR.exists():
        shutil.rmtree(TUNING_CHECKPOINT_DIR)
    try:
        if recorded:
            summary = pd.read_csv(grid_path)
            try:
                stage_one_winners(summary)
            except ValueError as error:  # a grid recorded before the grid changed
                _fail(f"{grid_path}: {error}")
        else:
            summary = run_model_tuning(
                min_train_races=min_train_races, config=project.features, **settings
            )
        if odds_only:
            half_life_summary = pd.read_csv(half_life_path)
            try:
                select_configured_models(summary, half_life_summary)
            except ValueError as error:  # a half-life stage that does not belong to the grid
                _fail(f"{half_life_path}: {error}")
        else:
            half_life_summary = run_half_life_tuning(
                summary, min_train_races=min_train_races, config=project.features, **settings
            )
        odds_summary = run_odds_tuning(
            summary,
            half_life_summary,
            min_train_races=min_train_races,
            config=project.features,
            threads=settings["threads"],
        )
    except FileNotFoundError as error:
        _fail(f"{error}. {MISSING_DATA_HINT}")
    # Both model stages are written: the stored scores are no longer needed.
    if not odds_only and TUNING_CHECKPOINT_DIR.exists():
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
    _check_odds_config(ctx.obj, project, odds_summary)


def _check_odds_config(
    config_path: Path, project: ProjectConfig, odds_summary: pd.DataFrame
) -> None:
    """Warn when the `odds` section differs from what the rule picks from the odds tuning."""
    temperature, retirement = select_odds(odds_summary)
    odds = project.odds
    if (
        odds is not None
        and math.isclose(odds.temperature, temperature, rel_tol=1e-9)
        and odds.retirement == retirement
    ):
        log.info("The odds configuration follows the selection rule")
        return
    log.warning(
        "The odds rule chooses temperature %g with retirement %s, but %s has %s. Copy that choice "
        "into the odds section if you want to use it:\nodds:\n  temperature: %g\n  retirement: %s",
        temperature,
        retirement,
        config_path,
        "no odds section" if odds is None else f"{odds.temperature:g} with {odds.retirement}",
        temperature,
        retirement,
    )


def _check_elo_config(config_path: Path, project: ProjectConfig, elo_summary: pd.DataFrame) -> None:
    """Warn when the Elo numbers in `features` differ from what the rule picks from the stage."""
    chosen = select_elo(elo_summary)
    if chosen == project.features.elo_params:
        log.info("The Elo configuration follows the selection rule")
        return
    current = project.features.elo_params
    log.warning(
        "The Elo rule chooses k_driver %g, k_team %g, reversion_driver %g, reversion_team %g, "
        "but %s has %g, %g, %g, %g. Copy that choice into the features section if you want to "
        "use it:\n  elo_k_driver: %g\n  elo_k_team: %g\n  elo_reversion_driver: %g\n  "
        "elo_reversion_team: %g",
        chosen.k_driver,
        chosen.k_team,
        chosen.reversion_driver,
        chosen.reversion_team,
        config_path,
        current.k_driver,
        current.k_team,
        current.reversion_driver,
        current.reversion_team,
        chosen.k_driver,
        chosen.k_team,
        chosen.reversion_driver,
        chosen.reversion_team,
    )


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


@app.command()
def elo(ctx: typer.Context) -> None:
    """Driver and team Elo ratings after the latest race; writes output/elo_ratings.json."""
    project = _project(ctx)
    try:
        results = load_all_results()
        payload = elo_ratings_payload(
            results, project.features.elo_params, run=run_metadata(project)
        )
    except FileNotFoundError as error:
        _fail(f"{error}. {MISSING_DATA_HINT}")
    except ValueError as error:
        _fail(str(error))
    write_elo_ratings(payload)
    typer.echo(format_elo_ratings(payload))
