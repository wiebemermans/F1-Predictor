# Development

## Setting up the environment

The project requires Python 3.13 or newer, as stated in `pyproject.toml`.
With [uv](https://docs.astral.sh/uv/) you install the pinned runtime and development dependencies
from the repository root:

```powershell
uv sync --locked
```

The import name is `f1_predictor`; the installable CLI is called `f1`.

## Project layout

This is the only complete layout of the project, per folder and module. What a command does and
which files it writes is in [usage.md](usage.md); here you find where the code lives.

### Top level of the repository

- `config/config.yaml`: project configuration (seasons, features, chosen models, backtest);
  fields and defaults are in [usage.md](usage.md). Only the CLI reads this file.
- `data/`: local data, not in Git (only `.gitkeep`). `raw/` contains the season files from
  `f1 fetch`, `processed/` the feature table from `f1 features` and `cache/` the HTTP cache of the
  Jolpica client and, during an `f1 tune` run, its checkpoints (`cache/tuning/`).
- `output/`: reproducible reports, backtest results, predictions and the history. These CSV and
  JSON files are deliberately kept in Git and are updated by the automation
  ([usage.md](usage.md#output-files)); `output/models/` (trained models) is not in Git.
  - `predictions/`: the prediction JSON per race and `latest.json`.
  - `backtests/`: the CSVs of the backtests, the tuning, the model comparison, the odds and the
    feature importance.
  - `exploration/`: the CSVs of the data exploration.
  - `model_comparison.json`, `prediction_history.json` and `elo_ratings.json` stay at the top,
    next to `predictions/`: together they are the JSON that a website reads.
- `docs/`: the documentation per topic; the overview is in the [README](../README.md).
  `docs/history/` archives finished roadmap phases and earlier experiments.
- `tests/`: offline tests with synthetic data, one file per module area;
  `tests/helpers.py` holds shared helpers and
  `tests/fixtures/` contains the mini dataset in Jolpica format for the integration test. The
  overview and the rules for new tests are in [testing.md](testing.md).
- `.github/workflows/`: CI (`ci.yml`, see [testing.md](testing.md#ci)), the two scheduled
  workflows `predict.yml` and `post-race.yml` and the manual `tune.yml` (tuning on Linux)
  ([automation.md](automation.md)).
- `CLAUDE.md`: working rules for LLMs that work on the code.
- `F1-prediction-model-roadmap.md`: the roadmap with the progress per phase.

### `src/f1_predictor/`

- `cli.py`: the Typer commands `f1 fetch`, `features`, `backtest`, `tune`, `train`, `predict`,
  `evaluate`, `readme` and `elo` (what each does: [usage.md](usage.md#commands)). Only the CLI reads
  the configuration; library functions receive explicit arguments. `POWER_PRESETS` holds the
  workers × threads of `f1 tune --power`; the CLI also manages the `f1 tune` checkpoint folder.
- `config.py`: `load_config` reads and validates `config/config.yaml` into a `ProjectConfig`
  (data, features as `FeatureConfig`, model with `tuned` per family and `final`, backtest, and the
  optional `odds` as `OddsConfig`: without the section `odds` is `None` and there are no odds, not
  defaults). Unknown keys are rejected.
- `paths.py`: all paths (`CONFIG_PATH`, `README_PATH`, `RAW_DIR`, `CACHE_DIR`,
  `TUNING_CHECKPOINT_DIR`, `PROCESSED_DIR`, `OUTPUT_DIR`, `BACKTESTS_DIR`, `EXPLORATION_DIR`, `PREDICTIONS_DIR`, `HISTORY_PATH`, `ELO_PATH`). Use these
  constants instead of relative paths. Default values such as `data_dir=RAW_DIR` are fixed at import
  time, so tests pass explicit paths.
- `runinfo.py`: the provenance of a run (git commit and `dirty` flag, package versions and
  configuration) for the `run` block in every JSON and for the model metadata.
- `output.py`: atomic writing of CSV and JSON. `write_json` turns NaN into `null`;
  `write_json_if_changed` ignores `generated_at` and `run`, so a scheduled run without new data
  changes nothing and therefore commits nothing. Increase `schema_version` when a JSON field is
  removed or renamed (the contract is in [usage.md](usage.md#json-format-contract-for-a-website)).
- `readme.py`: `update_readme` (`f1 readme`) updates the two automatic blocks in `README.md`
  (prediction top 3 and position score; behaviour in [usage.md](usage.md#readme-blocks-f1-readme)).
- `elo_ratings.py`: `f1 elo` reports the driver and team Elo ratings after the latest race
  (`elo_ratings_payload`, `write_elo_ratings` to `output/elo_ratings.json`, `format_elo_ratings`
  for the terminal). The rating itself is in `features/elo.py`.

#### `data/`

- `jolpica.py`: thin client for the Jolpica API: paginated, with cache, pause and retries.
- `parse.py`: turns API JSON into flat rows; `lap_seconds` turns qualifying times into seconds.
- `fetch.py`: the table per season (`build_season_table`) and the atomic writing to parquet
  (`fetch_seasons`, which also fetches a closed season again if its file lacks the qualifying
  times). `fetch_race_entry` retrieves the qualifying list of one race (without cache,
  for `f1 predict`) and `fetch_schedule` the calendar of a season with the start of the race and
  qualifying in UTC (also without cache).
- `load.py`: `load_all_results` loads all `results_*.parquet` files as one table, sorted by season,
  round and finishing position. All code that needs the raw data uses this function.
- `calendar.py`: `next_race` and `race_to_predict` use the calendar to determine which race
  `f1 predict --next` should predict now; `now` is injectable, so tests use a fixed clock.

#### `features/`

- `groups.py`: one function per feature group, plus the shared `retirement_mask` and
  `team_lineage`. `TEAM_LINEAGE` maps renamed, taken-over and returning team ids to the lineage
  root (the id the lineage has in the 2014 data); `team_form` and the Elo rating group by lineage,
  so a renamed team keeps its history ([features.md](features.md#team_form)).
- `elo.py`: the combined driver + team Elo rating (`EloParams`, `EloState`, `elo_pre_race`,
  `elo_state`, `race_strength`) and the feature group `elo` (`elo_driver`, `elo_team`,
  `elo_expected_share`); the method is in [features.md](features.md#elo).
- `build.py`: `FeatureConfig`, `build_features`, `feature_columns` and `write_feature_table`.
  Models read only the columns from `feature_columns(config)`; the leakage tests in
  `tests/test_features.py` run with all groups enabled, so new groups fall under them
  automatically.

#### `models/`

- `baselines.py`: the `RacePredictor` protocol and the two simple baselines. `fit(train_df)`
  returns the predictor and `predict(race_df)` a `pd.Series` with unique ranks 1..n and the same
  index as `race_df`. Every model follows this protocol; the contract test in
  `tests/test_models.py` runs for all baselines and every family in `MODEL_FAMILIES`.
- `elo.py`: `EloPredictor`, the third baseline (`"elo"`): ranks the drivers by their combined
  driver + team Elo rating, with `fit`, `predict` and `score`. The families (not the baselines) also
  have `score(race)` in `linear.py` and `boosting.py`: a `pd.Series` with the index of the race,
  higher is better (the raw ranker score, or minus the predicted finish for the regression and
  Ridge); `predict` is the order of `score`.
- `linear.py`: `RidgeFeaturePredictor`, the measuring instrument for feature groups and a linear
  model. It accepts `threads` for the same call as XGBoost, without using it.
- `boosting.py`: `XGBRegressorPredictor`, `XGBRankerPredictor` (`rank:pairwise`, one group per
  race), `XGBNDCGRankerPredictor` (`rank:ndcg`), `DEFAULT_XGB_PARAMS` and `DEFAULT_XGB_THREADS`
  (4). The thread count is the runtime argument `threads`, passed to XGBoost as `n_jobs` and kept
  out of `params`.
- `common.py`: shared input checks for predictors that train on feature columns (also
  `check_threads` for thread and worker counts), the recency weights (`check_half_life`,
  `race_ordinal`, `recency_weights`) behind the optional `half_life` hyperparameter, and
  `classified_mask` (with `NOT_CLASSIFIED_STATUSES`) and the training label helpers
  (`check_label`, `training_rows`) behind the optional `label: classified` hyperparameter.
- `odds.py`: the Monte Carlo odds. `OddsConfig` (temperature and retirement option, the `odds`
  section of the config), `SIMULATIONS` (20,000) and `SEED` (0), `recent_not_classified_rate` (the
  retirement chance: the share not classified in the last 40 races), `simulate_odds` (Plackett–Luce
  with Gumbel noise on `score / T`; not-classified drivers behind the classified ones) and
  `race_odds` (the four probability columns of one race, with a random stream fixed by season and
  round). The method is in [model.md](model.md#odds-monte-carlo).
- `train.py`: `ModelSpec` (family, feature set and parameters; rejects unknown parameters,
  `subsample` and `n_jobs`; accepts the optional `half_life` and `label` (`classified`), which
  are part of the model name; `predictor`/`factory` take an optional `threads`), the feature sets (`FEATURE_SETS`; `all` stays the six groups of the first tuning
  runs, a new group gets its own feature set in the grid) and `train_final_model` (joblib and a metadata JSON with the git commit in
  `output/models/`).
- `predict.py`: `predict_race` retrains the final model (`model.final`) on all races before the
  target race, so the prediction equals the backtest fold of that race; with an `odds` section it
  also adds the odds of the same fitted model (`race_odds`); a race that has yet to
  happen gets its participants from the live qualifying. `format_prediction` is the table of
  `f1 predict` (with the odds columns); `write_prediction` writes the JSON and
  `latest.json`, only rewrites on a substantive change, and never replaces a pre-race prediction
  with a retrospective one; `saved_predictions` lists the stored predictions.

#### `evaluation/`

- `metrics.py`: `score_race`, `METRIC_COLUMNS` and the position score (`classified_ranks`,
  `position_score`; `classified_mask` lives in `models/common.py` and is used here).
- `backtest.py`: `run_backtest` (walk-forward over `(season, round)`), `walk_forward_folds` (the
  folds `(season, round, train, race)` that `run_backtest` and the odds runs iterate over),
  `BASELINE_FACTORIES` (the baselines, now with `elo`), `run_baseline_backtest` and
  `run_feature_backtest` (cumulative feature groups).
- `elo_tuning.py`: the Elo tuning stage (`f1 tune --elo-only`): `elo_candidates` (225 settings of
  `ELO_K_FACTORS` and `ELO_REVERSIONS`), `EloBacktest` (a fast scorer that equals `run_backtest`
  of `EloPredictor`), `run_elo_tuning` (validation races only, writes `elo_tuning.csv`) and the
  rule `select_elo`.
- `model_selection.py`: `summarize_backtest` (with paired ΔMAE), the tuning grid (every
  configuration without and with `label: classified`, 320 in total; a tuning summary from an older
  grid is rejected with an error to rerun `f1 tune`), `run_model_tuning` (validation seasons only; `workers` configurations at the same time in a loky
  process pool, merged back into the order of one sequential backtest, with optional checkpoints
  per configuration for resuming), the second tuning stage with recency weights
  (`HALF_LIVES`, `stage_one_winners`, `half_life_candidates`, `run_half_life_tuning`),
  `select_configured_models` (the selection rules for the CLI), `run_model_backtest` and
  `write_comparison_json` (with the optional `odds` block).
- `odds.py`: the pure scoring functions of the odds: event outcomes, Brier score and winner log
  loss per race, the reliability table and calibration error, the `qualifying_lookup` reference
  (`qualifying_lookup_odds`), the summary per period with the paired Brier difference
  (`summarize_odds_backtest`), the temperature candidates (`score_spread`,
  `temperature_candidates`) and the rule `select_odds`. The metrics are in
  [evaluation.md](evaluation.md#odds-metrics).
- `odds_backtest.py`: the walk-forward runs of the odds: `run_odds_tuning` (the third stage of
  `f1 tune`, validation races only, writes `odds_tuning.csv`), `run_odds_backtest` (`f1 backtest`:
  `backtest_odds.csv`, `odds_comparison.csv`, `odds_reliability.csv`) and `odds_payload` (the
  `odds` block of `model_comparison.json`).
- `history.py`: `f1 evaluate`. Scores the stored pre-race predictions against the result, for the
  drivers that appear in both lists, with the qualifying order as reference; `format_history` and
  `format_race` make the tables for the terminal and `average_position_score` the average.
- `winner_experiment.py`: the winner experiment
  (`uv run python -m f1_predictor.evaluation.winner_experiment [output.csv]`): logistic winner
  models and override rules against the win chance of the odds, on the validation races only; the
  fixed rule is in [history/winner-experiment.md](history/winner-experiment.md).
- `rain_experiment.py`: the rain experiment
  (`uv run python -m f1_predictor.evaluation.rain_experiment [output folder]`): the current odds in
  wet and dry races and a temperature of its own for wet races, on the validation races only. The
  labels per race are in `docs/history/rain-labels.csv` (`RAIN_LABELS_PATH`); the fixed rule is in
  [history/rain-experiment.md](history/rain-experiment.md).
- `explore.py`: the data exploration (`uv run python -m f1_predictor.evaluation.explore`): the
  analyses and the report in [exploration.md](exploration.md).

## Quality checks

Before you commit changes, run the tests and Ruff:

```powershell
uv run pytest
uv run ruff check .
uv run ruff format --check .
```

`uv run pytest --cov` also measures coverage and fails below 90%. What each test covers, the
integration test and guidelines for new tests are in [testing.md](testing.md).

If you wish, install the Git hooks; they check Ruff and general file conventions before a commit:

```powershell
uv run pre-commit install
uv run pre-commit run --all-files
```

GitHub Actions runs the same checks on every pull request and every push to `main`; see
[testing.md](testing.md#ci).
