# CLAUDE.md

F1 race-outcome predictor. Predicts the finishing order of a race **after qualifying, before the
race starts**, using only earlier races plus the qualifying result of that race. Data comes from
the Jolpica-F1 API (Ergast-compatible). Personal hobby project, built phase by phase.

## Required reading

- Working rules for LLMs (binding; language, branches, commits, co-author lines):
  @.github/agent-instructions.md
- Phased plan with checkboxes: `F1-prediction-model-roadmap.md`. Check which phase is
  active before starting work, and tick boxes / update the phase's docs when a task is done.
- Project layout and quality checks: `docs/development.md` (imported under Layout).
- Data columns and which ones are pre-race vs. labels: `docs/data_schema.md`.
- Baseline and backtest rules (prediction moment, tie-breaks, metrics): `docs/evaluation.md`.
- Feature definitions, leakage tests and the experiment log: `docs/features.md`.
- Model variants, tuning protocol (validation 2015–2021, holdout 2022+) and results:
  `docs/model.md`.
- CLI commands, `config/config.yaml` fields, output files and the JSON contract for a website:
  `docs/usage.md`.
- Test overview, coverage floor, the end-to-end CLI test, leakage checks and rules for new
  tests: `docs/testing.md`.
- GitHub Actions automation (schedule, `predict --next` decisions, bot commits to `main`,
  caching, troubleshooting, the manual Linux tuning workflow (`tune.yml`)): `docs/automation.md`.

## Commands (run with `uv`, from the repo root; shell is PowerShell on Windows)

```powershell
uv sync --locked                 # install
uv run pytest                    # tests (offline, synthetic data)
uv run pytest --cov              # tests + branch coverage; fails below 90% (as in CI)
uv run ruff check .              # lint
uv run ruff format --check .     # format check (CI runs all three)
uv run f1 fetch                           # data -> data/raw/results_{season}.parquet (config: data)
uv run f1 features                        # feature table -> data/processed/features.parquet
uv run f1 backtest --suite baselines      # baselines -> output/backtests/backtest_baselines.csv
uv run f1 backtest --suite features       # feature groups -> output/backtests/backtest_features.csv
uv run f1 tune                            # grid, half-life stage, then odds stage -> output/backtests/model_tuning.csv + model_tuning_half_life.csv + odds_tuning.csv (320 configurations; low: 4 workers x 1 thread, ~18 min estimate; the Tuning workflow on GitHub took ~30 min)
uv run f1 tune --power high               # 8 workers x 1 thread, ~14 min estimate; --workers N / --threads M override, --resume continues an interrupted run
uv run f1 tune --half-life-only           # only the half-life stage on the recorded grid -> model_tuning_half_life.csv (~1 min), plus the odds stage
uv run f1 tune --odds-only                # only the odds stage, for the final model of the rules on the recorded grid and half-life stage -> odds_tuning.csv (~2.5 min)
uv run f1 backtest                        # baselines + model.tuned -> output/backtests/backtest_models.csv + model_comparison.csv, output/model_comparison.json; with an odds section also backtest_odds.csv + odds_comparison.csv + odds_reliability.csv + the odds block of model_comparison.json
uv run f1 train                           # model.final -> output/models/ + output/backtests/model_feature_importance.csv
uv run f1 predict --season 2026 --round 22   # after qualifying -> output/predictions/2026-22.json + latest.json (with win/podium/top-10 odds if config has an odds section)
uv run f1 predict --next                  # next race from the calendar; exit 0 with "nothing to predict" before qualifying
uv run f1 evaluate                        # pre-race predictions vs. results (+ position score) -> output/prediction_history.json
uv run f1 readme                          # top 3 of the latest pre-race prediction (+ result once scored) + position score -> two blocks in README.md
uv run python -m f1_predictor.evaluation.explore   # exploration report -> output/exploration/ + docs/exploration.md
```

Every `f1` command reads `config/config.yaml` (`--config PATH` for another file). Library functions
take explicit arguments; only the CLI reads the config.

Python >= 3.13, Ruff line length 100, rules E/F/I/UP/B.

## Layout

The layout per folder and module lives in `docs/development.md`. It is imported here, so
it is always in context:

@docs/development.md

Rules for agents that are easy to miss in it:

- `RacePredictor` (`models/baselines.py`): `fit(train_df)` returns the predictor and
  `predict(race_df)` returns a `pd.Series` of unique ranks 1..n with the same index as
  `race_df`. Every model implements it and must pass the contract test in
  `tests/test_models.py` (both baselines and each family in `MODEL_FAMILIES`). Every family in
  `MODEL_FAMILIES` also has `score(race)` (higher is better), the input of the odds.
- Models read only `feature_columns(config)`.
- Use the constants in `paths.py`, not relative paths. Library defaults like `data_dir=RAW_DIR` are
  bound at import, so tests pass explicit paths.
- A new command that writes files needs a redirect in `test_pipeline.py` (`_redirects`), or the
  repo-snapshot guard (`data/`, `output/`, `README.md`) fails the test.
- Tests never read `data/` and never write to `output/` or `README.md`.
- Bump `schema_version` when a JSON field is removed or renamed (contract in `docs/usage.md`).

## Domain rules that are easy to get wrong

- **No leakage.** Features for race N use only races before N plus N's qualifying. Use
  `shift(1)` before rolling/expanding per driver; aggregate per (team, race) before shifting
  team features. `finish_position`, `position_text`, `status`, `points`, `laps`,
  `sprint_points` of race N are labels only.
- `quali_position` (known after qualifying) ≠ `grid` (final grid, may include penalties;
  `0` = pit-lane start). Never mix them between a model and the baseline it is compared with.
- Raw data stays untouched. Special cases (grid 0, DNS, DSQ, missing qualifying) are handled and
  documented in the feature/metric that uses them.
- `status` values changed in the source around 2023-2024: older seasons use `"+1 Lap"`,
  `"Engine"`, etc.; newer ones use `"Lapped"`, `"Retired"`, `"Did not start"`, `"Disqualified"`.
  Any retirement/DNF logic must handle both vocabularies.
- `position_score` (`100 × (1 − MAE / ((k² − 1) / 3k))`) counts only classified drivers:
  numeric `position_text` and status not `Disqualified`/`Excluded` (3 DSQs have a numeric
  `position_text`), renumbered 1..k within that group. All other metrics keep the official
  position of retirements. Definition in `docs/evaluation.md#position-score`.
- Compare models only via `run_backtest` on identical races with the same `min_train_races`.
- Hyperparameters and model choice are made on validation races (≤ 2021) only; the holdout
  (≥ 2022) is for reporting. Don't tune on holdout scores. Rules: hyperparameters per family by
  lowest validation MAE; final model by highest validation podium overlap (tie: winner hit
  rate, then MAE), see `select_final_model`. A second stage (`half_life`, recency weights) scores
  each family's grid winner with and without weights, same rules (`select_configured_models`).
  The grid scores every configuration also with `label: classified` (training on classified
  finishers only), and the committed tuning CSVs come from the manual Linux workflow `tune.yml`.
  The choice lives in `config/config.yaml`;
  `test_configured_models_follow_from_the_selection_rules` checks it against
  `output/backtests/model_tuning.csv` and `model_tuning_half_life.csv`. XGBoost models use no `subsample`: row sampling depends on
  the thread count and breaks reproducibility across machines.
- **Odds.** The odds temperature and retirement option (`odds:` in `config/config.yaml`) are chosen on
  the validation races by the lowest mean Brier score (win, podium, top 10), recorded in
  `output/backtests/odds_tuning.csv`, and checked by `test_configured_odds_follow_from_the_selection_rules`.
  They belong to the scale of the final model's scores. The odds stage of `f1 tune` always tunes the
  final model of the selection rules (the one `model.final` must name), so after a re-tune that changes
  it, copy the temperature with the model choice; `f1 tune --odds-only` (via `tune.yml`, input
  `odds_only`) reruns only that stage. No `odds` section means no odds (an empty `odds:` is an error).
  Simulations (20,000) and seed (0) are fixed in `models/odds.py`; the odds do not change the predicted order or winner.

## Git

- Remote: `origin` (github.com/wiebemermans/F1-Predictor). Branches, commits, co-author lines and
  pushing are covered by the agent instructions above.
