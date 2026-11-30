# CLAUDE.md

F1 race-outcome predictor. Predicts the finishing order of a race **after qualifying, before the
race starts**, using only earlier races plus the qualifying result of that race. Data comes from
the Jolpica-F1 API (Ergast-compatible). Personal hobby project, built phase by phase.

## Required reading

- Working rules for LLMs (Dutch, binding): @.github/agent-instructions.md
- Phased plan with checkboxes (Dutch): `F1-voorspelmodel-stappenplan.md`. Check which phase is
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
  caching, troubleshooting): `docs/automation.md`.

## Language

Docs, docstrings, comments, error messages, and log messages are written in **Dutch**. Keep that
convention in new code and docs. Identifiers are English.

## Commands (run with `uv`, from the repo root; shell is PowerShell on Windows)

```powershell
uv sync --locked                 # install
uv run pytest                    # tests (offline, synthetic data)
uv run pytest --cov              # tests + branch coverage; fails below 90% (as in CI)
uv run ruff check .              # lint
uv run ruff format --check .     # format check (CI runs all three)
uv run f1 fetch                           # data -> data/raw/results_{season}.parquet (config: data)
uv run f1 features                        # feature table -> data/processed/features.parquet
uv run f1 backtest --suite baselines      # baselines -> output/backtest_baselines.csv
uv run f1 backtest --suite features       # feature groups -> output/backtest_features.csv
uv run f1 tune                            # grid on validation seasons -> output/model_tuning.csv (~45 min)
uv run f1 backtest                        # baselines + model.tuned -> backtest_models.csv, model_comparison.csv/.json
uv run f1 train                           # model.final -> output/models/ + output/model_feature_importance.csv
uv run f1 predict --season 2026 --round 22   # after qualifying -> output/predictions/2026-22.json + latest.json
uv run f1 predict --next                  # next race from the calendar; exit 0 with "niets te voorspellen" before qualifying
uv run f1 evaluate                        # pre-race predictions vs. results (+ position score) -> output/prediction_history.json
uv run f1 readme                          # top 3 of the latest pre-race prediction + position score -> two blocks in README.md
uv run python -m f1_predictor.evaluation.explore   # exploration report -> output/ + docs/exploration.md
```

Every `f1` command reads `config/config.yaml` (`--config PATH` for another file). Library functions
take explicit arguments; only the CLI reads the config.

Python >= 3.13, Ruff line length 100, rules E/F/I/UP/B.

## Layout

The layout per folder and module lives in `docs/development.md` (Dutch). It is imported here, so
it is always in context:

@docs/development.md

Rules for agents that are easy to miss in it:

- `RacePredictor` (`models/baselines.py`): `fit(train_df)` returns the predictor and
  `predict(race_df)` returns a `pd.Series` of unique ranks 1..n with the same index as
  `race_df`. Every model implements it and must pass the contract test in
  `tests/test_models.py` (both baselines and each family in `MODEL_FAMILIES`).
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
  position of retirements. Definition in `docs/evaluation.md#positiescore`.
- Compare models only via `run_backtest` on identical races with the same `min_train_races`.
- Hyperparameters and model choice are made on validation races (≤ 2021) only; the holdout
  (≥ 2022) is for reporting. Don't tune on holdout scores. Rules: hyperparameters per family by
  lowest validation MAE; final model by highest validation podium overlap (tie: winner hit
  rate, then MAE), see `select_final_model`. The choice lives in `config/config.yaml`;
  `test_configured_models_follow_from_the_selection_rules` checks it against
  `output/model_tuning.csv`. XGBoost models use no `subsample`: row sampling depends on the
  thread count and breaks reproducibility across machines.

## Git

- Feature branches named `feat/...`, `docs/...`, `chore/...`, `fix/...`; merge via PR into `main`.
  Never push to `main` unless explicitly asked. Remote: `origin`
  (github.com/wiebemermans/F1-Predictor). The automation bot pushing `output/` (and the README
  block) to `main` is the user's explicit choice (see `docs/automation.md`); this rule is for agents. Pull before
  working on `output/` or `README.md` locally: the bot commits there on race weekends.
- The agent instructions mention a Copilot co-author line; that applies to Copilot's commits.
  Commits made by Claude use Claude's own co-author line.
