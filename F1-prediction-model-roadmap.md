# Roadmap: F1 prediction model in Python

Personal project to predict the outcome of F1 races. Check off the tasks (`- [x]`) as you progress.

**Three principles**

1. **Measure before you optimize:** baselines and backtest come before the clever model.
2. **No leakage:** every feature and every split respects the time order.
3. **Small and working, then extend:** after each phase the project must still run.

**Reference:** this project is inspired by [F1-Prediction-Model](https://github.com/ArtuurHeidbuchel/F1-Prediction-Model) and the [accompanying demo](https://artuurheidbuchel.github.io/F1-prediction.html). The core is a prediction after qualifying, using only information from earlier races and the qualifying of the current race. Each race is evaluated walk-forward against the starting order and the championship standings. This project builds that approach further on its own, on Jolpica data; differences in data source and available fields are tracked explicitly.

---

## Overview and planning

| Phase | Content | Time |
|---|---|---|
| 0-2 | Setup, repo, quality tooling | 1 weekend |
| 3 | Fetching data | 1-2 weekends |
| 4 | Exploring data | 1 weekend |
| 5 | Baselines + backtest | 1 weekend |
| 6 | Feature engineering | 2 weekends |
| 7 | The model | 1-2 weekends |
| 8-9 | Config, CLI, tests | 1-2 weekends |
| 10 | Automation | 1 weekend |
| 11 | Cleanup and reorganization | 1 weekend (in two parts) |
| 12 | Model quality | 1-2 weekends |
| 13 | Extensions: odds and Elo | 2-3 weekends |
| 14 | Website (portable F1 page) | 1-2 weekends |
| 15 | Polish and release | 1 weekend |
| – | Backlog (optional ideas) | – |

Plan on roughly 3-4 months as a hobby project.

**Why this order:** the website comes deliberately late. First the repo is cleaned up (phase 11) and the model is improved with what is already there (phase 12), then come extensions that produce something worth showing (phase 13). Only then is the page built, at a moment when there is enough content and the output paths are fixed.

## Target structure of the repo

This is what the repo looks like after phase 11 (cleanup). The website from phase 14 is added later.

```
f1-predictor/
├── .github/
│   ├── agent-instructions.md  # working agreements for LLMs (language, branches, commits)
│   └── workflows/
│       ├── ci.yml              # tests + linting on every push and pull request
│       ├── predict.yml         # every 1.5 hours Fri-Sun: fetch data + predict next race + top 3 in README
│       ├── post-race.yml       # after the race: result, backtests, prediction vs. reality + position score in README
│       └── tune.yml            # by hand: tuning on Linux, results to the branch it runs on
├── config/
│   └── config.yaml         # seasons, features, chosen models, backtest
├── src/f1_predictor/
│   ├── data/               # fetching, caching and loading data, race calendar
│   ├── features/           # feature engineering
│   ├── models/             # baselines, models, training, predicting
│   ├── evaluation/         # metrics, backtests, model selection, history, exploration
│   ├── cli.py              # `f1 fetch`, `features`, `backtest`, `tune`, `train`, `predict`, `evaluate`, `readme`
│   └── config.py, paths.py, output.py, readme.py, runinfo.py   # shared modules (see docs/development.md)
├── tests/                  # offline, with synthetic data and a mini dataset
├── data/                   # in .gitignore (raw/processed/cache)
├── output/
│   ├── predictions/        # JSON per race + latest.json (contract for the website)
│   ├── backtests/          # CSVs of backtests and tuning
│   ├── exploration/        # CSVs of the data exploration
│   ├── model_comparison.json
│   └── prediction_history.json
├── docs/                   # documentation per topic
├── CLAUDE.md               # project context for Claude Code (imports docs/development.md)
├── pyproject.toml
├── README.md               # with the predicted top 3 and the position score of the previous race (updated by the bot)
└── .gitignore
```

---

## Phase 0: Preparation (±1 hour)

**Goal:** a working development environment.

- [x] Install Python 3.13 or newer (`python --version`, requirement according to `pyproject.toml`)
- [x] Install Git and create a GitHub account
- [x] Install an editor (e.g. VS Code + Python extension)
- [x] Install `uv` (docs.astral.sh/uv), or classic `venv` + `pip`
- [x] Configure Git (one-time):
  ```bash
  git config --global user.name "Your Name"
  git config --global user.email "you@example.com"
  ```
- [x] **Documentation updated:** required Python version, uv installation and environment checks are in [`docs/development.md`](docs/development.md).

**Done when:** `python`, `git` and `uv` work in your terminal.

---

## Phase 1: Repo and project skeleton (±1-2 hours)

**Goal:** an empty but professional base on GitHub.

- [x] Create the repo on GitHub (e.g. `f1-predictor`) with a Python `.gitignore` and MIT license, then clone it
- [x] Initialize the project (`jupyter` was removed again in phase 11):

  ```bash
  uv init --package f1-predictor
  cd f1-predictor
  uv add requests requests-cache pandas numpy pyarrow scikit-learn xgboost pyyaml typer
  uv add --dev pytest ruff pre-commit jupyter
  # Optional, only when adding an extension from the backlog (weather, lap times, telemetry):
  # uv add --optional enrich fastf1
  ```

- [x] Create the folder structure (see "Target structure") with an empty `__init__.py` in every package folder
- [x] Extend `.gitignore`: `data/`, `.venv/`, `*.parquet`, `*.sqlite` (requests-cache), `.ipynb_checkpoints/`
- [x] `.gitkeep` in `data/` and `output/`
- [x] Minimal README (title, 2 sentences of purpose, source attribution: data via Jolpica-F1, "work in progress")
- [x] First commit and push, then small and descriptive commits ("add jolpica client")
- [x] Work with feature branches (`feat/fetch-data`) and merge via pull requests
- [x] **Documentation updated:** development environment, current project layout and quality commands described in [`docs/development.md`](docs/development.md) and the [README](README.md).

**Done when:** `uv run python -c "import f1_predictor"` works and the repo is on GitHub.

---

## Phase 2: Quality tooling (±1 hour)

**Goal:** automatic checks from the start.

- [x] Configure Ruff in `pyproject.toml` (line length, import sorting); use `uv run ruff check .` and `uv run ruff format .`
- [x] `.pre-commit-config.yaml` with ruff, then `uv run pre-commit install`
- [x] First test in `tests/test_smoke.py`; `uv run pytest` passes (that smoke test was removed in phase 11)
- [x] CI workflow `.github/workflows/ci.yml`: `uv sync`, `ruff check` and `pytest` on every push and pull request
- [x] **Documentation updated:** test, lint, format and pre-commit instructions are in [`docs/development.md`](docs/development.md); CI behavior is described.

**Done when:** you see a green check mark in GitHub Actions.

---

## Phase 3: Fetching data (±1-2 weekends)

**Goal:** a local, cached dataset with multiple seasons (Jolpica-F1).

- [x] Branch `feat/fetch-data`
- [x] Explore the API in `notebooks/00_api_exploration.ipynb` (structure, strings vs. numbers, pagination); the notebooks were removed in phase 11, the findings are in `docs/data_schema.md` and `docs/data_pipeline.md`
- [x] Record the data schema in `docs/data_schema.md`
- [x] `JolpicaClient` with pagination, pause, retry on 429/5xx and `requests-cache`
- [x] Parse functions for results, qualifying and sprint (`parse.py`)
- [x] `build_season_table` + save as parquet in `data/raw/` (atomic writing)
- [x] CLI: `f1 fetch --start 2014 --end 2026` (skip existing seasons, refresh the ongoing season); since phase 8 the defaults come from `data.start_season` and `data.end_season` in the config
- [x] Error handling per season, exit code 1 on failures
- [x] Tests on synthetic data, no live API (pytest + CI green)
- [x] Merged into `main`
- [x] **Documentation updated:** pipeline, API cache, retries, season files and CLI usage are in [`docs/data_pipeline.md`](docs/data_pipeline.md); columns and data meaning are in [`docs/data_schema.md`](docs/data_schema.md).

**Points of attention:** pit-lane starts (grid = 0), disqualifications/non-starters, sprint points. Do not "fix" anything in the raw data, only document it.

**Done when:** `uv run f1 fetch` delivers parquet files for 5+ seasons and the tests pass.

---

## Phase 4: Exploring data (±1 weekend)

**Goal:** understand the data before modeling, with `src/f1_predictor/evaluation/explore.py` and the generated analysis output.

- [x] Check for missing values, duplicates and domain anomalies; valid exceptions such as `grid = 0` and `laps = 0` do not count as errors
- [x] Spearman correlation between grid position and finish position across all races
- [x] Calculate and report the retirement rate per team
- [x] Also compare retirement rates per circuit and season
- [x] Circuit effects: are some drivers structurally better at certain tracks?
- [x] Calculate and report team strength per season (average finish per team per year)
- [x] Note the findings in [`docs/exploration.md`](docs/exploration.md)
- [x] **Documentation updated:** method, dataset quality, domain check and findings are in [`docs/exploration.md`](docs/exploration.md); the report generator keeps the domain check when regenerating.

**Done when:** you can explain in your own words what the best predictor seems to be and where the noise is.

---

## Phase 5: Baselines and evaluation framework (±1 weekend)

**Goal:** define how you measure success before you build a model. This is the most important phase.

**Prediction moment and data contract**

- The prediction is for the race, after qualifying has taken place and before the race starts.
- For race N, features may only use earlier races, plus qualifying data that was available before race N. Results, points and retirement status of race N are solely labels for evaluation.
- The current Jolpica dataset contains `quali_position`, but no qualifying times. Therefore use the qualifying position for the first version; only add qualifying times as a separate data extension, and document that deviation from the reference.
- Record which starting order the prediction uses. Use `quali_position` as the prediction before grid penalties are processed; use `grid` only when the prediction takes place after the final starting grid is published. Do not mix those definitions between baselines and model.
- There is no current weather data or knowledge of the car's reliability before the race. Historical retirements may only be used as a feature if they were known before the predicted race. Unexpected weather, new failures and grid penalties that become known after the chosen prediction moment are not predicted.

**Metrics** (`evaluation/metrics.py`), calculated per race:

- MAE of the predicted rank versus `finish_position` (lower is better)
- Spearman rank correlation between predicted and actual order (higher is better)
- Winner correct (yes/no; aggregate as a percentage of races)
- Podium overlap (0-3 drivers; optionally also as a percentage with an exact podium)
- Top-10 overlap (0-10 drivers)

All models and baselines must use exactly the same races and the same evaluation rules. Define a fixed, reproducible tie-break for equal prediction scores and missing/invalid classifications; check the metrics by hand on a small example.

**Baselines** (`models/baselines.py`), with the same interface as the later model: `predict(race_df) -> predicted rank`.

- Baseline A: the predicted rank is the starting order according to the chosen prediction moment (qualifying position or final `grid`)
- Baseline B: championship standings before the race, calculated using only points from earlier races (including sprint points where applicable); record the tie-break and point source
- Optional Baseline C: average finish of the last 5 races (not built: that shape is included as a feature in phase 6)

**Walk-forward backtest** (`evaluation/backtest.py`):

```python
results = run_backtest(
    df,
    {
        "qualifying_position": QualifyingPositionBaseline,
        "championship_points": ChampionshipPointsBaseline,
    },
    min_train_races=20,
)
```

The race order is determined from `season` and `round`. The first twenty races are training history; each subsequent race is tested separately with only earlier races as training. Metrics, tie-breaks and output format are in [`docs/evaluation.md`](docs/evaluation.md).

- [x] Prediction moment, starting order used, and exclusions (weather, reliability, late grid penalties) recorded
- [x] Metrics implemented and checked by hand on a small example
- [x] Baselines A and B implemented; championship points are strictly from before the race
- [x] Walk-forward backtest implemented: train on all earlier races, test on the next race; no random split
- [x] Results saved per model, season and race; baseline output in `output/backtests/backtest_baselines.csv`
- [x] **Documentation updated:** metric definitions, baseline rules, tie-breaks, backtest protocol, output and the baseline results are in [`docs/evaluation.md`](docs/evaluation.md).

**Done when:** you have reproducible scores per baseline over the same races, including the chosen prediction moment and evaluation rules. These are the numbers against which your later model will be compared; the starting grid and championship standings are meaningful references, not a guarantee the model must beat.

---

## Phase 6: Feature engineering (±2 weekends)

**Goal:** turn information into predictive variables, without leakage.

**Golden rule:** a feature for race N uses only data from races before N (plus the qualifying of N itself). In pandas: `.shift(1)` before rolling/expanding calculations.

```python
df = df.sort_values(["driver", "race_index"])
df["driver_form_5"] = df.groupby("driver")["finish_position"].transform(
    lambda s: s.shift(1).rolling(5, min_periods=1).mean()
)
```

**Feature groups** (add them one at a time and measure the backtest each time):

- [x] Starting position: `grid` or `quali_position` according to the chosen prediction moment; a qualifying gap to the pole sitter requires qualifying times and falls outside the first version as long as those are not fetched
- [x] Driver form: average finish and points over the last 3 and 5 races, retirement rate
- [x] Team form: average team finish and points over recent races (captures car strength)
- [x] Championship position before the race
- [x] Driver's circuit history (with shrinkage toward the average when there is little data)
- [x] Teammate comparison
- Weather, tire strategy and lap times from practice (FP2 long runs) fall outside this phase; they are in the backlog

**Practical**

- [x] Each feature group in its own function in `features/`, switchable via the config (`FeatureConfig`, read from `config/config.yaml`)
- [x] Leakage test in pytest: artificially change the result of race N and check that the features of race N do not change
- [x] Keep an experiment log (feature, backtest score, conclusion); scores in `output/backtests/backtest_features.csv`
- [x] CLI command `f1 features` that builds a table in `data/processed/`
- [x] **Documentation updated:** meaning, data source, availability at the prediction moment and handling of missing values per feature, building the feature table, the leakage tests and the experiment log are in [`docs/features.md`](docs/features.md).

**Done when:** `f1 features` works and the leakage test passes.

---

## Phase 7: The model (±1-2 weekends)

**Goal:** a first ML model that tries to beat the baselines.

- [x] Start simple: `LinearRegression` or `Ridge` (if that already beats the baseline, your features work)
- [x] Then gradient boosting:
  - Regression (`XGBRegressor`): predict the finish position and sort
  - Learning-to-rank (`XGBRanker`, `rank:pairwise`): group per race, label = `n_drivers - finish_position`
- [x] Model behind the same `fit`/`predict` interface as the baselines
- [x] Conservative hyperparameters (`max_depth` 3-4, low `learning_rate`, few `n_estimators`); tune with time-based validation, not with a random split (tuned on 2015–2021, reported on the holdout 2022–2026; the best trees turned out to be even shallower: depth 2)
- [x] Save the model (`joblib` or `save_model`) in `output/models/` (not in git; rebuild with `train_final_model`)
- [x] Interpretation via feature importance or SHAP (gain and TreeSHAP from XGBoost itself)
- [x] **Documentation updated:** model variants, labels, interface, hyperparameters, tuning protocol, reproducibility, comparison with the baselines, interpretation and limitations are in [`docs/model.md`](docs/model.md).

**Done when:** the model runs in the backtest and you have a fair comparison with the baselines. Doesn't it beat them yet? That is normal; go back to phase 6.

---

## Phase 8: Finishing configuration and CLI (±1 weekend)

**Goal:** make the project usable without changing code.

Original sketch of `config/config.yaml` (the final fields are in
[`docs/usage.md`](docs/usage.md)):

```yaml
data:
  start_season: 2018
  end_season: 2025
features:
  form_windows: [3, 5]
  use_circuit_history: true
model:
  type: xgb_ranker
  params: {max_depth: 3, learning_rate: 0.05, n_estimators: 200}
backtest:
  min_train_races: 20
```

- [x] Load config in one module (`dataclasses`, no extra dependency): `config.py` with validation that rejects unknown keys; the model choice from phase 7 is now in `config.yaml`
- [x] Typer commands: `f1 fetch`, `f1 features`, `f1 backtest`, `f1 predict --season 2026 --round 10`, plus `f1 tune` and `f1 train` (replace the `python -c` calls); `f1 predict` retrains the final model each time on all races before the requested race
- [x] Outputs as JSON in `output/` (directly readable by the website): `output/predictions/{season}-{round}.json` with `latest.json`, and `output/model_comparison.json`
  - Treat the JSON format as a fixed contract: `schema_version`, `generated_at`, model name, race info (season, round, name), predicted order and the backtest summary (`summarize_backtest`)
  - Document the format (in [`docs/usage.md`](docs/usage.md#json-format-contract-for-a-website)), so that any later site (GitHub Pages or your own personal website) depends only on this format and not on the Python code
- [x] `logging` instead of `print`
- [x] Fixed random seeds (`random_state=0`, no `subsample`); store config and commit hash with every run (`run` block in every JSON, git info in the model metadata)
- [x] **Documentation updated:** configuration fields with defaults and allowed values, CLI commands with examples, output files, the JSON format and common errors are in [`docs/usage.md`](docs/usage.md); README, `CLAUDE.md` and the phase documents use the CLI.

**Done when:** a stranger can clone your repo and reach a prediction in four commands.

---

## Phase 9: Extending tests (ongoing)

- [x] Unit tests for metrics, feature functions and baselines (supplemented with the retries of the Jolpica client, invalid input and the missing CLI paths)
- [x] Leakage test (see phase 6), now on three levels: features (including `grid` of race N), a contract test for every `RacePredictor` (same prediction without label columns) and backtest/prediction
- [x] Integration test with a mini dataset (3 completed races and 1 upcoming race, `tests/fixtures/jolpica_mini.json`) through the entire CLI pipeline, with a safety net that fails if the repo output changes
- [x] Measure coverage with `pytest-cov` (a meaningful percentage, no 100% obsession): branch coverage, lower limit 90%, at completion 96.8%
- [x] CI runs all tests on every pull request, now with coverage and a coverage table in the run summary
- [x] **Documentation updated:** running tests and coverage locally, overview per test file, what the integration test covers, leakage and CI checks and guidelines for new tests are in [`docs/testing.md`](docs/testing.md).

---

## Phase 10: Automation with GitHub Actions (±1 weekend)

**Goal:** the project runs itself.

- [x] `predict.yml` with `schedule` (cron) and `workflow_dispatch`: fetch data, predict the next race, write to `output/` and commit (`f1 fetch` + `f1 predict --next`; the bot only commits `output/` to `main`, and only when there is a substantive change; since November 2026 `f1 readme` also puts the predicted top 3 in the README)
- [x] Smart scheduling: qualifying is usually on Saturday, so cron on Saturday evening and Sunday morning; determine the "next race" via the F1 calendar (qualifying falls between Saturday 04:00 and 21:00 UTC and sometimes on Friday, so the cron runs from Friday through Sunday, since November 2026 every 1.5 hours because GitHub dropped many scheduled runs; the Jolpica calendar decides whether qualifying has already started and been processed)
- [x] Second workflow after the race (Monday): fetch the actual result, update the backtest, compare prediction vs. reality (`post-race.yml` on Monday, Tuesday as a retry: the three backtest suites and `f1 evaluate` to `output/prediction_history.json`; a prediction from before the race is never replaced by a retrospective one; since November 2026 every 3 hours on Monday and Tuesday, and `f1 readme` then puts the position score in the README)
- [x] Cache dependencies and the FastF1 cache in Actions (uv cache via `setup-uv`; FastF1 is not used, so instead the raw Jolpica data `data/raw/`, per year in the Actions cache)
- [x] Remember: scheduled workflows can be delayed or skipped and are disabled after 60 days of inactivity (roughly a dozen scheduled attempts per qualifying-to-race window, but no guarantee: when in doubt, start manually; turn them back on after the winter break with `gh workflow enable`)
- [x] Keep the computation here, even if there is later a home server of your own: that server then only fetches the latest JSON (`git pull` or raw URL) and does not need to run Python/ML. Alternative: the same CLI via cron on the server (`uv run f1 fetch && uv run f1 predict --next`)
- [x] **Documentation updated:** triggers, schedule, permissions (no secrets, only `contents: write`), generated files, manually re-running and troubleshooting are in [`docs/automation.md`](docs/automation.md); `--next`, `f1 evaluate` and the JSON contract of `prediction_history.json` in [`docs/usage.md`](docs/usage.md), the new tests in [`docs/testing.md`](docs/testing.md).

---

## Phase 11: Cleanup and reorganization (±1 weekend, in two parts)

**Goal:** a tidy repo with a logical layout, before new functionality is added.
After this phase everything works as before; only the structure and documentation change.

**Timing:** the bot commits to `output/` during race weekends, so the phase is split into two pull
requests. Part 1 (repo hygiene, code structure and documentation, without touching `output/`) can
start right away. Part 2 (reorganizing the `output/` folder, running the workflows manually and the
release) starts only after the last race of 2026 (6 December) and the last scheduled `post-race.yml`
run (Tuesday 8 December), so from Wednesday 9 December, and always after a `git pull`. (Part 2
started on Monday 7 December, right after the last bot commit of the season: the remaining runs
only commit if Jolpica corrects a result.)

**Repo hygiene**

- [x] Delete branches that are already merged into `main` (locally and on `origin`) as soon as part 1 is merged; turn on "Automatically delete head branches" on GitHub (setting of the repo owner; it was already on and `origin` only has `main`, and the three merged local branches `chore/english-translation`, `feat/readme-result` and `fix/translation-followups` were deleted on 2026-12-07)
- [x] Remove `notebooks/` (the findings are in [`docs/data_schema.md`](docs/data_schema.md) and [`docs/data_pipeline.md`](docs/data_pipeline.md): API structure, numbers as text and pagination per row) and remove the dev dependency `jupyter` (`uv.lock` loses 84 packages; not a single remaining package changes version)
- [x] Trim `.gitignore` to the rules that apply to this project (was ~200 lines of GitHub template, now 29 lines with group comments; `/site` was removed, because it would ignore the website folder from phase 14; no tracked file is ignored and the same local files remain ignored)
- [x] Remove `tests/test_smoke.py` (every other test already imports the package; the test overview in [`docs/testing.md`](docs/testing.md) is updated)

**Code structure**

- [x] Move `load_all_results` from `evaluation/explore.py` to `data/`: `features/` and `models/` may not depend on the exploration report (now `data/load.py`, also as a replacement for the private duplicate `_load_raw_results` in `backtest.py` that three other modules imported; on the local data both give the same frame, so the output does not change)
- [x] Put calendar logic (`next_race`, `race_to_predict`) from `models/predict.py` in its own module, with the related tests separate (`data/calendar.py` and `tests/test_calendar.py`; `cli.race_to_predict` still exists, so the tests that replace it work unchanged)
- [x] Check once for unused code and dependencies (e.g. `uvx vulture`, `uvx deptry`); do not add a new dependency (only false alarms, so nothing removed: vulture on `src` and `tests` reported the Typer commands `tune` and `evaluate`, the fields of `QualitySummary` and the parameter `timeout` of a test session; deptry only reported `pyarrow`, the parquet engine of pandas)

**Folder `output/`**

- [x] Group the CSVs: `output/exploration/` (exploration, was `phase4_*.csv`, now without the `phase4_` prefix) and `output/backtests/` (backtests, tuning, model comparison, feature importance; those keep their name) (the 12 CSVs moved with `git mv`)
- [x] The JSON for the website stays at the top: `predictions/`, `model_comparison.json`, `prediction_history.json` (only `model_comparison.csv` moved; the contract in [`docs/usage.md`](docs/usage.md) is unchanged, so `schema_version` stays 1)
- [x] Adjust `paths.py`, workflows, tests (`test_workflows.py`, the repo snapshot check in `test_pipeline.py`) and docs; delete old files (`paths.py` got `BACKTESTS_DIR` and `EXPLORATION_DIR`; the workflows and `test_workflows.py` needed no change, because they stage all of `output/`; the redirects in `test_pipeline.py` mirror the new layout, guarded by a test; no file is left at the old paths)
- [x] Regenerate the exploration report with the full 2026 season (`uv run python -m f1_predictor.evaluation.explore`); the figures in `docs/exploration.md` came from an earlier state (now through round 23: 275 races; the generator also holds the polished wording of the report, so a regeneration only changes figures and paths)
- [x] After the move, run both automation workflows once manually (`workflow_dispatch`) and check that they do not commit anything unexpected (2026-12-07: before the merge `post-race.yml` ran on the branch and its artifact was byte-identical to the branch, with nothing at the old paths; after the merge both ran on `main` without a commit: `predict.yml` found no upcoming race in the 2026 calendar, `post-race.yml` found no new result)

**Documentation**

- [x] Docs per topic instead of per phase: e.g. `phase4_exploration.md` → `exploration.md`, `phase5_baselines.md` → `evaluation.md`; README links without phase numbers (also the titles, the running text, the references in code and the help text of `f1 backtest`; the `phase4_*.csv` names followed when `output/` was reorganized)
- [x] One place for the current results (model vs. baselines); other docs link to it instead of repeating numbers ([`docs/model.md`](docs/model.md#comparison-with-the-baselines) with the date, the number of races and `output/model_comparison.json` as the source)
- [x] Refresh the numbers in [`docs/model.md`](docs/model.md#comparison-with-the-baselines) from `output/model_comparison.json` and honestly reread the conclusions: among others the summary, "Winner versus pole sitter", "New races as an independent test" and the sentence about the holdout in the README (now the final state of the 2026 season, run of 2026-12-07: on the holdout the final model gets fewer winners than the pole sitter, 52.2% (60 of 115 races) against 58.3% (67), but the most podium places of all models, 2.052 per race against 1.922 for the qualifying order)
- [x] Remove duplicate explanations (e.g. project layout in `CLAUDE.md` and `docs/development.md`) (the layout now only lives in [`docs/development.md`](docs/development.md), `CLAUDE.md` imports that and keeps only the agent rules; the README command list, the CI paragraph in `development.md` and the output table in `model.md` have also become links)
- [x] Align `.github/agent-instructions.md` and `CLAUDE.md` (among others the Copilot co-author line) (the co-author line per tool, the language rule, the branch prefixes with pull requests and the exception for the bot now live in `agent-instructions.md`; `CLAUDE.md` refers to it)
- [x] Release/tag `v0.1.0` after the reorganization of `output/` and the manual workflow runs: milestone "the pipeline works from data to automatic prediction" ([release `v0.1.0`](https://github.com/wiebemermans/F1-Predictor/releases/tag/v0.1.0), annotated tag on the merge commit of part 2, 2026-12-07)
- [x] **Documentation updated:** new paths, file names and layout are in README, `CLAUDE.md` and the docs; no dead links (the moved CSVs have their new paths in `CLAUDE.md`, the docs and this roadmap, the exploration CSVs are now in the output table of [`docs/usage.md`](docs/usage.md#output-files), and a link check over all Markdown files finds 0 dead links)

**Done when:** tests, coverage and Ruff pass, both workflows run with the new paths, and
the README leads a new reader to the right docs without detours.

---

## Phase 12: Model quality (±1-2 weekends)

**Goal:** improve what is there before adding more: fix inputs that are wrong, take noise out of the training labels and make one platform the source of the tuning. Same rules as phases 5-7: no leakage, choices made on the validation seasons (≤ 2021), the holdout (≥ 2022) only for reporting.

**Why now:** the final model beats the qualifying order by about 0.07 positions MAE on the validation races and 0.10 on the holdout (about two standard errors), and the four model families are within noise of each other ([model.md](docs/model.md#comparison-with-the-baselines)). More models or feature groups are unlikely to change that; cleaner input and one platform make every reported number more trustworthy.

**Tuning on Linux**

- [x] Manual workflow `.github/workflows/tune.yml` (`workflow_dispatch` only): `f1 fetch` and `f1 tune` on the Linux runner, commits `model_tuning.csv` and `model_tuning_half_life.csv` to the branch it runs on and refuses to run on `main` or a tag; copying the choice into `config/config.yaml` stays a human step (built 2026-12-09; its first run is the Linux baseline below; [automation.md](docs/automation.md#tuning-on-linux-tuneyml))
- [x] Linux baseline tune of the unchanged code: record the platform effect (Windows → Linux) per family before the changes below (2026-12-09, workflow run 48373525024: Ridge and the baselines are identical, all 144 XGBoost grid rows differ by up to 0.072 MAE, and the grid winners of the regression and the pairwise ranker changed (`xgb_regressor_d2_n100_all` and `xgb_ranker_d2_n50_all_quali_pace`); the only half-life that won was `h48` for the pairwise ranker, by 0.012 MAE; [model.md](docs/model.md#the-platform-windows--linux))

**Input and labels**

- [x] Team lineage in `team_form`: a renamed team keeps its history (e.g. `racing_point` → `aston_martin`), and a returning `constructor_id` no longer picks up stale races (Sauber's team form at the start of 2024 came from its 2018 races, not from the `alfa` years); tests and a before/after feature backtest in the experiment log (100 of the 5,611 rows change; the Ridge feature backtest moves by at most 0.005 MAE, within the noise; [features.md](docs/features.md#team-lineage-team_form-2026-12-09))
- [x] Optional training on classified finishers only (`label: classified`) for every model family: retirements, non-starters and disqualifications (about 15% of the rows) no longer teach the model a back-of-field position; scored in the full tuning grid on the validation races; tests (the grid doubled to 320 configurations; the classified label is chosen in all four families, with a lower validation MAE in 12 of 16 pairs for Ridge, 38 of 48 for the regression, 44 of 48 for the pairwise ranker and 23 of 48 for the ndcg ranker; the validation gain of the final model did not carry over to the holdout, +0.016 MAE against the previously configured model, within the noise; [model.md](docs/model.md#training-on-classified-finishers))

**Re-tune and report**

- [x] Final tune on Linux; configuration by the selection rules; backtests regenerated on Linux (2026-12-09, workflow run 48378681846, 29 min 47 s: Ridge `ridge_a10_classified_h48_upto_championship`, regression `xgb_regressor_d2_n100_classified_upto_championship`, final model `xgb_ranker_d2_n50_classified_all` (the settings of the previous final model on classified finishers), ndcg `xgb_ranker_ndcg_d3_n100_classified_all`; no configured model uses `quali_pace` any more; backtests regenerated by `post-race.yml` on the branch; on the holdout all four models beat the qualifying order on MAE, the final model has the most podium places, by one, and no model beats the pole sitter on winners; [model.md](docs/model.md#comparison-with-the-baselines))
- [x] **Documentation updated:** the tune workflow in [`docs/automation.md`](docs/automation.md) and [`docs/remote_compute.md`](docs/remote_compute.md) (with the measured durations); team lineage and the experiment log in [`docs/features.md`](docs/features.md); the `label` option, the Linux tuning and the new results in [`docs/model.md`](docs/model.md); configuration in [`docs/usage.md`](docs/usage.md); tests in [`docs/testing.md`](docs/testing.md).

**Done when:** tuning, backtests and automation all run on Linux; renamed teams keep their history; the `label` option has been fairly tuned on the validation races; the docs say which change did what, also when nothing helped.

---

## Phase 13: Extensions: odds and Elo (±2-3 weekends)

**Goal:** make the project richer with results worth showing, before the website
is built. Each extension follows the same rules as phases 5-7: no leakage, choices made on the validation seasons (≤ 2021), the holdout (≥ 2022) only for reporting.

**Odds instead of one order (Monte Carlo)**

- [x] Simulate a probability distribution per race: chance of winning, podium and top 10 per driver (2026-12-10): every model family has `score(race)`; 20,000 Plackett–Luce simulations (Gumbel noise on `score / T`, the temperature `T` chosen on the validation races) plus one retirement chance for everyone, the share not classified in the 40 races before the race; the win, podium and top-10 chances add up to 1, 3 and `min(10, n)` exactly. `f1 tune` has a third stage for `T` and the retirement option (rule: lowest validation mean Brier; Linux: `T = 0.1507`, `recent`; the likelihood temperature of 0.267 was too flat); the retirement chance improves podium and top 10 but not the win odds ([model.md](docs/model.md#odds-monte-carlo))
- [x] Fixed seed and a fixed number of simulations, so the output is reproducible: `SIMULATIONS = 20_000`, `SEED = 0` and the random stream `default_rng([SEED, season, round])` with the drivers sorted by `driver_id`; the same race gets the same odds in the backtest, in a retrospective prediction and in a re-run, so `predict.yml` commits nothing without news ([model.md](docs/model.md#method))
- [x] Measure calibration in the walk-forward backtest (e.g. Brier score and a reliability table: does "30% chance" also come out about 30% of the time?): `f1 backtest` scores the odds and a `qualifying_lookup` reference on all 255 races (`backtest_odds.csv`, `odds_comparison.csv`, `odds_reliability.csv`). On the holdout the model odds have a lower mean Brier than the lookup, 0.0805 against 0.0861 (Δ −0.0057, SE 0.0014; validation, in-sample for `T`: −0.0048), and a lower winner log loss, 1.183 against 1.379. Calibration is good in the middle and long shots are slightly too high, but the strongest favourites are under-confident: the 58 win forecasts above 50% won 72% of the time against 58% predicted ([model.md](docs/model.md#results), [evaluation.md](docs/evaluation.md#odds-metrics))
- [x] Add the odds to the prediction JSON as new fields (adding does not require a new `schema_version`; update the contract in [`docs/usage.md`](docs/usage.md)): per driver `win_probability`, `podium_probability`, `top10_probability` and `not_classified_probability`, a top-level `odds` block, an `odds` block in `model_comparison.json`, columns in the `f1 predict` table and a `Win chance` column in the README top 3; `schema_version` stays 1 ([usage.md](docs/usage.md#prediction-outputpredictionsseason-roundjson)). The first prediction with odds will be the 2027 opener

**Elo rating for drivers and teams**

- [ ] Elo ratings updated after every race (pairwise within the field), with strictly the rating from before the race as a feature
- [ ] Choose the K-factor and the reversion to the mean between seasons on the validation seasons
- [ ] As a feature group (switchable via `FeatureConfig`, covered by the leakage tests) and as a separate `RacePredictor` that passes the contract test
- [ ] Measure with `run_backtest` and the feature backtest; conclusion in the experiment log, also if it yields nothing

**Position score per race** (November 2026, before the rest of this phase: `post-race.yml` delivers it after every race)

- [x] Position score defined and implemented in `score_race`: `100 × (1 − MAE / MAE_random)` with `MAE_random = (k² − 1) / (3k)`, only on classified drivers (numeric `position_text`, no disqualification), renumbered 1..k within that group; empty when k < 2; checked by hand (100 for a perfect prediction, average 0 over all orders, edge cases k = 1 and k = 2)
- [x] In the walk-forward backtest: column `position_score` in the backtest CSVs, `model_comparison.csv` and `model_comparison.json`, with the holdout scores in [`docs/model.md`](docs/model.md#comparison-with-the-baselines); the existing metrics, including retirements, remain unchanged. The committed CSVs and JSON get the column at the first run of `post-race.yml` after the merge; `model_tuning.csv` at the next `f1 tune`
- [x] In `output/prediction_history.json`: per race the position score of the prediction and of the qualifying order on the same drivers, `not_classified`, per driver `status`, rank and difference within the classified drivers, and the average in `summary` (new fields, no new `schema_version`)
- [x] `f1 evaluate` shows the score per race and a table per driver (predicted, result, difference) for the last scored race
- [x] README block with the score of the previous race (prediction against qualifying order) and the average over all scored races, with the number of races in brackets; only rewritten when the block changes
- [x] `post-race.yml` updates the README after `f1 evaluate` and commits `README.md` along; `test_workflows.py` checks that for both automation workflows
- [x] Tests checked by hand (predicted winner who retired, disqualification with a number, classified late retirement, mostly retirements), the README block and the race weekend in `test_pipeline.py`; coverage 97.3%
- [x] **Documentation updated:** definition and motivation in [`docs/evaluation.md`](docs/evaluation.md#position-score); JSON fields, `f1 evaluate` and the README blocks in [`docs/usage.md`](docs/usage.md); workflows in [`docs/automation.md`](docs/automation.md); tests in [`docs/testing.md`](docs/testing.md); score column in [`docs/model.md`](docs/model.md); README and `CLAUDE.md`

**Prediction history**

- [ ] Check whether `output/prediction_history.json` contains enough after the last races of 2026 to show (number of races, average scores vs. the qualifying baseline); if needed add fields the website needs
- [x] README block "Latest prediction": added the column `Result` once the race has been scored, with the official result of each predicted driver (`P{n}`, `DNF`, `DNS`, `DSQ`, or `-` if the driver is not in the result); before the race the block is unchanged. The result comes from `output/prediction_history.json` via `f1 readme` (no new source); only rewritten when the block changes; `tests/test_readme.py` and the race weekend in `tests/test_pipeline.py` cover both states; described in [`docs/usage.md`](docs/usage.md#readme-blocks-f1-readme)

- [ ] **Documentation updated** (odds part done 2026-12-10: method, tuning, calibration and limitations in [`docs/model.md`](docs/model.md#odds-monte-carlo), the metrics in [`docs/evaluation.md`](docs/evaluation.md#odds-metrics), the JSON fields in [`docs/usage.md`](docs/usage.md), the workflow in [`docs/automation.md`](docs/automation.md), the tests in [`docs/testing.md`](docs/testing.md); the Elo part is still open): method, calibration and limitations of the odds; definition, parameters and results of Elo; new JSON fields in [`docs/usage.md`](docs/usage.md) and the new tests in [`docs/testing.md`](docs/testing.md).

**Done when:** the prediction for the next race contains calibrated odds, Elo has been fairly
compared with the existing model, and the automation delivers both without manual work.

---

## Phase 14: Website: portable F1 page (±1-2 weekends)

**Goal:** a static page that explains the F1 predictor and shows the results, independent of where
it ultimately runs.

**Where the page can run:** the page is a self-contained component that works under a subpath.
Possible places, without the page itself changing:

- GitHub Pages of this repo: `<username>.github.io/F1-Predictor/`. A later personal GitHub Pages
  site (`<username>.github.io`) can simply link from its home page to this subpath, and with a
  custom domain it automatically gets the same subpath.
- An own website on a home server, e.g. `firstnamelastname.be/projects/f1`: copy the folder or
  periodically fetch the JSON; the server does not need to run Python.

**Building**

- [ ] Static page (HTML, CSS, a little JavaScript) in its own folder, e.g. `site/`, without a build step or framework
- [ ] Portable: only relative paths, the data URL in one variable, nothing that only works on GitHub Pages; the page works under any subpath
- [ ] Reads only the JSON from `output/` (contract in [`docs/usage.md`](docs/usage.md)), never Python code or CSVs
- [ ] Show: prediction of the next race (with odds from phase 13), model vs. baselines from the backtest, history of predictions vs. result, Elo ranking
- [ ] Explanation in plain language: what the model does, the prediction moment, how the backtest works, and what the model does not know
- [ ] Shows when the data was last updated (`generated_at`) and clearly reports when there is no prediction yet
- [ ] Charts only if they add something (e.g. Chart.js); no Streamlit or other server app

**Publishing**

- [ ] Choose how the JSON gets to the page (e.g. a workflow that deploys `site/` and the JSON together to Pages, or fetching via a raw URL) and record that choice. Note: a commit by the bot with the default `GITHUB_TOKEN` does not start other workflows via `on: push`; so let a deploy run as a step in `predict.yml` and `post-race.yml`, via `workflow_run`, or on a schedule
- [ ] Publish via GitHub Pages of this repo as a first, working version
- [ ] Describe local testing (e.g. `uv run python -m http.server` from the right folder)
- [ ] **Documentation updated:** which JSON the site reads, local testing, publishing via Pages, moving to another host, and the meaning and currency of what is shown (e.g. in `docs/website.md`).

**Done when:** the page is online, works from another folder or host without
changes, and is automatically up to date after every race.

---

## Phase 15: Polish and release (±1 weekend)

- [ ] README: what it does, link and screenshot of the site, the backtest results (a short summary with a link to `docs/model.md`, which remains the only place with the figures), installation and usage, project structure (link to `docs/development.md`), methodology, limitations
- [ ] Badges: the CI status is already there; still add Python version and license
- [ ] Description, website link and topics on GitHub (`formula1`, `machine-learning`, `xgboost`)
- [ ] Section "ideas for extension" (refers to the backlog) or `CONTRIBUTING.md`
- [ ] Honestly state what the model does not know (weather, retirements, strategy, grid penalties after qualifying)
- [ ] Release/tag `v1.0.0`
- [ ] **Finish documentation:** check README and docs for correct installation and usage instructions, current backtest results, methodology, data sources, limitations and links. Remove outdated or duplicate instructions.

---

## Backlog (optional, no fixed order)

Ideas for later. Whatever of this is picked up gets its own phase with the same rules.

- [ ] Predict qualifying with practice data (FP1-FP3)
- [x] Keep qualifying times (Q1-Q3) and the gap to the pole sitter as a feature (feature group `quali_pace`, 2026-12-08): no gain in the feature backtest, also not in a validation preview of the final model ([features.md](docs/features.md#gap-to-pole-quali_pace-2026-12-08)); after a new tune (160 configurations) Ridge and the XGBoost regression use it, the final model `xgb_ranker_d2_n50_all` does not ([model.md](docs/model.md#tuning-result)); since the Linux tune of 2026-12-09 no configured model uses it ([model.md](docs/model.md#tuning-result))
- [x] Weigh recent races more heavily (sample weights with a half-life), because of regulation changes (`half_life` per model family and a second tuning stage `f1 tune --half-life-only`, 2026-12-08): every half-life (12, 24, 48 and 96 races) made every family worse on the validation races, so nothing is configured and the final model stays `xgb_ranker_d2_n50_all`; whether it helps right after a regulation change cannot be measured yet, because 2022 and 2026 are in the holdout ([model.md](docs/model.md#second-stage-recency-weights)); on Linux (2026-12-09) the rules give only Ridge a half-life of 48 races, 0.001 better in MAE ([model.md](docs/model.md#second-stage-recency-weights))
- [x] More history before 2014 (e.g. from 2010: no refuelling and today's points system), because the half-life stage showed that older races still help the models (2026-12-10): with `min_train_races: 97` the same 140 validation races are scored as with the data from 2014 (the baselines are identical). A preview of the four tuned models and a full re-tune on Linux gave no clear gain: 266 of the 320 configurations improved, but not the best ones, and the re-tuned final model had a 0.044 higher validation MAE than the current one (3.5597 against 3.5156), so the rule fixed in advance says keep the start at 2014; weighting recent races more did not help either, and the holdout was only reported afterwards ([model.md](docs/model.md#more-history-20102013)). The team lineage in `team_form` now also covers 2010–2013 (`virgin`, `lotus_racing`; [features.md](docs/features.md#more-history-20102013-2026-12-10)); 2006–2009 is not pursued
- [ ] A separate winner prediction (e.g. a classifier on "wins this race"), if the odds from phase 13 do not improve the winner enough; the model currently gets fewer winners than the pole sitter. The odds from phase 13 do not change the predicted winner (the favourite is the predicted P1, up to the Monte Carlo noise), so this item stays open ([model.md](docs/model.md#limitations-of-the-odds)). Candidate features: the pole margin (gap P1–P2) or the gap to the car ahead; the gap to pole gave the rankers only 2–3 extra podium places per 140 validation races and no extra winners ([features.md](docs/features.md#gap-to-pole-quali_pace-2026-12-08))
- [x] Decide on which platform `f1 tune` runs: it ran on Windows, the automation runs on Linux, and XGBoost scores differ between the two; for the regression even the order of its two best configurations reverses ([model.md](docs/model.md#tuning-result)) (picked up in [phase 12](#phase-12-model-quality-1-2-weekends): tuning moves to Linux)
- [ ] Run the heavy commands (`f1 tune` and the backtests after it) on another machine, so the laptop stays free: first a manual tuning workflow on GitHub Actions (free for this public repository, roughly 10–25 min, results as a pull request), later the same CLI on a home server; low priority on the laptop already helps now. Running it on Linux also settles the platform item above ([remote_compute.md](docs/remote_compute.md)) (the GitHub Actions part is done in [phase 12](#phase-12-model-quality-1-2-weekends): the Tuning workflow; a home server stays an idea)
- [ ] Weather data (e.g. Open-Meteo, free) and rain chance as a feature
- [ ] Tire strategy and lap times from practice (FP2 long runs), e.g. via FastF1
- [ ] Model comparison: LightGBM, CatBoost
- [ ] Docker for a reproducible environment
- [x] Cap XGBoost at about 4 threads (runtime argument `threads`, default 4, outside the model parameters, 2026-12-09): on an idle machine a whole backtest is not faster than with all 20 threads, but also not slower (the single-fold gain did not repeat), and the machine stays usable. Predictions, metadata and the prediction JSON are byte-identical. A GPU does not help ([model.md](docs/model.md#reproducing))
- [x] Run the tuning in parallel (`f1 tune --power low|high`, `--workers`/`--threads`, a progress line and `--resume` after an interruption, 2026-12-09): one thread per worker works best; `low` (4 × 1) is 3.3× and `high` (8 × 1) 4.5× faster than sequential in the timing run, with byte-identical results at every setting. The half-life stage now takes about 1 min ([model.md](docs/model.md#reproducing), [usage.md](docs/usage.md#parallel-tuning-f1-tune))
  - [x] Full run before the PR (2026-12-09): `f1 tune --power high` took 6 min 44 s instead of about 2 h, reproduced `model_tuning.csv` and `model_tuning_half_life.csv` byte for byte, and the configuration still follows the selection rules
- [ ] **Update documentation (with each extension picked up):** data sources, configuration, usage, validation and new limitations; update README and relevant docs.

---

## Pitfalls to remember

- **Data leakage:** never use information you did not have before the race; always split by time, never randomly.
- **Little data:** ~24 races per season, so keep the model simple and watch for overfitting.
- **Rule changes:** regulation changes (e.g. 2022, 2026) make old seasons less relevant; consider weighting recent seasons more heavily (see the backlog).
- **Noise:** safety cars, rain, retirements and grid penalties are unpredictable. A model that only slightly beats the starting grid is already a good result.
