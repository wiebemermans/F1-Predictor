# CLAUDE.md

F1 race-outcome predictor. Predicts the finishing order of a race **after qualifying, before the
race starts**, using only earlier races plus that race's qualifying. Data: Jolpica-F1 API
(Ergast-compatible). Personal hobby project, built phase by phase.

## Docs (read only what the task needs)

- `docs/development.md`: where the code lives, per module. Read it before structural changes.
- `docs/usage.md`: CLI commands, `config/config.yaml` fields, output files, JSON contract.
- `docs/data_schema.md`: columns, which are pre-race vs. labels, how fetching works.
- `docs/features.md`: feature definitions, special cases, leakage tests.
- `docs/evaluation.md`: baselines, backtest rules, metrics (incl. position score, odds metrics).
- `docs/model.md`: model variants, tuning protocol and durations, selection rules, odds method.
- `docs/testing.md`: test layout, coverage floor, rules for new tests.
- `docs/automation.md`: GitHub Actions (schedule, bot commits, `tune.yml`).
- `F1-prediction-model-roadmap.md`: open phases. Read it when working on a phase; tick boxes and
  update that phase's docs when a task is done.
- `docs/history/`: archive of finished phases and old experiments. Don't read unless asked.
- `docs/exploration.md` and `output/`: generated reports. Don't read unless the task is about them.

## Commands (`uv`, from the repo root; shell is PowerShell on Windows)

```powershell
uv sync --locked
uv run pytest                    # offline, synthetic data
uv run pytest --cov              # branch coverage; fails below 90% (as in CI)
uv run ruff check .
uv run ruff format --check .     # CI runs these last three
```

Run the tests after every change.

All `f1` commands (`fetch`, `features`, `backtest`, `tune`, `train`, `predict`, `evaluate`,
`readme`) are in `docs/usage.md`. `f1 tune` is heavy (320 configurations, ~15–30 min). Don't run
it unless asked. Every `f1` command reads `config/config.yaml`. Library functions take explicit
arguments; only the CLI reads the config. Python ≥ 3.13, Ruff line length 100, rules E/F/I/UP/B.

## Code rules that are easy to miss

- `RacePredictor` (`models/baselines.py`): `fit(train_df)` returns the predictor and
  `predict(race_df)` returns a `pd.Series` of unique ranks 1..n with the index of `race_df`.
  Every model passes the contract test in `tests/test_models.py`. Each family in `MODEL_FAMILIES`
  also has `score(race)` (higher is better), the input of the odds.
- Models read only `feature_columns(config)`.
- Use the constants in `paths.py`, not relative paths. Defaults like `data_dir=RAW_DIR` are bound
  at import, so tests pass explicit paths.
- Tests never read `data/` and never write to `output/` or `README.md`. A new command that writes
  files needs a redirect in `test_pipeline.py` (`_redirects`), or the repo-snapshot guard fails.
- Bump `schema_version` when a JSON field is removed or renamed (contract in `docs/usage.md`).
- Everything is in English: docs, docstrings, comments, messages, identifiers, test names.

## Domain rules that are easy to get wrong

- **No leakage.** Features for race N use only races before N plus N's qualifying. `shift(1)`
  before rolling/expanding per driver; aggregate per (team, race) before shifting team features.
  `finish_position`, `position_text`, `status`, `points`, `laps`, `sprint_points` of race N are
  labels only.
- `quali_position` (after qualifying) ≠ `grid` (final grid, may include penalties; `0` = pit-lane
  start). Never mix them between a model and the baseline it is compared with.
- Raw data stays untouched. Special cases (grid 0, DNS, DSQ, missing qualifying) are handled and
  documented in the feature or metric that uses them.
- `status` vocabulary changed around 2023–2024 (`"+1 Lap"`, `"Engine"` → `"Lapped"`, `"Retired"`,
  `"Did not start"`, `"Disqualified"`). Retirement/DNF logic must handle both.
- `position_score` counts only classified drivers (numeric `position_text`, status not
  `Disqualified`/`Excluded`), renumbered 1..k. Other metrics keep official positions
  (`docs/evaluation.md#position-score`).
- Compare models only via `run_backtest` on identical races with the same `min_train_races`.
- Tuning and model choice use validation races (≤ 2021) only; the holdout (≥ 2022) is for
  reporting. The rules are in `docs/model.md` and `select_configured_models`. The choice in
  `config/config.yaml` (`model.tuned`, `model.final`, `odds`) must follow from the committed
  `output/backtests/model_tuning.csv`, `model_tuning_half_life.csv` and `odds_tuning.csv`, which
  `test_configured_models_follow_from_the_selection_rules` and
  `test_configured_odds_follow_from_the_selection_rules` check. Those CSVs come from the Linux
  workflow `tune.yml`. After a re-tune that changes the final model, copy its odds temperature too.
- XGBoost models use no `subsample`: row sampling depends on the thread count.

## Git

- Remote `origin` (github.com/wiebemermans/F1-Predictor). Check branch, remote and working tree
  before changes, commits or pushes; preserve the user's uncommitted work.
- Work on a branch prefixed `feat/`, `docs/`, `chore/` or `fix/`, merged into `main` via a pull
  request. Never silently rename or abandon a branch; ask before switching if it could move
  changes. Push only when asked, never to `main` unless explicitly asked.
- Commit per logical change with clear messages, unless the user says otherwise.
- Commit only files of the agreed change. No secrets, caches or generated files, except the
  deliberately versioned `output/`.
- Co-author line under every commit, literally: Claude
  `Co-Authored-By: Claude <noreply@anthropic.com>` (model name after `Claude` optional); Copilot
  `Co-authored-by: Copilot <223556219+Copilot@users.noreply.github.com>`.
- `github-actions[bot]` pushes `output/` and two README blocks straight to `main` on race weekends
  (the user's choice, not a rule for agents). Run `git pull` before working on those locally.

## How to work with me

- Reply in the language of my message (English or Dutch).
- Balanced answers: the answer plus a brief explanation of the why.
- Feedback on my code and ideas: direct but constructive. Point out flaws and better approaches.
- Coding: plan first, then implement after I agree, with a compact explanation as you go.
- Ask before adding dependencies.

## Orchestrating subagents

A top model orchestrates; cheaper models are subagents that do the work.

- Give each subagent a numbered plan up front.
- Each subagent appends one line per milestone to `.progress/<name>.log` (step number plus what
  just finished), so I can follow along with `tail -f`.
- Report the current step (e.g. 3/7), not a guessed percentage.
- I also check `/tasks` to see what's running.
