# Tests

The test suite guards three things: that each step of the pipeline does what the documentation
promises, that no information from after the prediction moment leaks into a prediction, and that
output for a website follows the fixed JSON format. All tests run offline on small synthetic data:
no network, no real Jolpica data, and no writes outside a temporary folder. The full suite takes
less than a minute.

## Running the tests

From the repository root:

```powershell
uv run pytest                              # all tests
uv run pytest tests/test_pipeline.py       # only the integration test
uv run pytest -k leakage                   # tests with "leakage" in the name
uv run pytest --cov                        # all tests plus coverage, fails below 90%
uv run pytest --cov --cov-report=html      # same, with an HTML report in htmlcov/
```

`uv run pytest` without `--cov` does not measure coverage and stays faster while you work.

## Coverage

Coverage is measured with `pytest-cov`; the settings are in `pyproject.toml` under
`[tool.coverage.run]` and `[tool.coverage.report]`. The package `f1_predictor` is measured,
including branches. Below **90%** the run fails (`fail_under`), locally with `--cov` and in CI. 100%
is not the goal: a test that only executes a defensive line adds little. Code that runs in a worker
process of the parallel tuning is not measured; with one worker the same function runs in the test
process, so the tests cover it that way.

## Overview of the test files

One file per module area; read the file for the details.

| File | Covers |
|---|---|
| `test_data.py` | Jolpica client (pagination, retries, pause, cache), parsing, season files, `fetch_seasons`, the calendar, `load_all_results` |
| `test_calendar.py` | `next_race` and `race_to_predict` with a fixed clock |
| `test_explore.py` | the exploration report and the CSVs it writes |
| `test_evaluation.py` | metrics, the position score, baselines, the walk-forward backtest, Ridge |
| `test_features.py` | every feature group, team lineage, `retirement_mask`, leakage tests, the feature table and `f1 features` |
| `test_elo.py` | the Elo rating (`features/elo.py`), the `elo` feature group and `EloPredictor` |
| `test_models.py` | the `RacePredictor` contract and `score(race)` for every baseline and family (both labels, with `half_life`), XGBoost models, recency weights, the classified label, thread counts, feature importance |
| `test_odds.py` | the Monte Carlo simulation (identities, determinism, retirement rate), `race_odds`, `OddsConfig`; the `position` retirement rates (bands, shrinkage, missing-qualifying bucket, no leakage, clip), `not_classified_rates`, `odds_from_rates` |
| `test_odds_evaluation.py` | the odds metrics (Brier, log loss, reliability, `qualifying_lookup`, summary, `select_odds`), tie order `none` < `recent` < `position` in `select_odds` |
| `test_odds_backtest.py` | `walk_forward_folds`, `run_odds_tuning`, `run_odds_backtest`, `odds_payload`; three retirement options per temperature, tuning rows equal `race_odds`, `brier_not_classified` |
| `test_elo_tuning.py` | the Elo tuning stage: the 225 candidates, `EloBacktest` against `run_backtest`, `run_elo_tuning`, `select_elo`, `f1 tune --elo-only` |
| `test_winner_experiment.py` | the winner experiment: pole margin, no leakage, chances per race, the holdout filter, the adoption rule, determinism |
| `test_rain_experiment.py` | the rain experiment: the recorded labels, the reference equals `race_odds`, no leakage, leave one out, the holdout filter, the decision rule, determinism |
| `test_model_selection.py` | `summarize_backtest`, `ModelSpec`, the tuning grid and selection rules, the tuning stages, parallel tuning and resume, the three `config.yaml` guard tests, `model_comparison.json`, the CLI of `backtest`, `tune`, `train` |
| `test_predict.py` | `predict_race` (equals the backtest fold), the JSON contract, `latest.json`, write rules, odds in the prediction, `f1 predict` |
| `test_history.py` | `f1 evaluate`: scores against the result, the position score, the history file; the odds scores per race (`odds_scores`) and `odds_summary` |
| `test_elo_ratings.py` | `f1 elo`: the ratings after the latest race, the JSON written to `output/elo_ratings.json`, the terminal table |
| `test_readme.py` | `f1 readme`: both blocks, the `Result` and `Win chance` columns, line endings, marker errors |
| `test_workflows.py` | the workflows in `.github/workflows/`: existing commands and options, schedules, concurrency, guards of `tune.yml` |
| `test_config.py` | reading and validating the config (including `half_life`, `label` and `odds`), `--config`, the hint to `f1 fetch` |
| `test_pipeline.py` | the integration test and the race weekend below |

## Integration test with the mini dataset

[`tests/test_pipeline.py`](../tests/test_pipeline.py) runs the commands the way a new user would
(`fetch`, `features`, the three backtest suites, `train`, `predict` for a race already run and for
an upcoming race, `evaluate`, `elo`, `readme`) through the real CLI, with a temporary `config.yaml` and
README. Only `JolpicaClient.get` is replaced: it returns pages from
[`tests/fixtures/jolpica_mini.json`](../tests/fixtures/jolpica_mini.json), which has invented
drivers and results in the structure of the real API. Three races over two seasons plus one
qualifying-only race cover the special cases: pit-lane start, both `status` vocabularies, a driver
without qualifying, a sprint weekend, circuit history across seasons and a rookie without history.

The tests check that only races that have run end up in the raw data, that every model is scored on
the same races, that the JSON follows the contract (including the odds block), that the
retrospective prediction is trained up to the previous race, and that the README shows the upcoming
race.

**Safety net.** Before and after the pipeline a snapshot is taken of all files in `data/` and
`output/` of the repository and of `README.md` (size and modification time); any difference fails
the test. A new command that writes files needs a redirect in `_redirects` (and the command in
`COMMANDS`) in `test_pipeline.py`. The redirects use the layout of the real `output/`;
`test_redirects_mirror_the_default_output_paths` checks that.

### Race weekend

A second fixture (`weekend`) replays the workflows around round 2 of 2024 with a fixed clock:
`predict --next` on Friday and during qualifying gives nothing; after qualifying it writes the
pre-race prediction (and its top 3 in the README) and a later run rewrites nothing; after the result
comes in (`fetch --force`) a retrospective `predict` leaves the pre-race prediction alone; `evaluate`
scores the pre-race prediction (a retirement does not count in the position score) and `readme`
adds the score block and the `Result` column. The same snapshot guard applies.

**Not covered.** The real API, `f1 tune` on the real grid (the stages have tests with synthetic
data), model quality (see [model.md](model.md)) and the workflows on GitHub (`test_workflows.py`
only checks their contents; see [automation.md](automation.md)).

## Guarding against leakage

A prediction for race N may only use earlier races and the qualifying of N. This is tested on
three levels:

1. **Features** ([`test_features.py`](../tests/test_features.py), details in
   [features.md](features.md#leakage-tests)). Changing the result and final grid of race N does not
   change the features of race N; leaving out races after N changes nothing; the result of a
   teammate in race N does not count. These tests run with all groups enabled, so new groups fall
   under them automatically; the `elo` group is one of them.
2. **Predictors** ([`test_models.py`](../tests/test_models.py)). Every `RacePredictor`, so all three
   baselines (`EloPredictor` included) and every family in `MODEL_FAMILIES`, must meet the same
   contract. The prediction stays
   identical when the label columns of the race are missing, and so does the `score` of every family
   (the input of the odds). The ranks are unique 1..n with the index of the race. The input stays
   untouched. A new model family falls under it automatically.
3. **Backtest and prediction.** The backtest only trains on strictly earlier races
   ([`test_evaluation.py`](../tests/test_evaluation.py)). A prediction for a race that has already
   run equals the backtest fold and ignores that race's result
   ([`test_predict.py`](../tests/test_predict.py)); the same holds for its odds
   (`test_predict.py`, `test_odds.py`).

In addition, `test_configured_models_follow_from_the_selection_rules`,
`test_configured_odds_follow_from_the_selection_rules` and
`test_configured_elo_follows_from_the_selection_rules` check that `config/config.yaml` follows from
the committed tuning CSVs (validation races only; the Elo check reads `elo_tuning.csv`). These are
the only tests that read them.

## CI

[`.github/workflows/ci.yml`](../.github/workflows/ci.yml) runs on every pull request and every push
to `main`:

1. `uv sync --locked` (the pinned versions from `uv.lock`);
2. `uv run ruff check .` and `uv run ruff format --check .`;
3. `uv run pytest --cov`: all tests, and an error if coverage drops below 90%;
4. the coverage table in the run summary on GitHub (also when an earlier step fails).

A push or PR that only changes Markdown files, `docs/` or `LICENSE` does not start CI
(`paths-ignore`). `output/` is deliberately not in that list, because the two guard tests above read
the committed tuning CSVs. If CI ever becomes a required check for `main`, a skipped run stays
"pending" and a docs-only PR can no longer be merged; then adjust the configuration.

The scheduled workflows `predict.yml` and `post-race.yml` do not run the tests; they are described
in [automation.md](automation.md). A PR that changes one of those workflows also starts that
workflow on the PR itself (without a commit, with the output as an artifact).

CI runs on Ubuntu, development happens on Windows. The tests therefore use `pathlib` and `tmp_path`
instead of fixed paths. The XGBoost models do not use `subsample`, so the outcome does not depend
on the number of threads.

## Guidelines for new tests

- **Offline.** Replace Jolpica with a fake client (`FakeClient`, `CalendarClient` and
  `ScriptedSession` in `test_data.py`, `ScheduleClient` in `test_calendar.py`,
  `QualifyingClient` in `test_predict.py`, `FixtureClient` in `test_pipeline.py`) and replace
  `time.sleep` with a function that only records the wait time.
- **Deterministic.** Fixed seeds (`np.random.default_rng(0)`, `random_state`); no dependency on
  today's date, except where that is tested on purpose. Code that needs the clock takes a `now`
  argument (like `race_to_predict`); the test passes a fixed time.
- **Shared helpers** live in `tests/helpers.py` (`write_raw_dir`, `save_prediction`,
  `strict_json`); import them with `from helpers import ...`.
- **Small and synthetic.** A few races with four to six drivers. Tests never read `data/` (that
  folder is not in git and is missing in CI). Committed output in `output/` may be read, never
  written.
- **Write only in `tmp_path`.** Pass explicit paths to library functions. A CLI test replaces the
  called function or passes it temporary paths (see `test_pipeline.py`).
- **New behavior, new test; bug fix, first a failing test.** A new model in `MODEL_FAMILIES` and a
  new feature group fall under the contract and the leakage tests automatically. A new command that
  writes belongs in the integration test.
- Test names, comments and messages are in English and describe the expected behavior, as in the
  rest of the project.
