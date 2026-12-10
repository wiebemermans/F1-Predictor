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

Coverage is measured with `pytest-cov`. The settings are in `pyproject.toml` under
`[tool.coverage.run]` and `[tool.coverage.report]`:

- the package `f1_predictor` is measured, including branches (both sides of every `if`);
- the report shows, per file, the lines that no test touches, and skips files that are fully
  covered;
- below **90%** the run fails (`fail_under`), locally with `--cov` and in CI.

Coverage was 96.8% in the first version of the suite, 97.0% after the automation, 97.3% after
the position score and 98.4% after the odds (794 tests). What remains are mostly defensive input checks and the main script of the
exploration report (`explore.py`). A test that only executes such a line without checking
behavior adds little, so 100% is not the goal. The 90% floor leaves room for such lines, but
still catches new code without tests.

Code that runs in a worker process of the parallel tuning is not measured. With one worker the
same function runs in the test process itself, so the tests cover it that way; the test with two
real workers only checks that the outcome is the same.

## Overview of the test files

| File | What it covers |
|---|---|
| `test_data.py` | Jolpica client: pagination, retries on 429/5xx (with `Retry-After`), immediate failure on other 4xx, pause only after real network calls, cache. Parsing of API JSON, including qualifying times (`m:ss.sss` to seconds, missing session, empty time, unknown text raises), the season file (merging qualifying and sprint, missing values, a season without qualifying), `fetch_seasons` (skipping, refreshing, fetching a closed season again if its file lacks the qualifying times, errors per season), the race calendar (start times in UTC, missing time or qualifying, season not yet published, without cache) and loading the season files (`load_all_results`: order, an empty folder). |
| `test_calendar.py` | The next race according to the calendar (`next_race` and `race_to_predict` with a fixed clock: before, during and after qualifying, at the start time, after the last race). |
| `test_explore.py` | The exploration report: data quality, domain check, retirements, circuit effects, and the files it writes (one CSV per table, by default in `output/exploration/`, without the old phase prefix in the name). |
| `test_evaluation.py` | Metrics (with a hand-checked example, perfect and reversed prediction, top 10 with 20 drivers, tied positions, invalid input). The position score: 100 for a perfect prediction, average 0 over all orders of four drivers, edge cases k = 0, 1 and 2, a retired predicted winner does not count, classified late retirements do count, disqualifications (also with a number as `position_text`) do not, missing `position_text`, every metric present. Also baselines A and B, the walk-forward backtest (chronological, only earlier races, the same races per model, invalid input) and Ridge. |
| `test_features.py` | Each feature group (for `quali_pace`: the same-session comparison with the pole sitter in a wet Q3, no Q3, the cap, no time, a race without a pole-sitter time, the pole sitter found by `quali_position` and not by row order; for the team lineage in `team_form`: a rename continues the history, a returning id continues from the team that raced in between, the 2011–2012 renames `virgin` → `marussia` and `lotus_racing` → `caterham` continue team form, `lotus_racing` and `renault` in one 2011 race stay separate lineages, a team without lineage starts empty, two ids of one lineage in the same race are rejected, and the map has no chains or self-references), the status vocabularies of `retirement_mask` (old and new, `Withdrew` counts as a retirement), `FeatureConfig`, the columns a group needs, the leakage tests, the feature table, `f1 features` and the feature backtest. |
| `test_models.py` | The contract of every `RacePredictor` (see [Guarding against leakage](#guarding-against-leakage)), also with a `half_life` and for every family with both the official and the `label: classified` label, and for every family `score(race)`: ranking by it (descending, ties by `driver_id`) equals `predict`, it has the index of the race, it does not change without the race's label columns, and it needs a fitted model and valid drivers (the baselines have no `score`), the XGBoost models (following signal, determinism, groups per race, missing values, parameters) and feature importance. The recency weights: they halve per half-life, have mean 1, do not depend on row order and are all 1 for one race; `season` and `round` are only required with a `half_life`; a huge half-life gives the unweighted ranking in every family and a short one follows the recent races (synthetic data with a reversed signal in the old races); invalid half-lives are rejected; the rankers get exactly one weight per race; `half_life` is in `params` but not passed to XGBoost; an unweighted model passes no weights. The classified label: the model trains only on the classified rows with a target renumbered 1..k per race (a disqualification with a numeric `position_text` is dropped, a late classified retirement is kept, both status vocabularies work), the official label still trains on every row, every driver is still ranked in `predict`, the ranker label runs from k−1 down to 0, the recency weights are computed on the kept rows, the result does not depend on the row order, and invalid or missing inputs (an unknown label, missing `position_text` or `status`, no classified finisher) are rejected; `label` is in `params` but not passed to XGBoost. The thread count: 4 XGBoost threads by default and `threads` overrides it, for fit and predict, without entering `params` or changing the prediction; invalid counts and `n_jobs` are rejected; Ridge accepts `threads`; an old pickle without the attribute falls back to the default. |
| `test_odds.py` | The Monte Carlo simulation (`models/odds.py`): the three identities (the win chances add up to 1, the podium chances to 3 and the top-10 chances to `min(10, n)`, exactly), win ≤ podium ≤ top 10 per driver, fewer than ten drivers always in the top 10, without a retirement chance the win chances follow the softmax of the scores, a huge temperature gives near-uniform odds and a tiny one gives the favourite about one minus the retirement chance, a driver who always retires never wins or reaches the podium, retired drivers stay behind classified ones at any score scale, the same inputs give byte-identical output and another seed another result, the row order changes nothing per driver, a uniform draw of exactly 0 gives no warning, and invalid inputs are rejected. The retirement rate: only the last 40 races of `train` count (also for unsorted rows), fewer races use all of them, retirements, non-starters and disqualifications are not classified, missing columns or an empty history are rejected. `race_odds`: the index and columns, the seed of the season and round, a rate of 0 for `none`, and invalid input. `OddsConfig`: the defaults and the validation. |
| `test_odds_evaluation.py` | The odds metrics (`evaluation/odds.py`, pure functions): the outcomes from the official finish position, hand-computed Brier scores, the winner log loss with its floor and the winner probability, exactly one winner, the reliability table (fixed shape, empty bins as rows, 1.0 in the last bin) and the calibration error, the `qualifying_lookup` reference (the prior by hand, sums, the cap, only the train rows, missing columns), the summary per period (paired difference and standard error, calibration error per event, empty periods skipped, forecasts on other races rejected), the score spread, the temperature candidates (4 significant digits), the rule `select_odds` (lowest Brier, tie-breaks, a real difference is no tie) and the grid edge. |
| `test_odds_backtest.py` | `walk_forward_folds` yields the folds of `run_backtest` (also for unsorted input, and an error without a race to test). `run_odds_tuning`: every candidate on the validation races, the holdout seasons ignored, a warning for a grid edge. `run_odds_backtest`: both forecasts on the same races as `run_backtest`, the odds equal `race_odds` and keep the identities, the three CSVs, the validation summary equals the tuning row of the chosen candidate, reproducible. `odds_payload` groups summary and reliability per period. |
| `test_model_selection.py` | `summarize_backtest` with paired ΔMAE and a position score that skips empty races, `ModelSpec`, the tuning grid (320 configurations: each of the earlier 160 without and with `label: classified`, and the name format with the label before the half-life) and selection rules (also the `half_life` in names, validation and the tie-break: the official label before the classified label, after the alpha and before the half-life; a summary from an older grid is rejected with a rerun hint), the second tuning stage (20 candidates, winner first, keeping the label of a classified winner; only validation seasons; `select_configured_models` with and without the stage and with a stage of other winners), the feature sets (every group used, `all` without `quali_pace`), the check that `config/config.yaml` follows from the committed tuning run (and from the half-life stage), tuning only on validation seasons, the model backtest, the final model (no thread setting in its metadata), `model_comparison.json` (only rewritten on a substantive change) and `f1 backtest`, `f1 tune` (also `--half-life-only`, which skips the grid and fails without a recorded grid or with a grid recorded before the grid changed) and `f1 train`. The odds: `test_configured_odds_follow_from_the_selection_rules` (the committed `odds_tuning.csv` against `config.odds`, and that it belongs to the final model; its check function also rejects a wrong temperature or retirement option, no `odds` section and another model), `comparison_payload` and `write_comparison_json` with the optional `odds` block (after `periods`, `schema_version` unchanged, NaN as `null`), `f1 backtest` with and without an `odds` section (the other suites never run the odds), and `f1 tune` running the odds stage after the half-life stage (also with `--half-life-only`), reporting whether the `odds` section follows the rule, `--odds-only` (only the odds stage on the recorded CSVs, not combined with `--half-life-only`, errors for missing or mismatched recorded CSVs). The CLI tests replace the odds stages (`run_odds_tuning`, `run_odds_backtest`) by stubs, since those read `data/`. The CLI tests of `f1 backtest`, `f1 tune` and `f1 train` take `min_train_races` and the final model from `config/config.yaml` instead of hard-coding them. The CLI `f1 tune` tests use the `recorded_grid` fixture, a synthetic recorded grid in a temporary folder, so they do not read the committed tuning CSVs. Parallel tuning: one worker gives the same summary as one sequential `run_backtest` (with the configurations run costliest first) and logs its progress, two real worker processes write the same file byte for byte, invalid workers, threads and duplicate names are rejected, and a warning above the number of CPUs. Resume: a run stopped after two configurations continues with only the third and writes the same file; stored configurations are only reused for the same data and settings. `f1 tune`: workers and threads from `--power` or `--workers`/`--threads`, invalid values (exit code 2), starting fresh unless `--resume`, removing the checkpoints after success and keeping them after an error. |
| `test_predict.py` | Participant list from qualifying, `predict_race` (retrospectively equal to the backtest fold, ignores its own result, live qualifying with new drivers, too little history), the JSON contract, `latest.json`, the write rules (only on a substantive change, a pre-race prediction stays), the `run` block and `f1 predict` with `--season`/`--round` or `--next`. The odds: a retrospective prediction carries the odds of the same fold (`race_odds` on the same scores and `train`, rounded to 3 decimals) and the `odds` block, the odds ignore the race's own result, an upcoming race including a new driver gets odds with the identities, without an `odds` section there are no odds fields, a second run gives identical odds and rewrites nothing, and the terminal table has the columns `Win`, `Podium` and `Top 10` in whole percents (`format_percent`: `<1%` below 0.5% and for 0, rounding half up). |
| `test_history.py` | `f1 evaluate`: hand-checked scores of a pre-race prediction against the result (also when the two driver lists differ), the position score only on classified drivers (retirement, disqualification with a number, mainly retirements) with rank and difference per driver, only pre-race predictions with a result, the model name per race, an average without races lacking a score, an empty history, not rewriting without a change, the table per race and the table per driver. |
| `test_readme.py` | `f1 readme`: the top 3 in predicted order with a link to the JSON, not rewriting without news, a new GP or a corrected top 3, skipping retrospective predictions, no prediction, CRLF line endings preserved. The `Result` column from the history: the official place `P{n}` (also for a classified late retirement), `DNF`, `DNS`, `DSQ` (also for a disqualification with a numeric place), `-` for a driver who is missing from the result, any other code as it is; no column without a matching history entry or without `drivers`; the column gone again for the next race. The `Win chance` column: after `Qualifying` and before `Result` when the prediction has odds, whole percents with `<1%`, absent without odds (also with a `Result`). The score block: previous race and average with the number of races, skipping races without a score, left untouched without (usable) history or in the old format, updated without a pre-race prediction, rounding. A missing, duplicate or overlapping block, and both blocks in the real `README.md`. Every test passes a temporary history, so the real one is never read. |
| `test_workflows.py` | The workflows in `.github/workflows/`: every `uv run f1 ...` names an existing command with existing options, the two automatic workflows are scheduled, share the concurrency group and only commit from `main`, and both update the README and commit it along: `predict.yml` after `predict`, `post-race.yml` after `evaluate`. The manual `tune.yml` has only the `workflow_dispatch` trigger, its own concurrency group, a guard step before the tuning that fails on `main` or a tag, one push step that only runs on a feature branch and adds only the three tuning CSVs (the artifact has the same three), exactly one tuning step per combination of the two inputs `half_life_only` and `odds_only` (with both set only the odds stage runs), and no cache save step. |
| `test_config.py` | Reading the config, defaults and validation (also invalid and allowed `half_life` values, and `label: classified` in the YAML; the `odds` section: it loads, a missing or null section gives no odds and not defaults, an empty section, unknown keys, an invalid temperature or retirement and a non-mapping are rejected, and it survives the round trip), `--config`, the options of `f1 fetch` and the hint to `f1 fetch` when data is missing for each command. |
| `test_pipeline.py` | The integration test and the race weekend below. |

## Integration test with the mini dataset

[`tests/test_pipeline.py`](../tests/test_pipeline.py) runs the commands the way a new user would:
`f1 fetch`, `features`, the three backtest suites, `train`, `predict` for a race already run and
for an upcoming race, `evaluate` and `readme`. The commands run through the real CLI with a
temporary `config.yaml` and a temporary README (seasons 2023–2024, Ridge and a small XGBoost
ranker, `min_train_races: 1`). The pipeline runs once per test run; nine tests each check one
step. A second run replays a race weekend the way the workflows go through it (see
[Race weekend](#race-weekend)).

**The data.** [`tests/fixtures/jolpica_mini.json`](../tests/fixtures/jolpica_mini.json) contains
race blocks per API path (`2023/results`, `2023/qualifying`, `2024/2/qualifying`, the calendar
`2024`, ...) in the structure of the real API. Drivers, teams, results and qualifying times
(Q1–Q3 for the sessions a driver reached) are invented. Three
races run over two seasons and one race with only a qualifying session:

| Race | Special cases |
|---|---|
| 2023-1 | Pit-lane start (`grid` 0 after P6 in qualifying); statuses `+1 Lap` and `Engine` (old vocabulary); retirement with `R`. |
| 2023-2 | Sprint weekend; a driver without qualifying. |
| 2024-1 | Same circuit as 2023-1 (circuit history across the season boundary); statuses `Lapped` and `Retired` (new vocabulary); a driver without a qualifying time (empty `Q1`, so the cap in `quali_gap_pct`). |
| 2024-2 | Qualifying only: the race has not run yet. A rookie without history replaces a driver. The result (`_result_2024_2`, not an API path) only comes in during the race weekend; there a reserve without qualifying replaces a driver who did qualify, and one driver retires (`R`, unclassified for the position score). |

**What is real and what is not.** Only `JolpicaClient.get` is replaced by a client that returns
pages from the fixture; pagination, parsing and everything after that is the real code. The CLI
functions that read or write files receive the paths of the temporary folder via
`functools.partial`.

**What the test checks.**

- `fetch`: only races that have run end up in the raw data; `grid` 0, both status vocabularies, a
  missing qualifying and sprint points stay as the API delivers them.
- `features`: all feature columns from the config; the starting position comes from qualifying and
  not from the grid; circuit history counts races across the season boundary.
- `backtest`: every model in every suite is scored on exactly the same races;
  `model_comparison.json` is strict JSON with the correct final model. The odds backtest scores the
  final model and the `qualifying_lookup` reference on those same races, writes the three odds CSVs
  and adds the `odds` block (with the 12 bins per event) to `model_comparison.json`.
- `train`: model, metadata and feature importance are in place, trained on all three races.
- `predict`: both predictions follow the JSON contract with ranks 1..n. The retrospective
  prediction is trained up to and including the previous race. The upcoming race gets its
  participants live from qualifying (including the rookie), and `latest.json` points to that race.
  Both carry the `odds` block and the four probability fields per driver, with the identities
  within the rounding.
- `evaluate`: without a pre-race prediction that has a result, the history is empty, but the file
  exists.
- `readme`: the README shows the upcoming race, not the retrospectively predicted one, with the
  `Win chance` column; the score block stays empty as long as no race has been scored.

**Safety net.** Before and after the pipeline, a snapshot is taken of all files in the `data/` and
`output/` folders of the repository and of `README.md` (size and modification time). Any difference
makes the test fail. If a redirect is missing, for example for a new command, the test fails
instead of silently overwriting committed output. For a new command that writes files, add a
redirect in `_redirects` and the command to `COMMANDS`. Inside the temporary `output` folder the
redirects use the layout of the real `output/` (the CSVs in `backtests/`, the JSON files at the
top); `test_redirects_mirror_the_default_output_paths` checks that for every redirected writer
the path relative to the temporary folder equals the default path relative to `OUTPUT_DIR`.

### Race weekend

The fixture `weekend` runs through the steps of the workflows around 2024-2 in its own temporary
folder (qualifying Saturday 15:00 UTC, race Sunday 14:00 UTC), with a fixed clock per step. As in
`predict.yml`, every `predict --next` is followed by a `readme`:

1. `fetch`, then `predict --next` on Friday: nothing to predict; the README stays the same.
2. `predict --next` during qualifying, while Jolpica has no result yet: nothing.
3. `predict --next` after qualifying: `2024-02.json` with `result_known: false`, and its top 3 in
   the README. A later run on Saturday rewrites nothing.
4. The result comes in: `fetch --force` (for `fetch`, 2024 is a completed season).
5. `predict --next` on Sunday evening: the next race is round 3, whose qualifying still has to
   come. A retrospective `predict --season 2024 --round 2` leaves the pre-race prediction and the
   README in place.
6. The three backtest suites and `evaluate`: the history scores the pre-race prediction against the
   result, with the drivers that appear in both lists; the qualifying baseline is checked by hand.
   The retirement (`R`) does not count in the position score: the qualifying order scores 60 (MAE
   0.5 over four classified drivers). The backtest CSVs have the column `position_score`.
7. As in `post-race.yml`, `readme` follows: the score block shows the previous race and the average
   over one race, and the prediction block gets the `Result` column with the official result of its
   three drivers; the test derives the expected labels from the history (`P{n}`, `DNF` for the
   retirement, `-` for the driver who is not in the result).

Here too, the test fails if anything changes in the `data/` or `output/` folder or in `README.md`
of the repository.

**Not covered.** The real API (network), `f1 tune` on the real grid (fixed validation seasons
2015–2021, followed by the half-life stage and the odds stage; the selection rules, the stages
and the parallel run have their own tests with synthetic data), model quality (the data is
synthetic; performance is in [model.md](model.md)) and the workflows themselves on GitHub
(`test_workflows.py` only checks their contents; see [automation.md](automation.md)).

## Guarding against leakage

A prediction for race N may only use earlier races and the qualifying of N. This is tested on
three levels:

1. **Features** ([`test_features.py`](../tests/test_features.py), details in
   [features.md](features.md#leakage-tests)). Changing the result and final grid of race N does not
   change the features of race N; leaving out races after N changes nothing; the result of a
   teammate in race N does not count. These tests run with all groups enabled, so new groups fall
   under them automatically.
2. **Predictors** ([`test_models.py`](../tests/test_models.py)). Every `RacePredictor`, so both
   baselines and every family in `MODEL_FAMILIES`, must meet the same contract. The prediction stays
   identical when the label columns of the race are missing, and so does the `score` of every family
   (the input of the odds). The ranks are unique 1..n with the
   index of the race. The input stays untouched. A new model family falls under it automatically.
3. **Backtest and prediction.** The backtest only trains on strictly earlier races
   ([`test_evaluation.py`](../tests/test_evaluation.py)). A prediction for a race that has already
   run equals the backtest fold and ignores that race's result
   ([`test_predict.py`](../tests/test_predict.py)). The integration test checks that the
   retrospective prediction is trained up to and including the previous race. The same holds for the
   odds: they come from the score of that fold's model and the retirement rate of the 40 earlier
   races, a prediction's odds ignore the race's own result, and the odds of a retrospective
   prediction equal those of the backtest fold (`test_predict.py`, `test_odds.py`).

In addition, `test_configured_models_follow_from_the_selection_rules` checks that the model choice
in `config/config.yaml` follows from the validation races and not from the holdout, and
`test_configured_odds_follow_from_the_selection_rules` does the same for the `odds` section
(the temperature and retirement option follow from `output/backtests/odds_tuning.csv`, which is
made on the validation races only, and the CSV belongs to the configured final model). These are
the only two tests that read the committed tuning CSVs (`output/backtests/model_tuning.csv`,
`model_tuning_half_life.csv` and `odds_tuning.csv`).

## CI

[`.github/workflows/ci.yml`](../.github/workflows/ci.yml) runs on every pull request and every push
to `main`:

1. `uv sync --locked` (the pinned versions from `uv.lock`);
2. `uv run ruff check .` and `uv run ruff format --check .`;
3. `uv run pytest --cov`: all tests, and an error if coverage drops below 90%;
4. the coverage table in the run summary on GitHub (also when an earlier step fails).

A push or PR that only changes Markdown files, `docs/` or `LICENSE` does not start CI
(`paths-ignore`). If even one other file is included, everything runs. `output/` is deliberately
not part of that list, because `test_configured_models_follow_from_the_selection_rules` and `test_configured_odds_follow_from_the_selection_rules` in `test_model_selection.py` read the committed tuning CSVs.
If CI ever becomes a required check for `main`, a skipped run stays "pending" and such a docs-only
PR can no longer be merged; then adjust the configuration.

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
