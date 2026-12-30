# Usage: configuration, CLI and output

Everything runs through a single command line interface (`uv run f1 ...`). Every command reads its
settings from `config/config.yaml`. This document describes the configuration fields, the commands,
the output files with the JSON format for a website, and the most common errors.

## Quick start

From an empty machine (with Git and [uv](https://docs.astral.sh/uv/)) to a prediction:

```powershell
git clone https://github.com/wiebemermans/F1-Predictor.git; cd F1-Predictor
uv sync --locked
uv run f1 fetch
uv run f1 predict --season 2026 --round 22
```

`f1 fetch` fetches all seasons from 2014 onwards (a few minutes the first time; afterwards only the
current season). `f1 predict` predicts the finishing order of one race. That can only be done
**after qualifying**: before that, the list of drivers with their qualifying positions is needed.
The command shows a table and writes the prediction as JSON to `output/predictions/`.
Round 22 of 2026 has already been run, so the example replays it from the earlier races only.
`uv run f1 predict --next` looks up the race itself in the calendar and does nothing as long as
qualifying has not been processed yet; this is also how it runs automatically every race weekend
([automation.md](automation.md)).

## Configuration: `config/config.yaml`

Another file can be used with `uv run f1 --config path/to/config.yaml <command>`. Unknown keys (e.g.
a typo) and invalid values are rejected with a message that names the key. The `data`, `features`
and `backtest` sections are optional; missing fields get the default from the table. The `model`
section is required. The `odds` section is optional too, but without defaults: a missing section
means no odds.

| Field | Default | Allowed values | Meaning |
|---|---|---|---|
| `data.start_season` | `2014` | integer from 1950 | first season for `f1 fetch` |
| `data.end_season` | `null` | `null` or integer ≥ `start_season` | last season for `f1 fetch`; `null` is the current calendar year |
| `features.groups` | all eight groups | `starting_position`, `driver_form`, `team_form`, `championship`, `circuit_history`, `teammate`, `quali_pace`, `elo` | which feature groups are built; must contain at least the groups of every model in `model.tuned`. `quali_pace` (gap to pole) is only used by the feature sets ending in `_quali_pace` ([model.md](model.md#model-variants)). `elo` is measured in the feature backtest ([features.md](features.md#elo)) |
| `features.form_windows` | `[3, 5]` | unique positive integers | windows (in races) for driver and team form |
| `features.rate_window` | `10` | positive integer | window for the retirement rate and the teammate win rate |
| `features.circuit_shrinkage` | `3.0` | finite number ≥ 0 | shrinkage of the circuit deviation toward 0 when history is short |
| `features.elo_k_driver`, `features.elo_k_team` | the tuned values | finite number above 0 | K-factor of the Elo rating: how far one race moves a driver and a team rating ([features.md](features.md#elo)). Also used by the `elo` baseline and `f1 elo` |
| `features.elo_reversion_driver`, `features.elo_reversion_team` | the tuned values | finite number from 0 to 1 | share of the distance to 1500 that a rating loses at a season start |
| `model.final` | (required) | a family from `model.tuned` | final model for `f1 train` and `f1 predict` |
| `model.tuned.<family>` | (required) | `ridge`, `xgb_regressor`, `xgb_ranker`, `xgb_ranker_ndcg` | the chosen configuration per model family; `f1 backtest` compares them with the baselines |
| `model.tuned.<family>.feature_set` | `all` | `all`, `upto_championship`, `all_quali_pace`, `upto_championship_quali_pace` | feature set of the model ([model.md](model.md#model-variants)) |
| `model.tuned.<family>.params` | `{}` | Ridge: `alpha`. XGBoost: every XGBoost parameter except `objective`, `subsample` and `n_jobs`. Every family: `half_life` (finite number of races above 0) and `label` (only value `classified`) | hyperparameters; missing XGBoost parameters get the defaults from `DEFAULT_XGB_PARAMS`. `half_life` gives recent training races more weight ([model.md](model.md#hyperparameters)); without it all races weigh the same. `label: classified` trains only on classified finishers, with their rank within the race as the target; prediction and evaluation are unchanged ([model.md](model.md#hyperparameters)); without it models train on the official finish position |
| `backtest.min_train_races` | `20` | integer ≥ 0 | the first races that only serve as training history; also the minimum number of earlier races for `f1 predict` |
| `odds.temperature` | (none; required if `odds` is present) | finite number above 0 | the noise scale `T` of the Monte Carlo odds of the final model: larger is flatter ([model.md](model.md#odds-monte-carlo)) |
| `odds.retirement` | `recent` | `recent`, `none`, `position` | the chance that a driver is not classified: `recent` is the share of not-classified drivers in the 40 races before the race, the same for every driver; `none` is 0; `position` is the `recent` level times the relative risk of the driver's qualifying band (P1–3, P4–10, P11+, or no qualifying position), estimated from the earlier races ([model.md](model.md#odds-monte-carlo)) |

The feature groups are described in [features.md](features.md), the model families and the tuning in
[model.md](model.md). `subsample` is forbidden because row sampling in XGBoost depends on the number
of threads: the same configuration would give a different model on each machine. `n_jobs` is
forbidden because the thread count is a machine setting, not a hyperparameter: every command trains
XGBoost with 4 threads, and `f1 tune` sets the threads per worker with `--power`/`--threads`
([Parallel tuning](#parallel-tuning-f1-tune)).

The fixed choice in `model` follows from the selection rules in [model.md](model.md), applied to
`output/backtests/model_tuning.csv` and the half-life stage in
`output/backtests/model_tuning_half_life.csv` (`f1 tune` reports on both). The test
`test_configured_models_follow_from_the_selection_rules` guards that. If you deliberately choose a
different model, also adjust that test and record the reason in [model.md](model.md). After a
change to `features`, the tuning is no longer comparable; then run `f1 tune` again.

**The `odds` section.** There are no defaults: without the section `f1 predict` and `f1 backtest`
skip the odds (and say so in the log). An `odds:` key without fields is rejected instead of
silently switching the odds off. The values come from the odds stage of `f1 tune`; how they are
chosen, why they belong to the final model and the fixed simulations and seed are in
[model.md](model.md#odds-monte-carlo). `f1 tune` reports whether the section follows the rule; copying
is done by hand. The test `test_configured_odds_follow_from_the_selection_rules` checks it.

**The Elo values in `features`.** The four `elo_*` fields come from the Elo stage
`f1 tune --elo-only` (`output/backtests/elo_tuning.csv`, [model.md](model.md#elo-rating)). That
stage reports whether the configuration follows the rule; copying is done by hand, and the defaults
of `FeatureConfig` stay equal to the configured values. The test
`test_configured_elo_follows_from_the_selection_rules` checks it. Run the Elo stage before the
grid, because the feature table of the grid uses the configured Elo values.

## Commands

General options go before the command: `--config`/`-c` (configuration file) and `--verbose`/`-v`
(debug logging). Status messages and errors go to stderr via logging; only the tables of
`f1 predict`, `f1 evaluate` and `f1 elo` go to stdout. On an error, each command ends with exit code 1;
invalid or missing options give exit code 2. `f1 predict --next` without a race to predict is not an
error (exit code 0).

| Command | What it does |
|---|---|
| `f1 fetch [--start Y] [--end Y] [--force]` | fetches seasons from Jolpica to `data/raw/` ([data_schema.md](data_schema.md#fetching)) |
| `f1 features` | builds `data/processed/features.parquet` |
| `f1 backtest [--suite models\|features\|baselines]` | walk-forward backtest; by default the baselines and the models from `model.tuned`. The default suite also scores the odds of the final model against the `qualifying_lookup` reference (with an `odds` section): `backtest_odds.csv`, `odds_comparison.csv`, `odds_reliability.csv` and the `odds` block of `model_comparison.json` ([evaluation.md](evaluation.md#odds-metrics)) |
| `f1 tune --elo-only` | only the Elo stage: scores the 225 Elo parameter sets as the Elo baseline on the validation races 2015–2021 and writes `elo_tuning.csv`; reports whether the `elo_*` values in `features` follow the rule (about 2.5 minutes on a Linux VM with 4 vCPUs, one process). Not part of a plain `f1 tune`; cannot be combined with `--half-life-only` or `--odds-only` (exit code 2) |
| `f1 tune [--power low\|high] [--workers N] [--threads M] [--resume] [--half-life-only\|--odds-only]` | tuning grid on the validation races 2015–2021, then the second stage (recency weights, `half_life`), then the third stage (temperature and retirement option, `recent`, `none` or `position`, of the odds for the final model, `odds_tuning.csv`); reports whether the rules give a different choice than the configuration, but does not change it. Runs several configurations at the same time ([Parallel tuning](#parallel-tuning-f1-tune)). `--half-life-only` runs the second and third stage on the recorded `model_tuning.csv`; `--odds-only` only the third stage on the recorded `model_tuning.csv` and `model_tuning_half_life.csv` (both fail if a file is missing; the two options cannot be combined, exit code 2). Durations: [model.md](model.md#reproducing) |
| `f1 train` | trains the final model on all races and writes the model, metadata and feature importance |
| `f1 predict --season Y --round R` | predicts one race after qualifying |
| `f1 predict --next` | predicts the next race according to the calendar, as soon as the qualifying is in Jolpica; otherwise nothing |
| `f1 evaluate` | puts every pre-race prediction next to the result (with the position score), writes `output/prediction_history.json` and shows a table per driver for the last race |
| `f1 readme` | updates the two blocks in `README.md`: the top 3 of the latest pre-race prediction (with the result of each driver once the race has been scored) and the position score of the previous race with the average |
| `f1 elo` | the driver and team Elo ratings after the latest race: writes `output/elo_ratings.json` and shows the top 10 |

The data exploration is not an `f1` command: `uv run python -m f1_predictor.evaluation.explore`
reads `data/raw/`, writes the analysis CSVs to `output/exploration/` and the report to
[exploration.md](exploration.md).

Examples:

```powershell
uv run f1 fetch --start 2020 --end 2021   # only 2020 and 2021
uv run f1 fetch --force                    # also re-fetch closed seasons
uv run f1 backtest --suite baselines       # baselines only: output/backtests/backtest_baselines.csv
uv run f1 backtest --suite features        # feature groups: output/backtests/backtest_features.csv
uv run f1 tune                             # low: 4 workers x 1 thread, the machine stays usable
uv run f1 tune --power high                # high: 8 workers x 1 thread
uv run f1 tune --workers 6 --threads 2     # your own setting; overrides the preset
uv run f1 tune --resume                    # continue an interrupted run
uv run f1 tune --odds-only                 # only the odds stage, on the recorded tuning CSVs
uv run f1 tune --elo-only                  # only the Elo stage: output/backtests/elo_tuning.csv
uv run f1 elo                              # Elo ratings after the latest race
uv run f1 -v predict --season 2026 --round 22
uv run f1 predict --next                   # the next race, if qualifying has been processed
uv run f1 evaluate                         # pre-race predictions against the result
uv run f1 readme                           # top 3 and position score in README.md
uv run python -m f1_predictor.evaluation.explore   # data exploration: CSVs and report
```

### Parallel tuning (`f1 tune`)

`f1 tune` scores every configuration of the grid (and of the second stage) as a separate task in a
pool of worker processes. The third stage (the odds) runs in the main process, using `--threads`
for XGBoost. Two presets set the workers and the threads per worker; `--workers` and `--threads`
override the value of the preset:

| `--power` | Workers × threads | Use |
|---|---|---|
| `low` (default) | 4 × 1 | the machine stays usable for other work |
| `high` | 8 × 1 | fastest on the reference laptop |

These are machine settings, not project configuration, so they are options and not fields in
`config/config.yaml`. The outcome does not depend on them: the scores are put back in the order of
one sequential run, so the tuning CSVs are byte for byte the same at every setting. Above the
number of logical CPUs (workers × threads) `f1 tune` logs a warning. Durations and the timing run
are in [model.md](model.md#reproducing).

The committed tuning results come from Linux: the manual Tuning workflow (`tune.yml`) runs `f1 tune`
there and commits the CSVs to a branch ([automation.md](automation.md#tuning-on-linux-tuneyml)).

The log shows `Scored k/n configurations (mm:ss elapsed)` for every finished configuration. Each
finished configuration is also stored in `data/cache/tuning/` (one parquet file per configuration,
in a folder per combination of validation data, feature configuration, `min_train_races`, library
versions and git commit). After an interruption (Ctrl+C, a crash) `f1 tune --resume` reuses the
stored configurations and only scores the rest. Without `--resume` a run starts fresh and first
clears that folder; after both model stages are written it is removed (`--odds-only` leaves it
alone). Do not change the code between the interruption and `--resume`: uncommitted changes are not
part of the folder name.

### How `f1 predict` works

1. The local data must contain all earlier rounds of the season; otherwise the message asks you to
   run `f1 fetch` first.
2. If the race is not yet in the local data, the participants, teams and qualifying positions come
   live from Jolpica (without cache, so that an empty response from before qualifying does not get
   stuck). If the race is already in the data, the prediction is **retrospective**: the result is
   removed and only earlier races count (`result_known: true` in the JSON).
3. The final model (`model.final`) is retrained on all races before this race. That takes a few
   seconds and gives exactly the same prediction as this race in the backtest. A separately saved
   model is not needed for that.
4. With an `odds` section in the configuration, the same fitted model also gives each driver a
   score; 20,000 simulations with the fixed seed turn the scores into the chance of a win, a podium
   and the top 10 (`win_probability`, `podium_probability`, `top10_probability`) and the chance of
   not being classified. They are written in the JSON and shown as the columns `Win`, `Podium` and
   `Top 10` of the table, in whole percents rounded half up (`<1%` below 0.5%, also for a stored
   0, which can hide a chance below 0.05%). The odds are
   the same as those of this race in the odds backtest, and a repeated run gives identical content
   ([model.md](model.md#odds-monte-carlo)). Without the section there are no odds and no columns.
5. The prediction goes to `output/predictions/{season}-{round}.json`; `latest.json` becomes a copy
   of the chronologically latest predicted race (a test on an old race therefore does not replace
   the prediction for the upcoming race).
6. The file is only rewritten if the prediction changes in substance (`generated_at` and `run` do
   not count). An existing pre-race prediction (`result_known: false`) is never replaced by a
   retrospective one: only the first is a real pre-race prediction, and `f1 evaluate` scores exactly
   that one. The table does still appear.

With `--next` instead of `--season` and `--round`, the race calendar of the current year (UTC)
determines which race it is: the first race that has not started yet. If there are none left, if
qualifying has not started yet, or if its result is not yet in Jolpica, the command reports that
there is nothing to predict and ends with exit code 0. A prediction is never made after a race has
started. The trade-offs are described in
[automation.md](automation.md#how-f1-predict---next-decides).

Limitations:

- The field is the qualifying result. A driver without a qualifying result is missing from the
  prediction; in the historical data the field is the race result, including non-starters.
- Grid penalties that become known after qualifying are not included (`quali_position`, see
  [evaluation.md](evaluation.md)).
- The odds know nothing about weather or safety cars. The retirement chance is per qualifying band
  with `retirement: position` (the configured choice); with `recent` it is the same for every driver. The
  limits are in [model.md](model.md#limitations-of-the-odds).
- With `--season` and `--round`, a round after the end of the season is reported as missing rounds
  or missing qualifying; `--next` uses the calendar.
- For round 1 of a new season, `f1 predict` cannot check whether the previous season is complete
  locally. So run `f1 fetch` after the last race of the year.

### What `f1 evaluate` shows

After writing `output/prediction_history.json`, `f1 evaluate` shows one line per scored race (MAE
and position score of the prediction and of the qualifying order, winner, podium) with the
averages, then a table per driver (predicted and actual place among the classified drivers,
difference = result − predicted) for **only the last scored race**; the other races are in the
JSON. A positive difference means the driver finished further back than predicted; not-classified
drivers are listed below the table. The places are those of the position score
([evaluation.md](evaluation.md#position-score)). A race without a score shows `-`. If at least one
race has odds scores, one more line shows the odds summary: the mean Brier score of the prediction's
odds against the qualifying lookup, over the races with odds (see [History](#history-outputprediction_historyjson)).

### README blocks (`f1 readme`)

`f1 readme` updates two blocks in `README.md`. The rest of the README is left alone, as are the line
endings.

**Latest prediction** (between `<!-- prediction:start -->` and `<!-- prediction:end -->`): the
chronologically latest pre-race prediction in `output/predictions/` (`result_known: false`;
retrospective predictions do not count), with the race name, model and top 3 (driver, team,
qualifying position) and a link to the JSON. Before the race the table has the columns `Pos`,
`Driver`, `Team` and `Qualifying`. If the prediction has odds (the configuration had an `odds`
section when it was made), a `Win chance` column follows `Qualifying`: the chance of winning in
whole percents (`<1%` below 0.5%). Once that race has been scored in
`output/prediction_history.json` (by `f1 evaluate`), it gets a `Result` column as the last column,
with the official result of each of the three predicted drivers. A prediction made before the odds
existed keeps the table without `Win chance`; the first prediction with odds will be that of the
2027 season opener. Example with both extra columns (the win chances are invented for the
example):

```markdown
**Qatar Grand Prix 2026** (round 22, race on 2026-11-29), predicted after qualifying with model `xgb_ranker_d2_n50_all`:

| Pos | Driver | Team | Qualifying | Win chance | Result |
|---:|---|---|---:|---:|---:|
| 1 | ANT | mercedes | P2 | 38% | P1 |
| 2 | RUS | mercedes | P1 | 33% | P2 |
| 3 | NOR | mclaren | P3 | 9% | P5 |

[Full prediction](output/predictions/2026-22.json)
```

The `Result` comes from the history entry for the same season and round: from its `drivers` list
(`position_text` and `status`), not from another source. It is the official place in the full
field, not the renumbered place among the classified drivers that the position score uses
([evaluation.md](evaluation.md#position-score)). What is shown:

| Shown | When |
|---|---|
| `P{n}`, e.g. `P5` | `position_text` is a number and the driver is not disqualified: the official place. A driver who retired late but is still classified therefore shows that place (e.g. `P17`) |
| `DNF` | `R`: retired, not classified |
| `DNS` | `W`: did not start |
| `DSQ` | `D` or `E`, or the status is `Disqualified` or `Excluded`; also for the few disqualified drivers whose `position_text` is a number |
| `-` | the predicted driver is not in the result at all |
| the code itself | any other `position_text`, e.g. `F` or `N` |

There is no `Result` column without a history, without an entry for that race, or with an entry
from before the `drivers` field. The `Win chance` column does not depend on the history: it is
there exactly when the prediction file has `win_probability` for the three drivers.

**Position score** (between `<!-- score:start -->` and `<!-- score:end -->`), from
`output/prediction_history.json`:

```markdown
| Position score | Prediction | Qualifying order |
|---|---:|---:|
| Previous race: Qatar Grand Prix 2026 (round 22) | 59 | 51 |
| Average (3 races) | 55 | 50 |

[All scores per race](output/prediction_history.json)
```

- "Previous race" is the last race with a position score. The average and the number of races in
  parentheses only count races with a score (in practice, all scored races).
- The scores are rounded to a whole number; the block contains no time.

For both blocks:

- The file is only rewritten when a block changes: a new GP (the prediction block then shows that
  race without the `Result` column again; the odds do not change after the prediction is made), a corrected qualifying before the race with a different
  top 3, or a race that has been scored (the score block changes, and the prediction block gets its
  `Result` column if it shows that race). A run without news changes nothing.
- A block without a source stays as it is (exit code 0): without a pre-race prediction, the
  prediction block; without history, with unreadable history, or without a race with a position
  score, the score block.
- If the markers of a block do not appear exactly once in the README, or the two blocks overlap, an
  error follows (exit code 1).

`predict.yml` runs it after every `f1 predict --next`, `post-race.yml` after every `f1 evaluate`, so
the `Result` column normally appears in the latter
([automation.md](automation.md#what-the-workflows-do)).

## Output files

The CSVs are grouped in `output/backtests/` (backtests, tuning, model comparison and feature
importance) and `output/exploration/` (the data exploration). The JSON files that a website reads
stay at the top of `output/`: `predictions/`, `model_comparison.json`, `prediction_history.json`
and `elo_ratings.json`.

| File | Command | In git | Content |
|---|---|---|---|
| `data/raw/results_{season}.parquet` | `fetch` | no | raw results, qualifying and sprint points ([data_schema.md](data_schema.md)) |
| `data/processed/features.parquet` | `features` | no | raw columns plus features |
| `output/backtests/backtest_baselines.csv` | `backtest --suite baselines` | yes | scores per race of the baselines |
| `output/backtests/backtest_features.csv` | `backtest --suite features` | yes | scores per race of the feature experiments |
| `output/backtests/backtest_models.csv` | `backtest` | yes | scores per race of the baselines and the chosen models, with the same columns as the other backtest CSVs |
| `output/backtests/model_comparison.csv` | `backtest` | yes | summary per period (`validation`, `holdout`, `all`) |
| `output/backtests/backtest_odds.csv` | `backtest` | yes | per race and forecast (the final model's odds and `qualifying_lookup`): Brier scores per event and their mean, winner log loss and winner probability ([evaluation.md](evaluation.md#odds-metrics)); only with an `odds` section |
| `output/backtests/odds_comparison.csv` | `backtest` | yes | the odds summary per period and forecast: the means, the calibration error per event and the paired difference in mean Brier against the reference |
| `output/backtests/odds_reliability.csv` | `backtest` | yes | the reliability table per period, forecast and event: forecasts, mean predicted probability and observed frequency per bin |
| `output/model_comparison.json` | `backtest` | yes | the same summary as JSON for a website, plus the `odds` block (summary and reliability) |
| `output/backtests/model_tuning.csv` | `tune` | yes | summary per configuration on the validation races, with family, feature set and parameters |
| `output/backtests/model_tuning_half_life.csv` | `tune` | yes | the same columns for the second stage: the winner per family with and without `half_life` ([model.md](model.md#second-stage-recency-weights)) |
| `output/backtests/odds_tuning.csv` | `tune` | yes | the third stage: one row per candidate temperature and retirement option (63 = 21 temperatures × `recent`, `none`, `position`) for the final model on the validation races: `model`, `retirement`, `multiplier`, `temperature`, `score_spread`, `races`, the Brier scores, `log_loss_win`, `winner_probability` and `brier_not_classified` (the Brier score of the not-classified chance itself, per driver; a diagnostic, not part of the choice) ([model.md](model.md#choosing-the-temperature-and-the-retirement-chance)) |
| `output/backtests/elo_tuning.csv` | `tune --elo-only` | yes | the Elo stage: one row per Elo parameter set (225) on the validation races: `model` (e.g. `elo_kd32_kt16_rd0.25_rt0`), `k_driver`, `k_team`, `reversion_driver`, `reversion_team`, `races`, the mean metrics and `delta_mae`, `delta_mae_se` against the qualifying order ([model.md](model.md#elo-rating)) |
| `output/backtests/winner_experiment.csv` | `python -m f1_predictor.evaluation.winner_experiment` | yes | one-off experiment with a separate winner model: one row per candidate on the validation races ([winner experiment](history/winner-experiment.md)) |
| `output/backtests/rain_experiment.csv`, `rain_experiment_summary.csv` | `python -m f1_predictor.evaluation.rain_experiment` | yes | one-off experiment with the odds in wet races: the scores per validation race, and one row per rain label ([rain experiment](history/rain-experiment.md)) |
| `output/elo_ratings.json` | `elo` | yes | driver and team Elo ratings after the latest race, with the course over the latest season |
| `output/models/<model>.joblib` and `.json` | `train` | no | trained final model and metadata (can be rebuilt) |
| `output/backtests/model_feature_importance.csv` | `train` | yes | feature importance of the final model |
| `output/exploration/quality_summary.csv` | `explore` module | yes | dataset quality: row counts, missing values, domain check, Spearman of grid and finish |
| `output/exploration/retirement_by_team.csv` | `explore` module | yes | retirement rate and number of starts per team |
| `output/exploration/retirement_by_season.csv` | `explore` module | yes | retirement rate and number of starts per season |
| `output/exploration/team_strength_by_season.csv` | `explore` module | yes | average finish position per team and season |
| `output/exploration/circuit_effects.csv` | `explore` module | yes | per circuit: Spearman of start and finish, average position change, retirement rate |
| `output/exploration/driver_circuit_bias.csv` | `explore` module | yes | per driver and circuit: average finish compared with the driver's own average |
| `output/predictions/{season}-{round}.json` | `predict` | yes | prediction per race, with the odds if the configuration has an `odds` section |
| `output/predictions/latest.json` | `predict` | yes | copy of the last predicted race |
| `output/prediction_history.json` | `evaluate` | yes | pre-race predictions next to the result |
| `README.md` (two blocks between markers) | `readme` | yes | top 3 of the latest pre-race prediction (after the race with the result of each driver); position score of the previous race and the average |

The `explore` rows come from `uv run python -m f1_predictor.evaluation.explore`, which is not an
`f1` command and also writes the report [exploration.md](exploration.md).

The files of the `f1` commands are written atomically: first to a temporary file, then renamed. The
exploration module writes its files directly. JSON files are only rewritten when their content
changes; the timestamp and the `run` block do not count for that. A run without new data therefore
changes nothing in git ([automation.md](automation.md#when-a-commit-happens)).

## JSON format (contract for a website)

A website only needs to read these files and does not need to know anything about the Python code.
The rules:

- UTF-8, with indentation. Missing values are `null`, never `NaN`.
- `schema_version` is currently `1`. New fields can be added without a version change; removing,
  renaming or changing the meaning of a field raises `schema_version`.
- No full names of drivers or teams are included, because the raw data does not contain them. Show
  `driver_code` (e.g. `VER`) and `constructor_id`.

### Prediction: `output/predictions/{season}-{round}.json`

Shortened example (a retrospective prediction of round 21 of 2026, made locally on Windows, so the
XGBoost scores and therefore the odds differ slightly from a run on Linux):

```json
{
  "schema_version": 1,
  "generated_at": "2026-11-24T20:40:27+00:00",
  "race": {"season": 2026, "round": 21, "race_name": "Las Vegas Grand Prix", "circuit_id": "vegas", "date": "2026-11-22"},
  "result_known": true,
  "prediction_moment": "after qualifying, before the race (quali_position, without later grid penalties)",
  "model": {
    "name": "xgb_ranker_d2_n50_classified_all",
    "family": "xgb_ranker",
    "feature_set": "all",
    "params": {"max_depth": 2, "n_estimators": 50, "learning_rate": 0.05, "colsample_bytree": 0.8, "tree_method": "hist", "random_state": 0, "label": "classified"},
    "training": {"first_race": {"season": 2014, "round": 1}, "last_race": {"season": 2026, "round": 20}, "races": 272, "rows": 5545}
  },
  "odds": {"temperature": 0.1691, "retirement": "position", "simulations": 20000, "seed": 0},
  "predictions": [
    {"predicted_position": 1, "driver_id": "antonelli", "driver_code": "ANT", "constructor_id": "mercedes", "quali_position": 1, "win_probability": 0.44, "podium_probability": 0.826, "top10_probability": 0.854, "not_classified_probability": 0.090},
    {"predicted_position": 2, "driver_id": "max_verstappen", "driver_code": "VER", "constructor_id": "red_bull", "quali_position": 2, "win_probability": 0.358, "podium_probability": 0.809, "top10_probability": 0.854, "not_classified_probability": 0.090}
  ],
  "run": {"git_commit": "951eebb…", "git_dirty": true, "package_version": "0.1.0", "versions": {"python": "3.13.14", "xgboost": "3.4.1", "scikit-learn": "1.9.1", "pandas": "3.0.6"}, "config": {}}
}
```

| Field | Meaning |
|---|---|
| `generated_at` | time of the prediction (UTC): the run in which this content came about; later runs with the same outcome leave it as it is |
| `race` | season, round, race name, `circuit_id` and race date (`YYYY-MM-DD`) |
| `result_known` | `true`: the race already had a result when the prediction was made (retrospective, not a real pre-race prediction) |
| `prediction_moment` | the prediction moment in words |
| `model` | name, family, feature set, the parameters actually used and the training races |
| `odds` | only if the configuration has an `odds` section: the settings of the simulation. `temperature` and `retirement` are the `odds` section of the configuration, `simulations` (20,000) and `seed` (0) are fixed in code. Without the section the block and the four driver fields below are absent |
| `predictions` | one row per driver, sorted by `predicted_position` (unique, 1..n); `driver_code` and `quali_position` can be `null` |
| `predictions[].win_probability`, `podium_probability`, `top10_probability` | only with `odds`: the chance (0–1, 3 decimals) that the driver finishes first, in the top 3 and in the top 10. Per race they add up to 1, 3 and `min(10, drivers)` (up to the rounding). Per driver win ≤ podium ≤ top 10. They follow the predicted order only up to the Monte Carlo error (at most about 0.007), so two drivers with nearly equal scores can have probabilities that differ by 0.001 in the other direction |
| `predictions[].not_classified_probability` | only with `odds`: the chance that the driver is not classified (retirement, non-start, disqualification) used in the simulation. With `retirement: position` it depends on the driver's qualifying band, so it can differ between drivers; with `recent` it is the same for every driver; 0 with `retirement: none`. The field name and meaning are unchanged, so `schema_version` stays 1 |
| `run` | provenance: commit, whether there were uncommitted changes, versions and the full configuration |

### Model comparison: `output/model_comparison.json`

The same figures as `model_comparison.csv`: per period (`validation` 2015–2021, `holdout` 2022 and
later, `all`) one row per model.

```json
{
  "schema_version": 1,
  "generated_at": "2026-12-07T08:58:36+00:00",
  "final_model": "xgb_ranker_d2_n50_classified_all",
  "reference": "qualifying_position",
  "periods": {
    "holdout": [
      {"model": "qualifying_position", "family": "baseline", "races": 115, "mae_positions": 3.372, "spearman": 0.658, "winner_hit": 0.583, "podium_overlap": 1.922, "top10_overlap": 7.8, "position_score": 58.589, "delta_mae": 0.0, "delta_mae_se": 0.0, "better_share": 0.0, "worse_share": 0.0}
    ]
  },
  "run": {}
}
```

The metrics are in [evaluation.md](evaluation.md); `delta_mae` and the other comparison columns in
[model.md](model.md). `position_score` is the average over the races with a score; `races` counts
all races. `family` is `baseline` for the baselines. `final_model` is the name of the final model,
so that a website can highlight it.

With an `odds` section in the configuration, `f1 backtest` adds a top-level field `odds` after
`periods` (the same content as `odds_comparison.csv` and `odds_reliability.csv`; without the section
the field is absent). It is a new field, so `schema_version` stays 1.

```json
"odds": {
  "model": "xgb_ranker_d2_n50_classified_all",
  "reference": "qualifying_lookup",
  "temperature": 0.1691,
  "retirement": "position",
  "simulations": 20000,
  "seed": 0,
  "periods": {
    "holdout": {
      "forecasts": [
        {"forecast": "xgb_ranker_d2_n50_classified_all", "races": 115, "brier_win": 0.0286, "brier_podium": 0.0674, "brier_top10": 0.1454, "brier_mean": 0.0805, "log_loss_win": 1.2035, "winner_probability": 0.3687, "calibration_error_win": 0.01, "calibration_error_podium": 0.0196, "calibration_error_top10": 0.0245, "delta_brier_mean": -0.0056, "delta_brier_mean_se": 0.0014}
      ],
      "reliability": [
        {"forecast": "xgb_ranker_d2_n50_classified_all", "event": "win", "bin_lower": 0.5, "bin_upper": 0.6, "forecasts": 41, "mean_probability": 0.545, "observed_frequency": 0.659}
      ]
    }
  }
}
```

| Field | Meaning |
|---|---|
| `model` | the forecast name of the final model; the second forecast in every period is the `reference`, `qualifying_lookup` ([evaluation.md](evaluation.md#the-reference-qualifying_lookup)) |
| `temperature`, `retirement`, `simulations`, `seed` | the settings of the odds that were scored, as in the `odds` block of a prediction |
| `periods` | `validation` (2015–2021, in-sample for the temperature), `holdout` (2022 and later) and `all`, each with `forecasts` (one row per forecast: the means of the per-race scores, the calibration error per event and `delta_brier_mean` with its standard error against the reference, 0 for the reference itself) and `reliability` (one row per forecast, event and bin, 12 bins per event, with `null` means for an empty bin) |

The example is shortened and rounded; the real file has all three periods and both forecasts. The
metrics are defined in [evaluation.md](evaluation.md#odds-metrics) and the results are in
[model.md](model.md#results).

### History: `output/prediction_history.json`

Every saved pre-race prediction (`result_known: false`) whose result is now in the local data, next
to that result. Retrospective predictions do not count; they are already in the backtest. Shortened
example (the figures are invented):

```json
{
  "schema_version": 1,
  "generated_at": "2026-11-30T06:43:10+00:00",
  "reference": "qualifying_position",
  "summary": [
    {"model": "prediction", "races": 1, "mae_positions": 2.9, "spearman": 0.81, "winner_hit": 1.0, "podium_overlap": 2.0, "top10_overlap": 8.0, "position_score": 59.0, "delta_mae": -0.3, "delta_mae_se": null, "better_share": 1.0, "worse_share": 0.0},
    {"model": "qualifying_position", "races": 1, "mae_positions": 3.2, "spearman": 0.77, "winner_hit": 1.0, "podium_overlap": 2.0, "top10_overlap": 8.0, "position_score": 51.0, "delta_mae": 0.0, "delta_mae_se": null, "better_share": 0.0, "worse_share": 0.0}
  ],
  "races": [
    {
      "race": {"season": 2026, "round": 22, "race_name": "Qatar Grand Prix", "circuit_id": "losail", "date": "2026-11-29"},
      "prediction_generated_at": "2026-11-28T21:19:02+00:00",
      "model": "xgb_ranker_d2_n50_all",
      "drivers_scored": 22,
      "not_in_result": [],
      "not_in_prediction": [],
      "not_classified": ["albon", "hamilton"],
      "scores": {
        "prediction": {"mae_positions": 2.9, "spearman": 0.81, "winner_hit": 1, "podium_overlap": 2, "top10_overlap": 8, "position_score": 59.0},
        "qualifying_position": {"mae_positions": 3.2, "spearman": 0.77, "winner_hit": 1, "podium_overlap": 2, "top10_overlap": 8, "position_score": 51.0}
      },
      "drivers": [
        {"driver_id": "max_verstappen", "driver_code": "VER", "constructor_id": "red_bull", "quali_position": 1, "predicted_position": 1, "finish_position": 1, "position_text": "1", "status": "Finished", "classified_predicted_rank": 1, "classified_finish_rank": 1, "classified_error": 0},
        {"driver_id": "hamilton", "driver_code": "HAM", "constructor_id": "ferrari", "quali_position": 5, "predicted_position": 4, "finish_position": 21, "position_text": "R", "status": "Retired", "classified_predicted_rank": null, "classified_finish_rank": null, "classified_error": null}
      ]
    }
  ],
  "run": {}
}
```

| Field | Meaning |
|---|---|
| `reference` | the baseline the predictions are compared with: the qualifying order |
| `summary` | `summarize_backtest` over all races in `races`: `prediction` (all saved predictions, also if the final model ever changes) and the reference, with the same columns as `model_comparison.json`; empty without races |
| `odds_summary` | one record per odds forecast (`prediction` first, then `qualifying_lookup`): `forecast`, `races`, the means of the six odds score columns, `delta_brier_mean` (paired difference in `brier_mean` against the lookup; 0 for the lookup) and `delta_brier_mean_se` (`null` with one race). An empty list while no race has odds scores; the 2026 predictions have no odds, so it stays empty until 2027 |
| `races` | chronological, one element per scored race |
| `race` | the race info from the prediction file |
| `prediction_generated_at` | `generated_at` of the prediction: when it was made, before the race |
| `model` | the model that made that prediction |
| `drivers_scored` | the number of drivers that appear in both the prediction and the result |
| `not_in_result` / `not_in_prediction` | drivers that were predicted but are not in the result (e.g. a non-start after a replacement), and vice versa (e.g. a reserve without qualifying) |
| `not_classified` | `driver_id`s of the scored drivers that are not classified (retirement, non-starter, disqualification) and therefore do not count in the position score |
| `scores` | the metrics from [evaluation.md](evaluation.md) for the prediction and for the qualifying order, including `position_score` (`null` with fewer than two classified drivers) |
| `odds_scores` | only for a prediction that had odds and whose winner is among the scored drivers: `{"prediction": {...}, "qualifying_lookup": {...}}`, the odds scores of the prediction and of the lookup forecast: `drivers`, `brier_win`, `brier_podium`, `brier_top10`, `brier_mean`, `log_loss_win` and `winner_probability`. Outcomes are the official finish positions; the lookup is fitted only on races before this race and uses the prediction's `quali_position`. Absent otherwise |
| `drivers` | per scored driver, in predicted order: the predicted and the official position, `position_text` and `status` from the result |
| `classified_predicted_rank` / `classified_finish_rank` | predicted and actual place among the classified drivers (1..k); `null` if the driver is not classified |
| `classified_error` | `classified_finish_rank − classified_predicted_rank`: positive means further back than predicted; the average of the absolute values is the MAE behind `position_score` |
| `win_probability`, `podium_probability`, `top10_probability`, `not_classified_probability` | only for a prediction that had odds: the probabilities copied from the prediction file, so the odds can be set against the result. Predictions from before the odds (2026 rounds 22 and 23) have none of these fields |

The scores only count the drivers in both lists; within that group, the predicted and the official
order are both renumbered to 1..k. Usually both lists are the same and nothing changes. `drivers`
shows the actual positions; anyone who calculates `mae_positions` from those may deviate slightly.
The qualifying order uses the `quali_position` from the prediction, exactly the information at the
prediction moment. For `mae_positions` and the other metrics, retirements keep their official finish
position, as in the backtest. `position_score` only counts the classified drivers, renumbered within
that group; those are the `classified_*` fields. Without scored races, the file still exists, with
an empty `summary` and `races`.

The history stayed `schema_version` 1: `position_score`, `not_classified`, `status`, the
`classified_*` fields and the odds fields (`odds_scores`, `odds_summary`) were added, nothing was
renamed. A history that was written before the position score does not have those fields yet; the
next `f1 evaluate` rewrites it completely.

### Elo ratings: `output/elo_ratings.json`

The driver and team Elo ratings after the latest race with a result, written by `f1 elo`
(`post-race.yml` runs it after every race). Shortened example (the figures are invented):

```json
{
  "schema_version": 1,
  "generated_at": "2026-12-08T06:12:40+00:00",
  "after_race": {"season": 2026, "round": 23, "race_name": "Abu Dhabi Grand Prix", "date": "2026-12-06"},
  "params": {"k_driver": 16.0, "k_team": 64.0, "reversion_driver": 0.25, "reversion_team": 0.5, "initial": 1500.0, "scale": 400.0},
  "drivers": [
    {"driver_id": "russell", "driver_code": "RUS", "constructor_id": "mercedes", "driver_rating": 1531.2, "team_rating": 1588.4, "strength": 3119.6, "rank": 1, "change": 4.1, "races": 151}
  ],
  "teams": [
    {"team": "mercedes", "constructor_id": "mercedes", "rating": 1588.4, "rank": 1, "change": 6.3}
  ],
  "history": [
    {"season": 2026, "round": 1, "race_name": "Australian Grand Prix", "drivers": [{"driver_id": "russell", "strength": 3101.7}], "teams": [{"team": "mercedes", "rating": 1570.2}]}
  ],
  "run": {}
}
```

| Field | Meaning |
|---|---|
| `after_race` | the latest race in the data: the ratings include its result |
| `params` | the four Elo values from the `features` section, the start rating `initial` and the `scale` (a difference of 400 is a win chance of 10 to 1) |
| `drivers` | every driver of the latest season, sorted by `rank` |
| `drivers[].driver_rating` | `D`: the driver relative to the car; 1500 is average |
| `drivers[].team_rating` | `T` of the team the driver raced for in their latest race of the season |
| `drivers[].strength` | `D + T`, the expected strength in the next race. The prediction order of the `elo` baseline. `rank` 1 is the highest strength; ties are sorted on `driver_id` |
| `drivers[].change` | how much the latest race moved `strength`; 0 for a driver who was not in it, also if the team rating moved |
| `drivers[].races` | the number of races in the data in which the driver was classified, so took part in the duels |
| `teams` | every team lineage of the latest season, sorted by `rank`. `team` is the lineage id (the id the lineage has in the 2014 data, e.g. `force_india` for Aston Martin) and `constructor_id` the id of its latest race; show the latter |
| `history` | per race of the latest season, in order: the strength of every participant and the rating of every team after that race, for a chart |

- Ratings and changes are rounded to one decimal. `rank` and `change` come from the unrounded
  values, so `strength` can differ from `driver_rating + team_rating` by up to 0.15.
- The ratings stand after the latest race. At the start of the next season every rating first
  moves back towards 1500 (the reversion); the file does not show that step.
- The method is in [features.md](features.md#elo).

## Provenance and reproducibility

- Every JSON output contains a `run` block with the git commit and `git_dirty`. `git_dirty` also
  counts untracked files. Without git (e.g. a downloaded zip), both are `null`. A committed output
  file refers to the commit on which it was made, so to an earlier commit than the one it is itself
  in. A JSON file that stayed substantively the same in a later run keeps the `run` block of the run
  that created it.
- The metadata of `f1 train` (`output/models/<model>.json`) contains the same git information.
- The seeds are fixed: `random_state=0` in `DEFAULT_XGB_PARAMS`, no `subsample`, Ridge is
  deterministic, and the odds use a fixed random stream per race ([model.md](model.md#odds-monte-carlo)),
  so a race gets the same odds in the backtest, in a retrospective prediction and in every re-run.
  The same data, configuration and library versions give the same output on the same machine.
  Between Windows and Linux, the XGBoost models rank some races differently
  ([model.md](model.md#reproducing)).

## Common errors

| Message | Cause and solution |
|---|---|
| `No results_*.parquet files found … Fetch the data first with f1 fetch.` | there is no local data yet: run `uv run f1 fetch` |
| `No qualifying result yet for 2026 round 22; predict after qualifying` | qualifying has not taken place yet or has not been processed by Jolpica; try again after qualifying |
| `Round(s) [21] of 2026 are missing from the local data` | the result of an earlier round is missing locally: run `uv run f1 fetch` (the current season is always refreshed) |
| `The local data runs up to season 2025, too early for 2027` | entire seasons are missing: run `uv run f1 fetch` |
| `Too few earlier races to train on` | fewer earlier races than `backtest.min_train_races`: fetch more seasons |
| `Unknown key(s) in …` / `Unknown XGBoost parameter …` | typo in the configuration; the message names the key |
| `Configuration file not found` | wrong path with `--config` |
| `Jolpica API not reachable` | no network, or the API is temporarily unavailable; `f1 fetch` retries HTTP 429/5xx up to five times |
| `no race results yet, season skipped` (warning) | the current year has not had a race yet; this is not an error, and `f1 fetch` ends with exit code 0 |
| `… qualifying only starts at …, nothing to predict` | `predict --next` before qualifying; not an error, try again after qualifying |
| `The qualifying result of 2026 round 22 is not in Jolpica yet; nothing to predict` | `predict --next` while qualifying is running or not yet processed; not an error |
| `No upcoming race in the 2026 calendar; nothing to predict` | the season is over, or the calendar of the new year has not been published yet |
| `… contains the pre-race prediction; it stays …` (warning) | a retrospective prediction for a race that already had a pre-race prediction; the file keeps the pre-race prediction |
| `--next cannot be combined with --season and --round` / `give --season and --round, or --next` | `f1 predict` needs exactly one of the two forms (exit code 2) |
