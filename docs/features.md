# Features

This page describes the features for the prediction after qualifying and before the race:
what each feature means, how the feature table is built, how leakage is tested, and what
each feature group delivers in the walk-forward backtest.

## Golden rule

A feature for race N uses only races before N, plus what is known after qualifying for race N:
`quali_position`, the qualifying times (`q1_seconds`, `q2_seconds`, `q3_seconds`),
`constructor_id`, `circuit_id` and the list of participants. In the code,
that means per series first `shift(1)` and only then a rolling or expanding calculation.
Team features are first aggregated per (team, race) and only then shifted; a `shift(1)` on
driver rows would otherwise include the teammate's result from the same race.

`grid` is deliberately not used: it can contain grid penalties that only become known after
the prediction moment (see [evaluation.md](evaluation.md)). The result, points, status,
laps and sprint points of race N are labels only.

## Building the feature table

```powershell
uv run f1 fetch --start 2014 --end 2026   # raw data, if it does not exist yet
uv run f1 features                        # -> data/processed/features.parquet
```

`f1 features` loads all `data/raw/results_*.parquet` files, builds the features with the default
config and writes the table atomically. Without raw data the command stops with exit code 1. The
table has one row per driver per race: all raw columns unchanged, `race_index` (chronological
race number 0..n-1 by `season` and `round`) and the feature columns. Labels such as
`finish_position` stay in the table so that models can be trained; a model reads only the
columns from `feature_columns(config)`.

In code:

```python
from f1_predictor.features.build import FeatureConfig, build_features, feature_columns

config = FeatureConfig(groups=("starting_position", "driver_form"))
table = build_features(raw_df, config)
features = table[feature_columns(config)]
```

## Configuration

`FeatureConfig` in [`build.py`](../src/f1_predictor/features/build.py) determines which groups
are enabled. The CLI reads the values from the `features` section of
[`config/config.yaml`](../config/config.yaml) (see [usage.md](usage.md)); the defaults below
are the same as in that file.

| Field | Default | Meaning |
|---|---|---|
| `groups` | all seven groups | enabled feature groups; the column order is fixed |
| `form_windows` | `(3, 5)` | windows (number of races) for driver and team form |
| `rate_window` | `10` | window for the retirement rate and the teammate comparison |
| `circuit_shrinkage` | `3.0` | k in the shrinkage of the circuit feature; higher pulls harder towards 0 |

Unknown or duplicate groups, empty, duplicate or non-positive windows, and a negative or
infinite shrinkage raise a `ValueError`.

## Features per group

Column names with `{w}` exist for each window in `form_windows`; `{r}` is `rate_window`.
"Previous races" are the previous races of the driver or the team, across seasons.
Each group is one function in [`groups.py`](../src/f1_predictor/features/groups.py).

### `starting_position`

| Column | Meaning | Source | Available | Missing |
|---|---|---|---|---|
| `start_position` | qualifying position of race N | `quali_position` | after qualifying | no qualifying position: number of participants in race N (last place) |
| `start_quali_missing` | 1 if the qualifying position was missing, otherwise 0 | `quali_position` | after qualifying | never empty |

### `driver_form`

| Column | Meaning | Source | Available | Missing |
|---|---|---|---|---|
| `driver_finish_mean_{w}` | average finishing position in the previous w races | `finish_position` | before race N | empty at a driver's first race |
| `driver_points_mean_{w}` | average race points (without sprint) in the previous w races | `points` | before race N | same |
| `driver_retirement_rate_{r}` | share of retirements (DNF or DNS) in the previous r races | `status` | before race N | same |

Retirement follows the same definition as in the [data exploration](exploration.md): everything
except finished (`Finished`, `+N Lap(s)` in older seasons, `Lapped` in more recent ones) and
disqualified. The finishing position is the official classification, so also for retirements.

### `team_form`

| Column | Meaning | Source | Available | Missing |
|---|---|---|---|---|
| `team_finish_mean_{w}` | average of the average team finish per race, over the previous w team races | `finish_position`, `constructor_id` | before race N | empty at the first race of a team lineage (a new team or the first race of 2014) |
| `team_points_mean_{w}` | average race points of the team (all drivers together) per race, over the previous w team races | `points`, `constructor_id` | before race N | same |

The team is a lineage, not a `constructor_id`. `TEAM_LINEAGE` in
[`groups.py`](../src/f1_predictor/features/groups.py) maps the other ids of a lineage to its root,
the id the lineage has in the 2014 data (`renault`, `alpine` → `lotus_f1`; `manor`, `virgin` →
`marussia`; `lotus_racing` → `caterham`; `racing_point`, `aston_martin` → `force_india`;
`alphatauri`, `rb` → `toro_rosso`; `alfa`, `audi` → `sauber`), and `team_form` groups by that
name. `virgin` and `lotus_racing` (2010–2011) only matter with data from before 2014; `renault`
already covers 2010–2011 (the same Enstone team as `lotus_f1`). A renamed team therefore keeps
its history. A returning id continues from the team that raced in between instead of from its own
stale races: `sauber` in 2024 starts from the last races of `alfa` (2019–2023), not from its own
races of 2018. Takeovers (Lotus → Renault, Sauber → Audi) are linked too, because it is the same
factory and entry.
A brand-new team starts without history. A future rename needs a new entry in `TEAM_LINEAGE`;
see the [experiment log](#team-lineage-team_form-2026-12-09) for the effect of this fix.

### `championship`

| Column | Meaning | Source | Available | Missing |
|---|---|---|---|---|
| `champ_points_before` | race plus sprint points from earlier rounds of the same season | `points`, `sprint_points`, `season` | before race N | 0 in round 1 and for new drivers |
| `champ_position_before` | rank of those points among the participants of race N; most points = 1, equal points share the best rank | same | before race N | in round 1 everyone has rank 1 |

The sprint of race N does not count, even though it is run before the race: `sprint_points` is
an outcome in the [data schema](data_schema.md). This is the same as
`ChampionshipPointsBaseline`.

### `circuit_history`

| Column | Meaning | Source | Available | Missing |
|---|---|---|---|---|
| `circuit_prior_races` | number of previous races of the driver at this circuit (n) | `circuit_id` | before race N | 0 |
| `circuit_delta_shrunk` | n / (n + k) × (average finish at this circuit − average finish over all previous races) | `finish_position`, `circuit_id` | before race N | 0 without circuit history |

Negative means better than normal. The shrinkage protects against noise when there are few races
per driver-circuit combination, which the [data exploration](exploration.md) identified as a risk.

### `teammate`

| Column | Meaning | Source | Available | Missing |
|---|---|---|---|---|
| `teammate_quali_gap` | own qualifying position minus the average of the teammates in race N; negative = ahead of the teammate | `quali_position`, `constructor_id` | after qualifying | empty without a teammate or if one of the qualifying positions is missing |
| `teammate_beat_rate_{r}` | share of beaten teammates in the previous r races of the driver | `finish_position`, `constructor_id` | before race N | empty without an earlier race with a teammate; races without a teammate do not count |

### `quali_pace`

| Column | Meaning | Source | Available | Missing |
|---|---|---|---|---|
| `quali_gap_pct` | gap to the pole sitter in percent of the pole sitter's lap time, in the last session (Q3, then Q2, then Q1) in which both set a time; capped at 7 | `q1_seconds`, `q2_seconds`, `q3_seconds`, `quali_position` | after qualifying | 7 (the cap) for a driver without a time in common with the pole sitter; empty for the whole race if the pole sitter has no time |

`quali_gap_pct = 100 × (driver's time / pole sitter's time − 1)`, where the pole sitter is the
driver with `quali_position` 1 (not `grid`). Some choices:

- **Same session.** A driver who went out in Q1 is compared with the pole sitter's Q1 lap, a Q3
  driver with the pole lap. That compares like with like, also when conditions change between
  sessions: in 13 races since 2014 the best Q1 lap was faster than the pole lap in Q3 (mostly
  rain).
  A gap computed from each driver's best lap would turn negative there. In a wet session the gaps
  are larger, so P11 can have a smaller gap than P10.
- **Percent, not seconds.** Lap times range from under a minute to almost two minutes per
  circuit; a percentage makes circuits comparable. Median 1.35%; the pole sitter is 0.
- **Cap at 7%** (the 107% rule). Above it are mainly data errors and laps with a problem (up to
  95%); 42 rows are capped. Without a cap they would weigh heavily in Ridge.
- **Negative values** are kept: 10 rows were faster than the pole sitter in an earlier session.

The feature sets `all_quali_pace` and `upto_championship_quali_pace` contain this group
([model.md](model.md#model-variants)). Between the tune of 2026-12-08 and the Linux tune of
2026-12-09 Ridge and the XGBoost regression used it; since the Linux tune no configured model
does ([model.md](model.md#tuning-result)).

## Special cases

- The raw data stays unchanged: `build_features` returns a new table with the same index and row
  order.
- Missing qualifying (22 rows in 2014–2026): last place plus a flag in `starting_position`, empty
  in `teammate_quali_gap`, the cap (7) in `quali_gap_pct`.
- Missing qualifying times: a driver without a time gets the cap in `quali_gap_pct` (81 rows,
  including the 22 above). In the two races without any times (2025 round 6 and 2026 round 22)
  `quali_gap_pct` is empty for the whole race (42 rows).
- Pit-lane starts (`grid = 0`) play no role, because `grid` is not used.
- Non-starters (DNS) count as retirements; disqualifications do not.
- Empty historical features (NaN) are not filled in the table; each model decides for itself how
  to handle them. The Ridge measuring instrument fills them with the median of the training fold.
  In the current data, 65 rows have no driver form (the first race of 2014 and debutants) and 26
  rows have no team form (the first race of 2014 and the first race of `haas` in 2016 and
  `cadillac` in 2026); before the team lineage it was 44.

## Leakage tests

The tests in [`tests/test_features.py`](../tests/test_features.py) run offline on synthetic data
with two seasons, six races, two circuits, varying statuses and a sprint:

1. **Changing the result of race N.** For each race, `finish_position`, `position_text`,
   `status`, `points`, `laps` and `sprint_points` of race N are changed, and also `grid`: the
   final starting grid is not yet known at the prediction moment. The features of race N
   must remain identical. As a control that the test measures something, the features of later
   races must change.
2. **Leaving out the future.** The features of race N are equal, whether or not the races after
   N are in the data. This also catches global normalization and centered windows.
3. **Teammate in the same race.** Other results in race N do not change the team form of race N.

How leakage is tested in addition for the predictors and the backtest is described in
[testing.md](testing.md#guarding-against-leakage).

Tests 1 and 2 run with all groups enabled, so new groups automatically fall under them. To check
the tests themselves, two leaks were deliberately built in during development: a rolling mean
without `shift(1)` and a `shift(1)` on driver rows for team form. Both were caught by the tests.

## Measuring instrument

The final model is described in [model.md](model.md). To measure feature groups, this research
uses `RidgeFeaturePredictor` ([`linear.py`](../src/f1_predictor/models/linear.py)): median
imputation, standardization and Ridge regression (`alpha = 1.0`) on `finish_position`, retrained
in each walk-forward fold on only earlier races. The predicted finish is converted into a ranking;
equal predictions are sorted by `driver_id`. The groups are added cumulatively in the fixed order
of `FeatureConfig`. All experiments and both baselines run in a single `run_backtest` call with
`min_train_races=20`, so on exactly the same races.

```powershell
uv run f1 backtest --suite features
```

The output is `output/backtests/backtest_features.csv`, with one row per model and test race and
the same columns as `output/backtests/backtest_baselines.csv`.

## Experiment log

Run of 2026-11-24 on 13 seasons (2014 up to and including round 21 of 2026): 273 races, of which
253 test races per model. This log is a snapshot: the baseline scores in
[model.md](model.md#comparison-with-the-baselines) cover all test races to date (255 after round
23), so they differ slightly from the 253 races here. ΔMAE is the average difference per race with
the previous row (paired over the same races), with the standard error in parentheses; negative
is better.

| Experiment | MAE | Spearman | Winner correct | Podium overlap | Top-10 overlap | ΔMAE (SE) |
|---|---:|---:|---:|---:|---:|---:|
| `starting_position` | 3.527 | 0.635 | 56.1% | 2.024 | 7.648 | +0.010 (0.005)* |
| + `driver_form` | 3.467 | 0.650 | 54.5% | 1.988 | 7.771 | −0.059 (0.023) |
| + `team_form` | 3.454 | 0.653 | 54.5% | 2.028 | 7.767 | −0.014 (0.013) |
| + `championship` | 3.437 | 0.655 | 53.8% | 2.032 | 7.798 | −0.017 (0.009) |
| + `circuit_history` | 3.441 | 0.655 | 53.0% | 2.024 | 7.791 | +0.004 (0.005) |
| + `teammate` | 3.446 | 0.655 | 53.8% | 2.008 | 7.783 | +0.005 (0.010) |

\* compared with the qualifying baseline.

**Conclusions**

1. `starting_position`: Ridge on the qualifying position alone reproduces the qualifying baseline,
   as expected. The small difference comes from the 22 rows without a qualifying position, which
   the baseline always places at the back and which Ridge can otherwise place via the flag.
2. `driver_form`: the clearest gain (MAE −0.059, about 2.5 standard errors; Spearman +0.015).
   Recent form adds information on top of the starting position.
3. `team_form`: a small improvement that falls within the noise. Team strength is probably already
   largely captured by the qualifying position and the driver form.
4. `championship`: a small, marginally significant improvement (about 1.9 standard errors) and the
   best MAE and Spearman of the series.
5. `circuit_history`: no gain in a linear model, in line with the small numbers per
   driver-circuit combination from the [data exploration](exploration.md).
6. `teammate`: no gain; the qualifying positions probably already contain most of the mutual
   comparison.
7. Overall: the best combination (up to and including `championship`) improves the MAE by 0.080
   positions compared with the qualifying baseline (about 2.8 standard errors) and is better in
   51% of the races and worse in 39%. The share of correct winners does drop, from 56.1% (the
   qualifying baseline) to 53.8%. A likely explanation is that Ridge minimizes the error over the
   whole field and sometimes pushes the pole sitter back because of the form features.
   [model.md](model.md) examines this again with ranking models.

### Gap to pole (`quali_pace`), 2026-12-08

Run of 2026-12-08 on 2014 through round 23 of 2026: 255 test races per model. The six rows above
came out exactly the same as in this run's `backtest_features.csv` (the new group is last in the
order). ΔMAE is paired against the row named, with the standard error in parentheses.

| Experiment | MAE | Spearman | Winner correct | Podium overlap | Top-10 overlap | ΔMAE (SE) |
|---|---:|---:|---:|---:|---:|---:|
| + `teammate` (all six groups) | 3.438 | 0.656 | 53.7% | 2.004 | 7.788 | – |
| + `quali_pace` | 3.441 | 0.656 | 54.5% | 2.004 | 7.773 | +0.003 (0.003) |

Two one-off checks with the same Ridge on the same races (not part of the package):

| Comparison | ΔMAE (SE), all 255 races | ΔMAE (SE), validation 2015–2021 |
|---|---:|---:|
| `starting_position` + `quali_pace` vs. `starting_position` | −0.002 (0.001) | −0.001 (0.002) |
| up to `championship` + `quali_pace` vs. up to `championship` | +0.001 (0.003) | +0.007 (0.004) |

Preview on the validation races only (140 races, 2015–2021), with the tuned configurations from
`config/config.yaml`:

| Model | MAE | Winner correct | Podium overlap | ΔMAE (SE) from the gap |
|---|---:|---:|---:|---:|
| `xgb_ranker_d2_n50_all` | 3.533 | 53.6% | 2.086 | – |
| same + `quali_gap_pct` | 3.545 | 54.3% | 2.093 | +0.012 (0.016) |
| `ridge_a10_upto_championship` | 3.574 | 49.3% | 2.086 | – |
| same + `quali_gap_pct` | 3.580 | 49.3% | 2.079 | +0.006 (0.006) |

**Conclusion.** The gap to pole adds no measurable information on top of the qualifying
position. Every difference is smaller than about two standard errors, and the larger ones point
the wrong way. On top of the qualifying position alone the gain is 0.002 positions per driver.
For the final model, the validation preview gives one extra podium
place and one extra winner in 140 races, but a slightly worse MAE. That is noise.

A likely explanation: within a session the gap follows the qualifying order almost one to one,
and between sessions it mixes conditions. The spacing between drivers, which the order does not
show, apparently says little about the race result.

**Tune, 2026-12-08.** The two feature sets with the gap then joined the tuning grid (160
configurations, validation races only). By the selection rules, Ridge
(`ridge_a100_upto_championship_quali_pace`, MAE 3.574 → 3.572) and the XGBoost regression
(`xgb_regressor_d2_n100_all_quali_pace`, 3.562 → 3.547) now use the gap. The final model stays
`xgb_ranker_d2_n50_all`, without the gap, so the live predictions do not change. Details are in
[model.md](model.md#tuning-result).

**Front of the field.** The MAE rule looks at the whole field, so the same tuning run was also
checked at the front. Each configuration with the gap was compared with the same configuration
without it, on the validation races only:

| Family | Podium places, difference per 140 races | Configurations better / worse in podium | Winners, difference |
|---|---:|---:|---:|
| XGBoost ranker (ndcg) | +2.9 | 21 / 2 | −2.6 |
| XGBoost ranker (pairwise) | +1.7 | 15 / 4 | +0.2 |
| XGBoost regression | +0.2 | 15 / 7 | +0.4 |
| Ridge | 0.0 | 1 / 1 | +0.2 |

For the rankers the gap helps slightly at the front, while the MAE gets slightly worse in every
family. The effect is about one podium place in 50 races and the winner does not improve. The
configurations share the same races, so they are not independent tests. The selection rules
stay as they are: changing them after this result would mean choosing the rule that favors the
gap. A feature aimed at the front, such as the pole margin (gap P1–P2) or the gap to the car
ahead, in a separate winner or podium model is an idea for later
([roadmap](../F1-prediction-model-roadmap.md#backlog-optional-no-fixed-order)).

The differences are small, and these are historical backtest scores, not a guarantee for future
races. All groups stay enabled by default in the feature table. The feature choice per model was
made as part of the model choice, on the validation races (2015–2021); see [model.md](model.md).

### Team lineage (`team_form`), 2026-12-09

The `team_form` group now groups by team lineage instead of `constructor_id`, so renamed teams keep
their history ([`team_form`](#team_form)).

Method: the same Ridge measuring instrument and feature backtest, run before and after the change
on 2014 through round 23 of 2026: 255 test races, 140 of them in the validation seasons 2015–2021.
ΔMAE = after − before, paired per race, with the standard error in parentheses.

| Experiment | MAE before | MAE after | ΔMAE (SE), all 255 races | ΔMAE (SE), validation 2015–2021 |
|---|---:|---:|---:|---:|
| + `team_form` | 3.4457 | 3.4450 | −0.0007 (0.0027) | −0.0014 (0.0037) |
| + `championship` | 3.4280 | 3.4261 | −0.0019 (0.0026) | −0.0014 (0.0037) |
| + `circuit_history` | 3.4321 | 3.4276 | −0.0045 (0.0022) | −0.0026 (0.0031) |
| + `teammate` | 3.4377 | 3.4399 | +0.0022 (0.0022) | +0.0025 (0.0031) |
| + `quali_pace` | 3.4408 | 3.4415 | +0.0007 (0.0025) | −0.0023 (0.0032) |

The baselines and the rows before `team_form` are identical. 100 of the 5,611 rows change: 10 each
in renault 2016, manor 2015, racing_point 2019, alfa 2019, alphatauri 2020, alpine 2021,
aston_martin 2021, rb 2024, sauber 2024 and audi 2026, the first races of a season. Spot checks:

- sauber 2024 round 1 `team_points_mean_5`: 4.2 → 0.0, which is alfa's last five races of 2023.
- aston_martin 2021 round 1: empty → 13.8.
- alpine 2021 rounds 1–3: empty / 0.0 / 1.5 → 12.2 / 9.2 / 9.6.
- audi 2026 round 1: empty → 2.2.
- rb 2024 round 1: empty → 3.4.

Winners and podium places are unchanged, except +3 winners for the row up to `circuit_history`
and +1 podium place for the row up to `quali_pace`.

**Conclusion.** The inputs are now correct, but the effect on the linear measuring instrument is
within the noise, as expected with 100 changed rows. The effect on the tuned models follows from
the re-tune ([model.md](model.md)). The tables above this subsection were measured with the old
team form, so their `team_form` and later rows differ slightly from a new run of
`f1 backtest --suite features`.

### More history (2010–2013), 2026-12-10

Question: do the seasons 2010–2013 as extra training history improve the models? Design and
decision are in [model.md](model.md#more-history-20102013); this is the feature side. The team
lineage got the renames of that era (`virgin` → `marussia`, `lotus_racing` → `caterham`; `renault`
was already mapped to `lotus_f1`), which changes nothing on the data from 2014. With the 2010 data
team form continues over the renames of 2012: `team_finish_mean_5` at 2011 round 19 → 2012 round 1
goes from 17.4 (`lotus_racing`) to 17.0 (`caterham`), from 20.2 (`virgin`) to 20.3 (`marussia`) and
from 14.5 (`renault`) to 14.0 (`lotus_f1`).

Method: the same Ridge measuring instrument, `min_train_races` 97 with the data from 2010 against 20
with the data from 2014, so exactly the same 140 validation races (2015 round 2 through 2021) are
scored; the baselines are identical on both. ΔMAE = 2010 history − 2014 history, paired per race,
with the standard error in parentheses; negative is better.

| Experiment | MAE, 2014 history | MAE, 2010 history | ΔMAE (SE), validation |
|---|---:|---:|---:|
| `starting_position` | 3.6365 | 3.6372 | +0.0007 (0.0040) |
| + `driver_form` | 3.6119 | 3.6223 | +0.0104 (0.0124) |
| + `team_form` | 3.5949 | 3.5829 | −0.0120 (0.0133) |
| + `championship` | 3.5769 | 3.5716 | −0.0053 (0.0138) |
| + `circuit_history` | 3.5829 | 3.5827 | −0.0002 (0.0146) |
| + `teammate` | 3.6082 | 3.5833 | −0.0249 (0.0137) |
| + `quali_pace` | 3.6097 | 3.5899 | −0.0199 (0.0156) |

The features of the rows from 2014 onward (5,611 rows) change only where the history matters:
`circuit_prior_races` in 1,691 rows and `circuit_delta_shrunk` in 2,138, the driver and team form
columns in 50–186 rows (21–22 rows of early 2014 lose their empty value). The starting position,
the championship columns, the teammate gap and `quali_gap_pct` are unchanged.

**Conclusion.** The first two rows are 0.001 and 0.010 worse with the 2010 history, the five rows
from `team_form` on are 0.000 to 0.025 better, and every difference is within about 1.8 standard
errors. The largest gains are in the rows with the most features (`teammate`, `quali_pace`), which
matches the pattern of the tuned models: more history helps the larger configurations a little, not
the best ones ([model.md](model.md#more-history-20102013)). The data keeps starting in 2014.

## Limitations

- The team lineage map (`TEAM_LINEAGE`) is maintained by hand: a future rename or takeover starts
  without team history until an entry is added. It covers the renames from 2010 onward (the data
  starts in 2014; 2010–2013 was tested as extra history); seasons before 2010 need the renames of
  that era, each pointing straight at the root (e.g. `honda` and `brawn` → `mercedes`,
  `bmw_sauber` → `sauber`). A wrong entry that links two teams racing in the same race is
  rejected with an error instead of merging them.
- `retirement_mask` (driver form) and `classified_mask` (the classified label and the position
  score) disagree on rows with a status `+N Laps` but a `position_text` of `R`: the first counts
  them as finished, the second as not classified. In the current data that is one row (2014
  round 1, Bianchi); with the 2010–2013 seasons added there are 7 more. A small quirk, left as it
  is.
- Point systems differ per period: double points in the last race of 2014, an extra point for the
  fastest lap in 2019–2024 and sprints from 2021. Points features are therefore not fully
  comparable across seasons.
- Form windows run across season boundaries and regulation changes (2022, 2026).
- The circuit feature does not correct for team strength: a driver who switches teams compares
  their circuit results with an average over different cars.
- Finishing positions are not normalized for the field size (18–22 participants).
- Weather, tire strategy and practice data are not in the data and are not used. Qualifying times
  are, via `quali_pace`, but the final model does not use that group (see the experiment log).
