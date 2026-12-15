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
| `groups` | all eight groups | enabled feature groups; the column order is fixed |
| `form_windows` | `(3, 5)` | windows (number of races) for driver and team form |
| `rate_window` | `10` | window for the retirement rate and the teammate comparison |
| `circuit_shrinkage` | `3.0` | k in the shrinkage of the circuit feature; higher pulls harder towards 0 |
| `elo_k_driver`, `elo_k_team` | tuned, see [`elo`](#elo) | K-factor: how far one race moves a driver and a team rating |
| `elo_reversion_driver`, `elo_reversion_team` | tuned | share of the distance to 1500 a rating loses at a season start (0–1) |

Unknown or duplicate groups, empty, duplicate or non-positive windows, a negative or
infinite shrinkage, a K-factor that is not a finite number above 0 and a reversion outside 0–1
raise a `ValueError`.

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
see the [archive](history/feature-experiments.md#team-lineage-team_form-2026-12-09) for the
effect of this fix.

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

### `elo`

| Column | Meaning | Source | Available | Missing |
|---|---|---|---|---|
| `elo_driver` | the driver rating `D` before race N | `finish_position`, `position_text`, `status` of earlier races | before race N | 1500 for a driver without classified earlier races |
| `elo_team` | the team rating `T` of the team's lineage before race N | same, plus `constructor_id` | before race N | 1500 for a new lineage |
| `elo_expected_share` | the mean Elo probability that the driver beats each of the other participants of race N, from the strengths `D + T` | the ratings above and the entry list of race N | after qualifying | 0.5 in a field of one; never empty |

One combined rating in [`elo.py`](../src/f1_predictor/features/elo.py): a driver's strength in a
race is `s = D + T`, the driver plus the car.

- **Duels.** After each race every pair of classified drivers (the definition of the
  [position score](evaluation.md#position-score), `classified_mask`) is one duel, won by the
  driver ahead. Driver `i` gets `wins_i`, the number of classified drivers behind, against
  `expected_i = Σ_j 1 / (1 + 10^((s_j − s_i) / 400))`. The surprise is
  `(wins_i − expected_i) / (m − 1)` for m classified drivers.
- **Update.** `D_i` moves by `elo_k_driver × surprise_i`. The team's `T` moves by
  `elo_k_team ×` the summed surprise of its classified drivers. All surprises use the strengths
  from before the race, so the update is zero-sum and the mean stays 1500.
- **Teammates.** In a duel between teammates the team part cancels: the two surprises sum to zero
  for the team, so only the driver ratings move. `D` therefore means "better or worse than the
  car", and `T` carries the car.
- **Not classified.** Retirements, non-starters and disqualifications neither win nor lose: their
  ratings stay, as with `label: classified` ([model.md](model.md#hyperparameters)). A race with
  fewer than two classified drivers changes nothing (also a race whose result is not known yet).
- **Season start.** Before the first race of a season every known rating moves back towards 1500:
  `R ← 1500 + (1 − r)(R − 1500)`, with `elo_reversion_driver` for drivers and
  `elo_reversion_team` for teams.
- **Team lineage.** `T` follows the lineage of `TEAM_LINEAGE`, as in [`team_form`](#team_form),
  so a renamed team keeps its rating. A wrong entry that links two teams of the same race is
  rejected with an error.
- **Parameters.** The four numbers were chosen on the validation races
  ([model.md](model.md#elo-rating)).

The same ratings drive the Elo predictor, the third baseline, and the ratings file of `f1 elo`
([usage.md](usage.md)). The ratings start in 2014, the first season of the data, so they have
one season to settle before the first validation race (2015 round 2).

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
- The Elo ratings use the position-score definition of classified instead: retirements,
  non-starters and disqualifications (also a disqualification with a numeric `position_text`) do
  not duel and keep their ratings. Without earlier classified races a rating is 1500, never empty.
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
of `FeatureConfig`. All experiments and the baselines run in a single `run_backtest` call with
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

Verdicts, one line each:

- `starting_position`: Ridge on the qualifying position alone reproduces the qualifying baseline.
- `driver_form`: the clearest gain (MAE −0.059, about 2.5 standard errors).
- `team_form`: a small improvement within the noise. `championship`: a small, marginally
  significant improvement (about 1.9 standard errors) and the best MAE and Spearman of the series.
- `circuit_history` and `teammate`: no gain in a linear model.
- Overall: up to and including `championship` improves the MAE by 0.080 compared with the
  qualifying baseline (about 2.8 standard errors), but the share of correct winners drops from
  56.1% to 53.8%; [model.md](model.md) examines this again with ranking models.
- `quali_pace` (gap to pole, 2026-12-08): no measurable gain on top of the qualifying position
  (+0.003, SE 0.003, in the feature backtest), also not in a validation preview of the final model.
  No configured model uses it since the Linux tune of 2026-12-09.
- Team lineage (`team_form`, 2026-12-09): 100 of the 5,611 rows change; the effect on the Ridge
  feature backtest is within the noise (at most 0.005 MAE).
- More history (2010–2013, 2026-12-10): no clear gain, the data keeps starting in 2014; the team
  lineage also covers the renames of that era.
- `elo` (driver + team Elo rating, 2026-12-15): in the Ridge feature backtest −0.017 MAE (SE
  0.010) on all races and −0.030 (0.011) on the validation races. In a re-tune with Elo feature
  sets every family chose one, but the final model they would give is 0.038 worse in validation
  MAE than the current one, so by the rule fixed in advance no configured model uses it.

The full conclusions, tables and one-off checks are in
[history/feature-experiments.md](history/feature-experiments.md).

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
