# Rain experiment (archive)

Would the odds be better if the model knew that a race is wet? The question comes from the
weather item in the [backlog](../../F1-prediction-model-roadmap.md#backlog-optional-no-fixed-order).
The experiment gives the odds *perfect* knowledge of the rain. If that does not help, a rain
forecast, which is less certain, is not worth building.

## Rule, fixed before the first run on real data (2026-12-30)

Nothing below changes after the first run. A code error is fixed in a commit of its own and named
under the result; the labels and the rule stay as they are.

### Data

- Only the 140 validation races of 2015–2021. Season files after 2021 are not read, so the holdout
  is neither loaded nor scored.
- Walk-forward with the folds of `run_backtest` (`walk_forward_folds`) and the configured
  `backtest.min_train_races` (20).
- Known before this rule was written: the number of wet races and the overall scores of the
  current odds. Not looked at: any score split by wet and dry.

### Labels

[rain-labels.csv](rain-labels.csv) has one row per validation race, with the Wikipedia article and
revision it was read from.

- `wet`: the infobox or the race report mentions rain or a wet track at any point during the race.
  This is the label the decision uses: **17 races** (and the excluded one).
- `rain_tyres`: at least one car raced on intermediate or full wet tyres: 15 races. It leaves out
  Portugal 2020 and Styria 2021, with only a little rain. A side check without a say in the
  decision.
- `excluded`: Belgium 2021, which only had laps behind the safety car. Its result is the starting
  order, so it says nothing about racing in the rain. It counts as neither wet nor dry.

A race whose article mentions no rain is dry. The labels are knowledge from after the race, so they
may never become a feature.

Gridded weather data was considered as the label and rejected: ERA5 (cells of about 25 km, via
Open-Meteo) has at least 1 mm in the race window for only 7 of the 140 races, and just 4 of those
7 are wet according to the infoboxes.

### Reference and measure

- **Reference:** the current odds, computed in the same run: the configured final model, features,
  temperature, retirement option, seed and number of simulations.
- **Main measure:** `brier_mean` per race, the measure the temperature was chosen on.

### Part 1: wet against dry (descriptive)

For the reference, the mean over the wet and over the dry races of `mae_positions`, `brier_mean`,
`log_loss_win` and the share of drivers not classified, with the gap wet − dry and its standard
error `√(s²_wet / n_wet + s²_dry / n_dry)`. This part decides nothing.

### Part 2: a temperature of its own for wet races

Rain is the same for every driver, so it mainly makes a race less predictable. In the odds that is
the temperature.

- The candidates are the 21 temperatures of the odds tuning (`temperature_candidates` on the score
  spread of all validation races). The retirement option stays as configured.
- **Leave one out:** each wet race is scored with the temperature that has the lowest mean
  `brier_mean` on the *other* wet races, rounded to 9 decimals; on a tie the larger temperature.
- **Comparison:** the difference wet temperature − reference per wet race, its mean (negative is
  better) and the standard error `std(ddof=1) / √races`.
- Also reported, without a say: the best single temperature chosen *and* scored on all wet races.
  This is too optimistic by construction, so it is an upper bound for this approach.

### Decision

- **Continue** with a plan for real rain forecasts only if the leave-one-out difference is better
  by more than two standard errors (mean difference < −2 SE). Two instead of the one of the winner
  experiment, because there are few wet races and a follow-up is expensive.
- Otherwise: **stop** and record the negative result.
- Even "continue" changes neither the configuration nor the predictions.

### Running it

```powershell
uv run python -m f1_predictor.evaluation.rain_experiment
```

It writes `rain_experiment.csv` (one row per race) and `rain_experiment_summary.csv` (one row per
label) to `output/backtests/` (another folder can be given as argument).
