# Feature experiments (archive)

This page archives the detailed feature experiments behind [features.md](../features.md): the
conclusions of the first experiment series and the later experiments on the gap to pole, team
lineage, more history and Elo ratings. The text is kept as it was written at the time. The short
verdicts and the first table are in the [experiment log](../features.md#experiment-log); the model
side of these experiments is in [model.md](../model.md) and
[model-experiments.md](model-experiments.md).

## Conclusions of the first experiment series (2026-11-24)

The table is in the [experiment log](../features.md#experiment-log).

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
   driver-circuit combination from the [data exploration](../exploration.md).
6. `teammate`: no gain; the qualifying positions probably already contain most of the mutual
   comparison.
7. Overall: the best combination (up to and including `championship`) improves the MAE by 0.080
   positions compared with the qualifying baseline (about 2.8 standard errors) and is better in
   51% of the races and worse in 39%. The share of correct winners does drop, from 56.1% (the
   qualifying baseline) to 53.8%. A likely explanation is that Ridge minimizes the error over the
   whole field and sometimes pushes the pole sitter back because of the form features.
   [model.md](../model.md) examines this again with ranking models.

## Gap to pole (`quali_pace`), 2026-12-08

Run of 2026-12-08 on 2014 through round 23 of 2026: 255 test races per model. The six rows of the
[experiment log](../features.md#experiment-log) came out exactly the same as in this run's `backtest_features.csv` (the new group is last in the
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
[model.md](../model.md#tuning-result).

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
([roadmap](../../F1-prediction-model-roadmap.md#backlog-optional-no-fixed-order)).

The differences are small, and these are historical backtest scores, not a guarantee for future
races. All groups stay enabled by default in the feature table. The feature choice per model was
made as part of the model choice, on the validation races (2015–2021); see [model.md](../model.md).

## Team lineage (`team_form`), 2026-12-09

The `team_form` group now groups by team lineage instead of `constructor_id`, so renamed teams keep
their history ([`team_form`](../features.md#team_form)).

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
the re-tune ([model.md](../model.md)). The tables of the [experiment log](../features.md#experiment-log) were measured with the old
team form, so their `team_form` and later rows differ slightly from a new run of
`f1 backtest --suite features`.

## More history (2010–2013), 2026-12-10

Question: do the seasons 2010–2013 as extra training history improve the models? Design and
decision are in [model.md](../model.md#more-history-20102013); this is the feature side. The team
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
the best ones ([model.md](../model.md#more-history-20102013)). The data keeps starting in 2014.

## Elo ratings (`elo`), 2026-12-15

Question: does an Elo rating of drivers and teams add information on top of the existing groups,
and is it worth showing as a ranking? The group definition is in [features.md](../features.md).

**Design** (decided on 2026-12-15, before any result)

- **One combined rating.** A driver's strength in a race is the driver rating plus the team rating
  (team = lineage, as in `team_form`).
  - Every pair of classified drivers in a race is one duel, and a duel updates both ratings with
    the same surprise.
  - The team rating moves by the sum of the surprises of its drivers, so a duel between teammates
    cancels out for the team and only moves the driver ratings. The driver rating therefore means
    "better or worse than the car".
  - Not-classified drivers (retirement, non-starter, disqualification) keep their ratings, as with
    `label: classified`.
  - At the start of each season every rating is pulled back towards 1500 by a reversion factor,
    one for drivers and one for teams.
- **Parameters on the validation races.** `K` for drivers and for teams ∈ {8, 16, 32, 64, 128},
  reversion for drivers and for teams ∈ {0, 0.25, 0.5}: 225 combinations.
  - Each combination is scored as the Elo predictor (the order by strength alone) on the 140
    validation races (2015 round 2 through 2021), with the same folds as every backtest.
  - The rule: the lowest mean MAE. On a tie, the smaller driver `K`, then the smaller team `K`,
    then less reversion. The choice is fixed in the `features` section of `config/config.yaml`
    before the group is measured.
- **Measuring, a diagnostic.**
  - The Ridge feature backtest gets the cumulative row `+ elo`.
  - A one-off Ridge check: `upto_championship` + `elo` against `upto_championship`.
  - A preview of the four tuned models with the Elo group added, paired per race on the
    validation races.
- **Adoption rule, fixed in advance.** Two feature sets with the group, `all_elo` and
  `upto_championship_elo`, join the tuning grid (320 → 480 configurations), and the Linux Tuning
  workflow always re-tunes on an experiment branch.
  - The final model switches only if the one that the selection rules give after that re-tune has
    a lower validation MAE than the current final model (`xgb_ranker_d2_n50_classified_all`) by
    more than one standard error of the paired per-race difference (ΔMAE + SE < 0).
  - Otherwise the grid stays at 320 and the experiment branch is not merged. The `elo` group, the
    Elo predictor (a third baseline) and the ratings file stay either way.
  - The holdout is only reported, after the decision.
- **Known limitation in advance.** The data starts in 2014, so the ratings have one season to
  settle before the first validation race.

**Parameters (2026-12-15).** The rule chose `k_driver` 16, `k_team` 64, `reversion_driver` 0.25
and `reversion_team` 0.5 (`output/backtests/elo_tuning.csv`).

- The Elo baseline's validation MAE is 3.768, +0.147 against the qualifying order (SE 0.066). On
  its own the rating is worse than the qualifying order, as expected: it knows nothing about
  qualifying.
- The team reversion lies at the edge of the grid. The surface is flat there: the best MAE is
  3.781, 3.772 and 3.768 at a team reversion of 0, 0.25 and 0.5. The ten best sets lie within
  0.012 MAE of each other. The grid stays as fixed in advance.
- A strong team reversion and a large team K mean that the car rating is mostly rebuilt each
  season, while the driver rating carries over.

**Measurements (diagnostic, Windows).** ΔMAE is paired per race against the row named, with the
standard error in parentheses.

| Comparison | ΔMAE (SE), all 255 races | ΔMAE (SE), validation 2015–2021 |
|---|---:|---:|
| Ridge feature backtest: + `elo` vs. + `quali_pace` (all eight groups vs. seven) | −0.017 (0.010) | −0.030 (0.011) |
| Ridge, `upto_championship` + `elo` vs. `upto_championship` | −0.010 (0.010) | −0.013 (0.011) |

Preview on the validation races (140 races): the four tuned models with the Elo columns added,
against the same models without them.

| Model | MAE with Elo | ΔMAE (SE) | Podium places | Winners |
|---|---:|---:|---:|---:|
| `ridge_a10_classified_h48_upto_championship` | 3.543 | −0.021 (0.013) | 292 → 289 | 76 → 77 |
| `xgb_regressor_d2_n100_classified_upto_championship` | 3.540 | −0.016 (0.017) | 291 → 285 | 79 → 78 |
| `xgb_ranker_d2_n50_classified_all` (final model) | 3.515 | −0.003 (0.016) | 298 → 296 | 77 → 75 |
| `xgb_ranker_ndcg_d3_n100_classified_all` | 3.599 | +0.008 (0.018) | 286 → 286 | 76 → 73 |

- The rating adds a little to the linear model: in the Ridge feature backtest the gain is about
  2.9 standard errors on the validation races.
- The tree models gain little or nothing, and the podium gets slightly worse. The form and
  championship features probably already carry most of what the rating knows.

**Re-tune and decision (Tuning workflow, run 49627689065, branch `feat/elo-retune`).** The grid
with `all_elo` and `upto_championship_elo` (480 configurations), the half-life stage and the odds
stage, on the 140 validation races.

| Family | Chosen after the re-tune | Validation MAE | Podium overlap | Winner correct |
|---|---|---:|---:|---:|
| Ridge | `ridge_a10_classified_h48_upto_championship_elo` | 3.543 | 2.064 | 55.0% |
| XGBoost regression | `xgb_regressor_d1_n100_classified_upto_championship_elo` | 3.536 | 2.071 | 55.0% |
| XGBoost ranker (pairwise) | `xgb_ranker_d2_n300_classified_upto_championship_elo` | 3.508 | 2.071 | 54.3% |
| XGBoost ranker (ndcg) | `xgb_ranker_ndcg_d1_n300_classified_all_elo` | 3.554 | 2.114 | 56.4% |
| current final model | `xgb_ranker_d2_n50_classified_all` | 3.516 | 2.114 | 55.0% |

- All four families choose a feature set with Elo, each with a lower validation MAE than its
  current choice (by 0.008 to 0.028).
- The final-model rule would now choose the ndcg ranker: it ties the current final model on
  podium overlap and wins the tie on correct winners.
- Its validation MAE is 3.554, 0.038 worse than the current final model's 3.516. The adoption rule
  needs ΔMAE + SE < 0, which a positive difference can never meet, so the paired standard error
  was not needed.

**Conclusion: not adopted.** The final model stays `xgb_ranker_d2_n50_classified_all` and the
grid stays at 320. `feat/elo-retune` is not merged. The holdout was not scored for the Elo
models, because nothing changes.

- **What stays:** the `elo` group (built, unused by the configured models), the Elo baseline in
  every backtest, and `output/elo_ratings.json` for the website.
- **The rating does add a little to the per-family MAE**, the largest gain for the linear model.
  It does not add enough to change the best top-3 model, and more search on the same 140 races
  is the risk the classified-label run showed ([model.md](../model.md#limitations)).
- **As a predictor on its own** the Elo order is worse than the qualifying order: +0.147 MAE on the
  validation races and +0.458 on the holdout. It is better than the championship points (+0.414
  and +0.573).
