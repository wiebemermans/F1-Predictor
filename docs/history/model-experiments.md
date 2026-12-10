# Model experiments (archive)

This page archives the experiments, earlier tuning runs and measurements behind
[model.md](../model.md), moved out of it to keep that page short. The text is kept as it was
written at the time: statements such as "now" and "the final model" describe the state of that run
and may be out of date. The current configuration, scores and rules are in
[model.md](../model.md). The feature-side experiments are in
[feature-experiments.md](feature-experiments.md).

Contents: the platform comparison (Windows and Linux), training on classified finishers, team
lineage, earlier tuning runs, patterns in the tuning, how the grid came to be, the recency-weight
results, the comparison with the previously configured models, more history (2010–2013), winner
versus pole sitter, the last six races of 2026, the earlier conclusions, and timing and platform
measurements.

## The platform (Windows → Linux)

The tuning moved to Linux with the manual Tuning workflow
([automation.md](../automation.md#tuning-on-linux-tuneyml)). Its first run (2026-12-09, run
48373525024, committed as `c2985b4`) was a baseline: the unchanged code and the 160 configurations
of the Windows tune of 2026-12-08, so the platform effect could be read before the changes below.

- **Ridge and the baselines are identical** on both platforms. All 144 XGBoost rows of the grid
  differ; the largest difference in MAE is 0.072 (ranker; the regression up to 0.044, the ndcg
  ranker up to 0.038). In the half-life stage 5 ndcg rows differ.
- **The grid winners of two families changed.** Validation MAE of the grid winner per family:

  | Family | Windows winner (MAE) | Linux winner (MAE) | Windows winner on Linux | Linux winner on Windows |
  |---|---|---|---:|---:|
  | Ridge | `ridge_a100_upto_championship_quali_pace` (3.572) | the same (3.572) | 3.572 | 3.572 |
  | XGBoost regression | `xgb_regressor_d2_n100_all_quali_pace` (3.547) | `xgb_regressor_d2_n100_all` (3.552) | 3.562 | 3.562 |
  | XGBoost ranker (pairwise) | `xgb_ranker_d2_n50_all` (3.533) | `xgb_ranker_d2_n50_all_quali_pace` (3.543) | 3.554 | 3.545 |
  | XGBoost ranker (ndcg) | `xgb_ranker_ndcg_d1_n300_all` (3.577) | the same (3.577) | 3.577 | 3.577 |

  The differences between the two best configurations of a family are 0.01–0.02 positions of MAE,
  the same size as the difference a single configuration shows between the platforms (for
  example 0.021: `xgb_ranker_d2_n50_all` has 3.533 on Windows and 3.554 on Linux).
- **Half-life stage on Linux.** The pairwise ranker with `h48` won its family (MAE 3.5311 against
  3.5434 without; 290 against 291 podium places); no half-life won for the other families. On
  Windows every half-life had made every family worse. The gain of 0.012 is smaller than the
  largest platform difference in a single row, so it is not evidence either
  ([second stage](../model.md#second-stage-recency-weights)).
- **By the rules** the final model would have stayed the pairwise ranker (290 podium places, 77
  winners; Ridge also 290, with 72 winners). This configuration was not committed to
  `config/config.yaml`: the final tune followed directly.

## Training on classified finishers

`label: classified` ([Hyperparameters](../model.md#hyperparameters)) doubled the grid. The best configuration
per family with the official label against the best with the classified label (validation, 140
races; ΔMAE and its SE against the qualifying order, which has 3.6214 MAE, 294 podium places and
75 winners):

| Family | Best official label | Best classified label | Classified better in the same-setting pairs |
|---|---|---|---:|
| Ridge | `ridge_a100_upto_championship_quali_pace`: 3.5695, −0.052 (0.039), 290 / 72 | `ridge_a10_classified_upto_championship`: 3.5655, −0.056 (0.039), 293 / 75 | 12 of 16 (mean −0.006) |
| XGBoost regression | `xgb_regressor_d2_n50_all`: 3.5540, −0.067 (0.040), 283 / 70 | `xgb_regressor_d2_n100_classified_upto_championship`: 3.5410, −0.080 (0.041), 292 / 79 | 38 of 48 (mean −0.040) |
| XGBoost ranker (pairwise) | `xgb_ranker_d2_n50_all_quali_pace`: 3.5403, −0.081 (0.037), 290 / 76 | `xgb_ranker_d2_n50_classified_all`: 3.5156, −0.106 (0.039), 296 / 77 | 44 of 48 (mean −0.039) |
| XGBoost ranker (ndcg) | `xgb_ranker_ndcg_d3_n100_upto_championship_quali_pace`: 3.5860, −0.035 (0.043), 293 / 74 | `xgb_ranker_ndcg_d3_n100_classified_all`: 3.5816, −0.040 (0.043), 289 / 75 | 23 of 48 (mean +0.005) |

The last two numbers in the cells are podium places and winners. A "same-setting pair" is a
configuration with and without the label and otherwise equal (feature set, depth, trees or
`alpha`); the mean is the average difference in MAE (negative is better for the classified label).

- **The label helps the trees most.** For the regression and the pairwise ranker the classified
  label is better in 38 of 48 and 44 of 48 pairs, and the number of configurations that are worse
  than the qualifying order on MAE drops from 18 to 3 for the regression and from 14 to 2 for the
  ranker. Deep and large trees suffer less: the regression with depth 4 and 300 trees (feature set
  `all`) has MAE 3.744 with the official label and 3.604 with the classified label.
- **Ridge gains little** (12 of 16 pairs, 0.006 on average), and **the ndcg ranker nothing**
  (23 of 48, +0.005): 19 of its 48 configurations are worse than the qualifying order with
  either label.
- **Chosen in every family.** The selection rules prefer the official label on a tie, and still
  choose the classified label in all four families.
- **Paired per race.** Same settings, validation, classified against official, from a separate
  local run on Windows (Ridge is identical on both platforms, XGBoost differs):

  | Settings | ΔMAE (SE) | Races better / worse | Podium places | Winners |
  |---|---:|---:|---:|---:|
  | ranker `d2_n50_all` | −0.011 (0.017) | 52 / 53 | 296 → 298 | 81 → 77 |
  | Ridge `a10_upto_championship` | −0.007 (0.014) | 51 / 49 | 292 → 293 | 69 → 75 |
  | regression `d2_n100_upto_championship` | −0.013 (0.021) | 62 / 50 | 281 → 291 | 73 → 79 |

  On Linux the same pairs are 3.5549 → 3.5156 for the ranker (podium 290 → 296, winners 78 → 77),
  3.5720 → 3.5655 for Ridge and 3.5793 → 3.5410 for the regression (284 → 292, 71 → 79).
- **Reading.** The direction is consistent across almost all configurations of three families, but
  per configuration the gain is within the noise, and the configurations share the same races, so
  the 48 pairs are not independent evidence. The difference between Windows and Linux for XGBoost
  (ranker: −0.011 on Windows, −0.039 on Linux) is as large as the effect. The holdout shows
  whether it carried over: [Comparison with the baselines](../model.md#comparison-with-the-baselines).

## Team lineage

The `team_form` group now follows a team through renames, which changed 100 of the 5,611 rows and
moved the Ridge feature backtest by at most 0.005 MAE, within the noise
([experiment log](feature-experiments.md#team-lineage-team_form-2026-12-09)). On the same configurations
with the official label, the Linux baseline run and the final run differ only by this change: the
pairwise ranker `xgb_ranker_d2_n50_all_quali_pace` went from 3.5434 to 3.5403 and Ridge
`ridge_a100_upto_championship_quali_pace` from 3.5723 to 3.5695. That is small.

## Earlier tuning runs

- **2026-11-24 (Windows).** Ridge `ridge_a10_upto_championship`, the regression
  `xgb_regressor_d2_n100_all` and the pairwise ranker `xgb_ranker_d2_n50_all`, which became the
  final model (Ridge had the same 292 podium places and the ranker won the tie on correct winners,
  75 against 69).
- **2026-12-08 (Windows).** The two feature sets with the gap to pole were added (160
  configurations). Ridge chose `ridge_a100_upto_championship_quali_pace` (MAE 3.572) and the
  regression `xgb_regressor_d2_n100_all_quali_pace` (3.547); both rankers kept their feature set
  (`xgb_ranker_d2_n50_all`, 3.533 and `xgb_ranker_ndcg_d1_n300_all`, 3.577), so the final model and
  every live prediction stayed the same. The gap to pole itself is in the
  [experiment log](feature-experiments.md#gap-to-pole-quali_pace-2026-12-08).

## Patterns in the tuning

All figures in this section are validation MAE from `model_tuning.csv` (320 configurations),
checked against the 160-configuration grid of 2026-12-08, whose patterns they mostly confirm.

- **More capacity is worse**, for the regression and the pairwise ranker, most clearly with the
  official label. From depth 2 onward the validation MAE gets almost always worse with deeper and
  more trees; depth 4 with 300 trees (feature set `all`) is worse than the qualifying baseline
  (3.744 for the regression, 3.749 for the ranker, against 3.621). Stumps (depth 1) are slightly
  less good than depth 2. With about 5000 rows and a noisy label, trees overfit quickly, and
  there is little non-linear signal on top of what Ridge already captures. With the classified
  label the penalty is much smaller: the same depth-4 configurations score 3.604 and 3.566, so
  better than the qualifying order, though still worse than depth 2 with 50 trees (3.546 and
  3.516).
- **The ndcg ranker learns more slowly**, but no longer needs the edge of the grid. At depth 1
  and 2 its MAE improves with more trees (official label, feature set `all`: 3.743 → 3.591 for
  depth 1, 3.663 → 3.595 for depth 2, from 50 to 300 trees); at depth 3 and 4 it is flat
  (3.596–3.622). The best configuration now has depth 3 and 100 trees, so the question whether it
  would still improve with more trees at depth 1 (the best of the 2026-12-08 grid, at the edge)
  does not matter for the chosen model.
- **Winner per family.** Averaged over the configurations without the gap (24 per XGBoost
  family, 8 for Ridge), the pairwise ranker has the highest share of correct winners on the
  validation races: 54.2% with the official label and 55.5% with the classified label, against
  53.5% and 53.4% for the ndcg ranker, 50.7% and 52.6% for Ridge and 46.6% and 51.6% for the
  regression. The qualifying baseline has 53.6%. The classified label lifts the regression most
  (+5 percentage points); one race in 140 is 0.7 points. On the 2026-12-08 grid the ndcg ranker
  had the highest average (54.0%); that no longer holds.
- **Feature sets.** For every family and label the best MAE of the four feature sets differs by at
  most 0.031 between the best and the worst set. The pairwise ranker with the classified label
  has the widest spread: `all` (3.516) is 0.027 better than the next feature set. The gap to pole
  helps the best official-label ranker (3.5549 → 3.5403 with `all`) and Ridge slightly (3.5720 → 3.5695 with `upto_championship`), but with the
  classified label the best configuration with the gap is worse than the best without it in 7 of
  the 8 comparisons (family × `all` or `upto_championship`), by 0.003 to 0.026; the exception is
  the pairwise ranker on `upto_championship` (0.003 better).
- **Ridge regularization.** `alpha = 10` is best for `upto_championship` with both labels
  (3.5720 official, 3.5655 classified). For the other feature sets the best `alpha` is 100, the
  edge of the grid. The grid was not expanded: the chosen configuration is not on the edge, and
  `alpha = 100` is worse for `upto_championship` with the classified label (3.5742).

## How the grid came to be this way

1. The original grid had `max_depth` ∈ {2, 3, 4} and `n_estimators` ∈ {100, 300}. In that first
   run, for the regression and the pairwise ranker the smallest settings (depth 2, 100 trees)
   were best, at the edge of the grid. Therefore depth 1 and 50 trees were added and the whole
   grid was run again; this used validation races only.
2. In that second run the best pairwise ranker is again on an edge (50 trees). The grid was
   nevertheless not expanded further. The neighbors (depth 2 with 100 trees, depth 1 with 300
   trees) are only about 0.02 positions worse, much less than the standard error. Searching even
   more on the same 140 races would mostly fit noise.
3. The ndcg ranker was then added as a fourth family on the same grid, and the whole grid was run
   again. The 56 existing configurations gave exactly the same scores.
4. On 2026-12-08 the two feature sets with the gap to pole (`quali_pace`) were added, after the
   feature backtest and a preview on the validation races had shown no clear gain
   ([experiment log](feature-experiments.md#gap-to-pole-quali_pace-2026-12-08)). The whole grid of 160
   configurations was run again (on Windows, like the earlier runs), in 1 h 56 min. The 80
   existing configurations gave exactly the same scores.
5. The optional hyperparameter `label: classified` ([Hyperparameters](../model.md#hyperparameters)) doubled
   the grid to 320 configurations: each of the 160 earlier ones is now scored without and with it.
   Both this grid and a Linux run of the 160 earlier configurations on the unchanged code were
   run in the Tuning workflow on Linux ([the platform](#the-platform-windows--linux)). The scores
   of the 320 are in [Tuning result](../model.md#tuning-result).

## Second stage: recency weights, results (2026-12-09)

The stage itself is described in [model.md](../model.md#second-stage-recency-weights).

- **Why a stage and not the grid × half-lives.** The full grid with four extra values would be
  1,600 configurations (320 × 5) against 20 for the stage. Searching that much more on the same
  140 races would also mostly fit noise (step 2 under "How the grid came to be this way").
- **Possible follow-up.** If a half-life clearly wins, a neighbourhood run is possible: the
  half-lives combined with nearby depth, number of trees and `alpha`.

**Result (2026-12-09, Linux).** Only Ridge picks a half-life: `h48`, with a validation MAE of
3.5643 against 3.5655 unweighted. The other three families keep their unweighted winner, so
`config/config.yaml` has `half_life: 48` for Ridge only. Validation MAE per family, from
`output/backtests/model_tuning_half_life.csv` (the grid winners of
[Tuning result](../model.md#tuning-result)):

| Family | Unweighted | `h96` | `h48` | `h24` | `h12` |
|---|---:|---:|---:|---:|---:|
| Ridge | 3.5655 | 3.5651 | **3.5643** | 3.5645 | 3.5654 |
| XGBoost regression | **3.5410** | 3.5538 | 3.5653 | 3.5753 | 3.5808 |
| XGBoost ranker (pairwise) | **3.5156** | 3.5201 | 3.5334 | 3.5468 | 3.5578 |
| XGBoost ranker (ndcg) | **3.5816** | 3.6099 | 3.6114 | 3.5992 | 3.6270 |

- **Ridge gains 0.0012.** All five Ridge rows lie within 0.0012 of each other, and the podium
  places and winners move by one in either direction (293 → 292 podium places, 75 → 76
  winners). The rules choose on MAE, so `h48` is configured; it is a choice that changes nothing
  visible.
- **For the other families the stronger the weighting, the worse.** For the regression and the
  pairwise ranker a half-life of 96 races costs least and 12 races costs most. For the ndcg ranker
  `h24` is the best weighted row, still 0.018 worse than unweighted, and `h12` is worse than the
  qualifying baseline (3.627 against 3.621).
- **The same folds.** The unweighted rows are identical to their rows in `model_tuning.csv`.
- **The front of the field is noise.** A few weighted variants get 1-3 more winners or podium
  places out of 140 races, but not in one direction. For example, the pairwise ranker with
  `h96` has 297 podium places instead of 296 but 75 winners instead of 77, and the ndcg ranker
  with `h96` has 78 winners instead of 75 but 287 podium places instead of 289. The rules choose
  on MAE for this reason.
- **The Linux runs disagree with each other.** In the first Linux run, on the unchanged code
  (160 configurations, [the platform](#the-platform-windows--linux)), the pairwise ranker with
  `h48` won its family: MAE 3.5311 against 3.5434 unweighted. In the final run, for a different
  grid winner, `h48` is worse by 0.018 (3.5334 against 3.5156). On Windows (2026-12-08) every
  half-life had made every family worse. A half-life that wins in one run and loses in the next is
  not evidence of recency.
- **Likely explanation.**
  - Weighting shrinks the effective training set (about 17 races at full weight with `h12`), and
    more variance hurts here, just as more capacity does (see the patterns under
    [Tuning result](../model.md#tuning-result)).
  - Recency is already in the features: form over the last 3 and 5 races, this season's
    championship and the qualifying of the race itself. What weighting changes is how features
    map to the result, and that relation looks stable across 2014–2021.
- **What it does not show.** The resets of 2022 and 2026 are in the holdout, so whether weighting
  helps right after a regulation change remains unknown.
- **No neighbourhood run.** It was only planned if a half-life clearly won, and 0.0012 for Ridge
  is not clear.

**Combined with the gap to pole (check, 2026-12-08, Windows).** At that time Ridge and the XGBoost
regression used `quali_pace`, so the stage tested the combination of gap and weighting for them.
For the final model of that time it was checked separately: the pairwise ranker with depth 2 and
50 trees, with the gap and each half-life, on the same 140 validation races. This was a one-off
script outside the package and outside the tuning CSVs; it changes nothing in the selection. ΔMAE
is the paired difference per race with that final model (`xgb_ranker_d2_n50_all`, SE in
brackets):

| Variant of `xgb_ranker_d2_n50` | MAE | ΔMAE (SE) | Podium places | Winners |
|---|---:|---:|---:|---:|
| `all` (the final model then) | **3.533** | – | 292 | 75 |
| `all_quali_pace` | 3.545 | +0.012 (0.016) | 293 | 76 |
| `h12_all_quali_pace` | 3.572 | +0.039 (0.028) | 283 | 76 |
| `h24_all_quali_pace` | 3.543 | +0.009 (0.021) | 294 | 77 |
| `h48_all_quali_pace` | 3.548 | +0.015 (0.016) | 287 | 80 |
| `h96_all_quali_pace` | 3.546 | +0.012 (0.015) | 290 | 77 |

Every combination has a slightly higher MAE than that final model, each within about one
standard error. The front of the field moves by a few races out of 140 and not in one direction
(`h48`: five more winners, five fewer podium places). The gap and the weighting each add little on
top of the qualifying position and the form features, and together they do not either.

## Comparison with the baselines: the tune of 2026-12-09

**Since the tune of 2026-12-09** all four configured models changed ([Tuning result](../model.md#tuning-result)).
The table compares each new model with the model configured before it, per race on the same races
(the previous rows are in `output/backtests/backtest_models.csv` of commit `2b34645`, the Linux
run of 2026-12-08). ΔMAE is new minus previous, with the standard error in brackets; negative is
better. The podium places and winners are counts over the period, previous → new.

| New model against the previous one | ΔMAE (SE) validation | ΔMAE (SE) holdout | ΔMAE (SE) all 255 | Podium places validation / holdout | Winners validation / holdout |
|---|---:|---:|---:|---:|---:|
| Pairwise ranker (final): `xgb_ranker_d2_n50_classified_all` against `xgb_ranker_d2_n50_all` | −0.039 (0.017) | +0.016 (0.017) | −0.014 (0.012) | 290 → 296 / 236 → 232 | 78 → 77 / 60 → 60 |
| Ridge: `ridge_a10_classified_h48_upto_championship` against `ridge_a100_upto_championship_quali_pace` | −0.008 (0.016) | +0.013 (0.013) | +0.001 (0.011) | 290 → 292 / 228 → 231 | 72 → 76 / 67 → 66 |
| Regression: `xgb_regressor_d2_n100_classified_upto_championship` against `xgb_regressor_d2_n100_all_quali_pace` | −0.021 (0.022) | +0.003 (0.020) | −0.010 (0.015) | 288 → 292 / 234 → 230 | 70 → 79 / 66 → 66 |
| ndcg ranker: `xgb_ranker_ndcg_d3_n100_classified_all` against `xgb_ranker_ndcg_d1_n300_all` | +0.005 (0.026) | −0.048 (0.027) | −0.019 (0.019) | 289 → 289 / 230 → 231 | 76 → 75 / 65 → 63 |

The validation gain of the classified final model does not carry over to the holdout: −0.039 on
the validation races (2.3 standard errors) and +0.016 on the holdout (about one). The same holds for
Ridge and the regression; only the ndcg ranker is better on the holdout (−0.048, 1.8 standard
errors), and it is not better on the validation races. This is the expected effect of a larger
search (320 instead of 160 configurations): the validation scores of the chosen models get more
optimistic ([Limitations](../model.md#limitations)). By the protocol the choice stays with the selection
rules and the holdout is only reported; switching back because of the holdout would make the
holdout part of the choice. The phase made the inputs correct (team lineage) and the tuning
reproducible on one platform, but brought no measurable gain in accuracy.

## More history (2010–2013)

The half-life stage showed that recent races do not need extra weight, which suggests that older
races still help. So the question: does adding the seasons 2010–2013 as training history improve
the models? 2010 is the first season with today's points system and without refuelling. Tested on
2026-12-09 and 2026-12-10, on the validation races only; the holdout was scored after the
decision.

**Design** (decided on 2026-12-09, before any result)

- **The same races are scored.** The data starts in 2010 and `backtest.min_train_races` is 97
  instead of 20. 2010–2013 have 19, 19, 20 and 19 races, so the first 97 races (2010 round 1
  through 2015 round 1) are training only, and the first scored race is 2015 round 2 as with the
  data from 2014: the same 140 validation races and 115 holdout races.
- **Identity check.** Neither baseline uses earlier seasons, so their per-race scores must be
  identical to those with the data from 2014. They were, for all 510 baseline rows (validation and
  holdout).
- **Adoption rule, fixed in advance.** Switch to the 2010 start only if the final model chosen by
  the selection rules after a re-tune on the 2010 data has a lower validation MAE than the current
  final model (`xgb_ranker_d2_n50_classified_all`, 2014 data) by more than one standard error of
  the paired per-race difference (ΔMAE + SE < 0). The holdout is only reported, after the decision.
- **Preview and always a re-tune.** A cheap preview came first: the four tuned models, trained
  with the 2010 history and paired per race against the same models with the 2014 history. It is a
  diagnostic, not a gate: the full re-tune on Linux always ran.
- **Team lineage.** `team_form` needed the renames of that era: `virgin` → `marussia` and
  `lotus_racing` → `caterham`. `renault` (2010–2011) was already mapped to `lotus_f1` (the same
  Enstone team); `hrt` and the 2010 `mercedes` have no predecessor. The entries stay in the code
  whatever the outcome: on the data from 2014 they change nothing (the feature table is
  identical). With the 2010 data team form continues over the renames of 2012: at 2011 round 19 →
  2012 round 1 `team_finish_mean_5` goes from 17.4 (`lotus_racing`) to 17.0 (`caterham`), from 20.2
  (`virgin`) to 20.3 (`marussia`) and from 14.5 (`renault`) to 14.0 (`lotus_f1`)
  ([experiment log](feature-experiments.md#more-history-20102013-2026-12-10)).

**Preview (post-race run 48416782024, 4 min).** The four tuned models of
[Tuning result](../model.md#tuning-result), validation races. ΔMAE is the paired difference per race, 2010
history minus 2014 history (SE in brackets):

| Model | MAE 2014 → 2010 | ΔMAE (SE) | Podium places | Winners |
|---|---|---:|---:|---:|
| `ridge_a10_classified_h48_upto_championship` | 3.5643 → 3.5681 | +0.0038 (0.0073) | 292 → 293 | 76 → 76 |
| `xgb_regressor_d2_n100_classified_upto_championship` | 3.5410 → 3.5394 | −0.0016 (0.0180) | 292 → 290 | 79 → 76 |
| `xgb_ranker_d2_n50_classified_all` (final) | 3.5156 → 3.5286 | +0.0129 (0.0175) | 296 → 293 | 77 → 75 |
| `xgb_ranker_ndcg_d3_n100_classified_all` | 3.5816 → 3.5871 | +0.0056 (0.0256) | 289 → 293 | 75 → 76 |

No gain for any of the four, all within one standard error. The Ridge feature backtest gives the
same picture ([experiment log](feature-experiments.md#more-history-20102013-2026-12-10)).

**Re-tune (Tuning workflow, run 48418056178).** The same grid of 320 configurations and the same
second stage, on the 2010 data. The tune step took 51 min 38 s against 29 min for the 2014 data:
the training rows summed over the 140 validation folds go from 258,762 to 511,602 (1.98×). The
selection rules pick, per family (validation MAE, podium places and winners out of 140 races; in
brackets the pick on the 2014 data of [Tuning result](../model.md#tuning-result)):

| Family | Chosen with the 2010 history | MAE | Podium places | Winners |
|---|---|---:|---:|---:|
| Ridge | `ridge_a100_classified_all` | 3.5625 (3.5643) | 290 (292) | 72 (76) |
| XGBoost regression | `xgb_regressor_d3_n50_classified_upto_championship_quali_pace` | 3.5290 (3.5410) | 294 (292) | 78 (79) |
| XGBoost ranker (pairwise) | `xgb_ranker_d3_n100_classified_upto_championship` | 3.5156 (3.5156) | 293 (296) | 77 (77) |
| XGBoost ranker (ndcg) | `xgb_ranker_ndcg_d3_n100_classified_h96_all_quali_pace` | 3.5597 (3.5816) | 295 (289) | 78 (75) |

By the podium rule the final model would be the ndcg ranker (295 places).

- **Most configurations improve.** 266 of the 320 configurations have a lower validation MAE with
  the 2010 history: Ridge 29 of 32, the regression 77 of 96, the pairwise ranker 74 of 96 and the
  ndcg ranker 86 of 96. The mean change is −0.012, −0.021, −0.019 and −0.023 positions; the best
  single gains are −0.03 to −0.09, mostly deeper trees and larger feature sets.
- **The best ones barely move.** The best configuration per family (after the half-life stage)
  improves by 0.002 (Ridge), 0.012 (regression), 0.000 (pairwise ranker) and 0.022 (ndcg ranker).
  More history lifts the weaker and the larger configurations, not the best.
- **Half-life stage on the 2010 data.** No weighting is best in three of the four families, and
  shorter half-lives are worse. Only the ndcg ranker picks one (`h96`: 3.5597 against 3.5649
  unweighted). So "more data, but recent races weigh more" was tested too and does not help. The
  half-lives span from effectively discarding the old seasons (`h12`) to weighing all races almost
  equally (`h96`).

**Decision (2026-12-10).** The candidate final model, the ndcg ranker, has a validation MAE of
3.5597 against 3.5156 for the current final model: ΔMAE +0.044. The rule says keep the 2014 start.
A standard error is not needed because the difference is positive, so the extra post-race run for
its per-race rows was skipped. `config/config.yaml` and the tuning CSVs stay as they are (data
from 2014, `min_train_races: 20`, the same configured models).

**Holdout, reported after the decision** (115 races, the four models of today, 2010 against 2014
history, paired per race; not used for any choice):

| Model | MAE 2014 → 2010 | ΔMAE (SE) | Podium places | Winners |
|---|---|---:|---:|---:|
| `ridge_a10_classified_h48_upto_championship` | 3.2511 → 3.2450 | −0.0061 (0.0030) | 231 → 231 | 66 → 66 |
| `xgb_regressor_d2_n100_classified_upto_championship` | 3.2702 → 3.2518 | −0.0185 (0.0148) | 230 → 232 | 66 → 63 |
| `xgb_ranker_d2_n50_classified_all` (final) | 3.2892 → 3.2840 | −0.0052 (0.0151) | 232 → 231 | 60 → 61 |
| `xgb_ranker_ndcg_d3_n100_classified_all` | 3.3359 → 3.3159 | −0.0200 (0.0234) | 231 → 231 | 63 → 68 |

All four have a slightly lower MAE with the 2010 history, within the noise except Ridge's tiny gain.

**Interpretation.**

- More rows help the configurations that overfit most, in line with the
  [patterns in the tuning](#patterns-in-the-tuning) (more capacity is worse on about 5,000 rows).
  The best configurations are small, and more rows hardly change their score.
- Weighting does not help, consistent with the [second stage](../model.md#second-stage-recency-weights):
  recency is already in the features (form, this season's championship, the qualifying itself),
  and the relation between features and result looks stable.
- The slightly lower holdout MAE is not a reason to switch: the rule was fixed on the validation
  races, and choosing on the holdout would make it a tuning set.

**Caveats.**

- The candidate is chosen on the same validation races it is compared on (winner's curse); the
  current final model was chosen the same way.
- The paired SE treats races as independent, but races of one season share an era, so it is
  somewhat optimistic. The bar of one SE is therefore a lenient definition of a clear gain.
- Part 2 of the item (2006–2009) is not pursued: it would need rescaled points, more lineage
  entries, and the qualifying of those years had Q3 on race fuel.

**Repeating it.** Set `data.start_season: 2010` and `backtest.min_train_races: 97` (recompute it
from the race counts if the start changes) and update the expected values of the committed
config in `tests/test_config.py`, then run `f1 fetch` and the Tuning workflow
([automation.md](../automation.md#tuning-on-linux-tuneyml)) on a branch. The two tuning CSVs of the
2010 re-tune are in commit `be25482` (kept in the history of `main` by the merge commit of this
change) and in the `tuning` artifact of run 48418056178, for as long as GitHub keeps it. The
validation rows of the same models in the tune run and in the post-race run are identical, also
on the 2010 data, so runs on a branch can be compared with the committed outputs of `main`.

**Data notes for 2010–2013** (all handled by the existing code):

- Drivers who failed to qualify (107% rule) are absent from the results: 2011 round 1 and 2012
  round 1 have 22 instead of 24 rows.
- 8 results in 2011–2012 have no qualifying entry; they get `start_quali_missing`.
- 9 rows have `position_text` `W` (did not start), mostly with a mechanical status; they count as
  retirements, like other non-starters.
- The fields have 24 cars in 2010–2012; finishing positions are not normalized.
- Circuits that were only raced in that era (Valencia, Yeongam, Buddh) add training rows only.
- Form windows count races, not time: a returning driver's form comes from their old races
  (Kubica in 2019 from 2010).
- 7 rows in 2010–2012 (and 2014 round 1, Bianchi, in the current data) have a status `+N Laps`
  with `position_text` `R`: `retirement_mask` counts them as finished, `classified_mask` as not
  classified. A small existing quirk, left as it is ([features.md](../features.md#limitations)).

## Winner versus pole sitter

The predicted winner of the qualifying baseline is the pole sitter. On the holdout the pole
sitter won 67 of the 115 races (58.3%). Per model, from the same walk-forward folds:

| Model | Winner correct | Picks the pole sitter | Only one of the two right: model / pole sitter | McNemar p |
|---|---:|---:|---:|---:|
| Ridge | 57.4% (66) | 64% (74 races) | 14 / 15 | 1.00 |
| XGBoost regression | 57.4% (66) | 77% (89 races)* | 9 / 10 | 1.00 |
| XGBoost ranker pairwise | 52.2% (60) | 80% (92 races)* | 5 / 12 | 0.14 |
| XGBoost ranker ndcg | 54.8% (63) | 84% (97 races)* | 4 / 8 | 0.39 |

"Picks the pole sitter" comes from a refit of every fold on Windows, because the CSV does not
store the predicted winner; the other columns come from `output/backtests/backtest_models.csv`
(Linux runner). \* For the XGBoost models the refit differs from the CSV, so these figures are
approximate: the refit has 67, 61 and 62 winners for the regression, the pairwise ranker and the
ndcg ranker, against 66, 60 and 63 in the CSV. Ridge is identical on both platforms (66 winners).

- **Where it goes wrong.** The loss lies entirely in the races where a model overrules the pole
  sitter and only one of the two is right: the pairwise ranker is right in 5 of those 17 races
  and the pole sitter in 12.
- **What ndcg does.** By the approximate count the ndcg ranker follows the pole sitter most often
  (84% against 80% for the pairwise ranker). Its winner percentage (54.8%) is higher than that of
  the pairwise ranker (52.2%), but not above the baseline (58.3%), and it has the smallest gain
  in MAE of the four ([Comparison](../model.md#comparison-with-the-baselines)).
- **Significance.** The McNemar test compares only the races in which model and pole sitter
  differ (an exact two-sided test on the races where only one of the two is right). None of the
  differences is significant, the smallest p-value being 0.14: there is no evidence that the
  models are worse at picking the winner, but also none that they are better.

## The last six races of 2026

The 2026 races of rounds 18–23 (United States, Mexico City, Brazil, Las Vegas, Qatar, Abu Dhabi)
are in the holdout. They were not used for the choice, which came from the validation races only,
but they were fetched before this configuration was chosen and the results of the earlier
configuration on them were known, so they are no longer an independent test of it. The next
independent test is the 2027 season.

| Round | Pole sitter | Winner | Ridge | Regression | Pairwise ranker | ndcg ranker |
|---|---|---|---|---|---|---|
| 18 United States | antonelli | antonelli | antonelli | antonelli | antonelli | antonelli |
| 19 Mexico City | hamilton | max_verstappen | max_verstappen | hamilton | hamilton | hamilton |
| 20 Brazil | norris | norris | antonelli | antonelli | antonelli | antonelli |
| 21 Las Vegas | antonelli | max_verstappen | max_verstappen | antonelli | antonelli | antonelli |
| 22 Qatar | russell | antonelli | antonelli | antonelli | antonelli | russell |
| 23 Abu Dhabi | hadjar | max_verstappen | antonelli | antonelli | antonelli | antonelli |

The picks come from a refit of the folds on Windows. For Ridge, the regression and the pairwise
ranker the winner hit of each of the six races equals the one in `output/backtests/backtest_models.csv`
(Linux runner); for the ndcg ranker it differs in round 20, where the CSV has a correct winner and the
refit picks antonelli.

- **MAE.** Averaged over these six races, from `backtest_models.csv`: qualifying baseline 3.30;
  Ridge 2.92, the regression 2.88, the pairwise ranker 2.91 and the ndcg ranker 3.03.
- **Winner.** The pole sitter won 2 of the 6 races; Ridge picked 4 correctly, the other three
  models 2 each (from the CSV).
- **Pre-race predictions.** Rounds 22 and 23 were also predicted before the race, by the previous
  final model `xgb_ranker_d2_n50_all`. The scores of those two predictions are in
  `output/prediction_history.json`: the MAE is 1.909 and 2.636, the same as that of the new final
  model in the backtest.
- **Reading it.** Six races are an anecdote, not evidence.

## Conclusions of the run of 2026-12-09

These were the "Conclusions" section of model.md, replaced there by the Summary.

1. **The models beat the starting order on the ordering, but modestly.** On the holdout all four
   models have a lower MAE than the qualifying baseline, and Spearman and top-10 overlap are
   higher. Per race, a model is better in about half of the races and worse in fewer (the ndcg
   ranker in 42% and 49%). Ridge's difference is clearly larger than two standard errors (−0.121,
   SE 0.045: 2.7), that of the regression just (2.0), that of the pairwise ranker is borderline
   (1.7) and that of the ndcg ranker is within the noise (0.6).
2. **For no model is the winner prediction better than "the pole sitter wins".** The pole sitter
   gets 67 of 115 races right, Ridge and the regression 66, the ndcg ranker 63 and the pairwise
   ranker 60. None of the differences is significant (smallest McNemar p-value 0.14).
3. **The final model is the best on the holdout in podium overlap, but not in MAE or winners.**
   - **Top 3:** it predicts the most podium places correctly of all models, which is what it was
     chosen on (on the validation races): 232 of the 345 on the holdout (2.017 per race). Ridge
     and the ndcg ranker get 231, the regression 230 and the qualifying order 221. The gain
     over the qualifying order (+0.096 per race, SE 0.046, from `backtest_models.csv`) is just
     over two standard errors; the lead over the other models, one place, is not.
   - **Order:** Ridge has a lower MAE (3.251 against 3.289) and also the best Spearman, while the
     ranker was better on the validation races. The MAE difference is 0.038 (SE 0.023): within the
     noise.
   - **Winner:** Ridge gets 66 winners right, the final model 60.
   - **Why the choice stays:** such reversals fit models that are nearly equivalent, between
     which the selection mostly picks up noise. Switching the final model now based on the
     holdout would take away the holdout's independence.
4. **Training on classified finishers did not carry over to the holdout.** It was chosen in every
   family on the validation races, and the final model gained 0.039 positions of MAE per race
   there; on the holdout it is 0.016 worse than the previously configured model, Ridge 0.013 and
   the regression 0.003, each at most about one standard error; only the ndcg ranker is better
   (0.048, SE 0.027).
   This is the optimism of a larger search ([Limitations](../model.md#limitations)), not proof that the
   label does not help: the direction on the validation races is consistent across most
   configurations ([Training on classified finishers](#training-on-classified-finishers)). The
   choice follows the rules and is not changed after the fact.
5. **What this means.** According to the roadmap, a model that slightly beats the starting grid
   is already a good result. This phase made the inputs correct (team lineage) and the tuning
   reproducible on one platform, and brought no measurable gain in accuracy. Anyone who later
   still picks a different model based on the holdout makes a decision influenced by the
   holdout, for example Ridge, which has the lowest MAE and the most winners. From then on, only
   new races (the 2027 season) are still an independent test.

These are historical backtest scores, not a guarantee for future races.

## Reproducing: durations, CPU load, GPU and checks

**Durations of the Tuning workflow.** Measured on the GitHub runner (4 vCPUs, 4 workers × 1
thread): the baseline run of 2026-12-09 (160 configurations plus the half-life stage) took 15 min
16 s in total, of which the tune step 14 min 43 s; the final run (320 plus 20 configurations)
took 29 min 47 s in total, of which the tune step 29 min 9 s. The durations of `f1 tune` on the
laptop for the grid of 320 configurations (about 18 min at `low` and about 14 min with
`--power high`) are estimates, twice the measurements for the grid of 160 below.

**CPU load and GPU.** XGBoost uses all CPU threads by default. With training sets this small (at
most about 5,000 rows) the overhead of many threads outweighs the gain. A measurement on
2026-12-08 on a laptop (Intel i9-13900H with 20 threads, NVIDIA RTX 2050) timed one fold with
3,267 training rows, as the average of 5 runs:

| Configuration | 20 threads (default) | 4 threads | 1 thread | GPU (`device="cuda"`) |
|---|---:|---:|---:|---:|
| `xgb_ranker_d2_n50_all` | 159 ms | 155 ms | 203 ms | 192 ms |
| `xgb_regressor_d2_n100_all` | 211 ms | 93 ms | 135 ms | 252 ms |
| `xgb_ranker_ndcg_d1_n300_all` | 527 ms | 418 ms | 835 ms | 641 ms |
| `xgb_ranker_d4_n300_all` | 1048 ms | 584 ms | 1132 ms | 1065 ms |

- The thread count does not change the predictions: 1, 4 and 20 threads gave the same ranks, as
  expected without `subsample`.
- The GPU is not faster for data this small, and for three of the four configurations it gives
  a different order than the CPU. GitHub Actions has no GPU either, so the automation could not
  reproduce a GPU run. The project therefore does not use the GPU. Ridge (scikit-learn) and the
  feature building run on the CPU anyway.

**Thread cap and parallel tuning (2026-12-09).** Since then every command trains XGBoost with
4 threads, and `f1 tune` scores several configurations at the same time in worker processes.
Measurements on the same laptop:

- Timings are only comparable on an otherwise idle machine. With a game running the same backtest
  took 89-115 s instead of about 60 s, and 4 threads looked 15-30% slower than 20.
- The full walk-forward backtest of the three chosen XGBoost models (all seasons) took 57.8 and
  67.1 s at 20 threads against 64.4 and 57.4 s at 4 threads: no difference beyond the noise
  between runs, with identical results. The single-fold gain above did not repeat over a whole
  backtest. The cap of 4 threads therefore costs no time and leaves the rest of the machine free;
  on the GitHub runner (4 cores) it changes nothing.
- Before and after the cap, `run_model_backtest`, `train_final_model` and a retrospective
  prediction gave byte-identical CSVs, metadata and prediction JSON on the real data.
- Parallel tuning, timed on 28 configurations (per XGBoost family depth 1-4 with 50 or 300 trees on
  feature set `all`, plus 4 Ridge alphas) on the 60 late validation folds (`min_train_races=100`),
  each setting as a separate run:

| Workers × threads | Time | Compared with sequential |
|---|---:|---:|
| 1 × 20 (sequential, as before) | 173.0 s | 1.0× |
| 4 × 1 (`--power low`) | 52.6 s | 3.3× |
| 4 × 3 | 54.7 s | 3.2× |
| 6 × 2 | 80.7 s, 44.5 s | 2.1-3.9× |
| 8 × 1 (`--power high`) | 38.4 s, 38.2 s, 38.9 s | 4.5× |
| 12 × 1 | 35.6 s, 45.6 s, 36.5 s | 4.7× (median) |
| 16 × 1 | 53.6 s | 3.2× |

- All settings wrote byte-identical summaries. More threads per worker hardly help (4 × 3 is no
  faster than 4 × 1), and beyond the 14 physical cores (6 performance and 8 efficiency cores)
  extra workers slow the run down. 8 × 1 is within 5% of 12 × 1 and much more stable, so with
  fewer threads it is the `high` preset; `low` (4 × 1) leaves most of the machine free.
- `f1 tune --half-life-only` at `low` took 61 s (20 configurations, including about 20 s to start
  the workers) and reproduced `output/backtests/model_tuning_half_life.csv` byte for byte. A run
  killed after 8 configurations and continued with `--resume` reused those 8 and gave the same
  file again.
- The earlier durations (about 1 h 56 for the grid and 15 min for the half-life stage) come from
  sequential runs. With the speed-up of `low` in the table (3.3×), the 61 s above means about
  3-4 min sequentially instead of the 15 min measured then, so part of that time was probably
  other load on the laptop.
- A full `f1 tune --power high` took 6 min 44 s: 5 min 29 s for the 160 configurations of the
  grid, about 1 min for the half-life stage (its 4 unweighted winners were reused from the grid's
  checkpoints) and the rest for loading the data and starting the workers. It reproduced
  `model_tuning.csv` and `model_tuning_half_life.csv` byte for byte, and the configuration still
  follows the selection rules. With the ratio of `low` to `high` in the table (about 1.4×), `low`
  would take about 9 min (not measured).

Checks performed at the time, on the 2026-11-24 run (Windows). This is a historical record: the
checks were not repeated for every later run. Since the tuning and the model rows both come from
the Linux runner, the second check holds again for the XGBoost models: the validation rows of
`output/model_comparison.json` equal their rows in `model_tuning_half_life.csv` (run of
2026-12-09, see [Tuning result](../model.md#tuning-result)).

- the baseline rows in `backtest_models.csv` are identical to `backtest_baselines.csv`;
- the validation scores of the chosen models are identical to their row in `model_tuning.csv`;
- after fetching rounds 18–21 of 2026, rounds 1–17 and all validation scores are unchanged;
- the saved model gives the same predictions after reloading.

The winner analysis above (the share that picks the pole sitter, and the picks in the last six
races) comes from a separate analysis on the same folds: a refit of every fold on Windows, which is
not included as a function in the package. For the earlier configuration (2026-12-08) it
reproduced `winner_hit` in `backtest_models.csv` for Ridge and the baselines in all 255 races and
for the XGBoost models in all but 20 of the 765 model-races (Windows against Linux). For the
configuration of 2026-12-09 the holdout totals differ by at most one winner per model (67, 61 and
62 against 66, 60 and 63 for the regression, the pairwise ranker and the ndcg ranker), and the
ndcg ranker differs in round 20 of 2026; the per-race comparison was not repeated for all 765
model-races.
