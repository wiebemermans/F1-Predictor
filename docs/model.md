# The model

This page describes the models that predict the race result after qualifying and before the
race: which variants there are, how the hyperparameters and the final model were chosen, how
they score against the baselines, and how to read the interpretation. The features are in
[features.md](features.md), the backtest and metric rules in [evaluation.md](evaluation.md).

## Summary

The scores of the models against the baselines are in one place, in
[Comparison with the baselines](#comparison-with-the-baselines). Below is what follows from
them, in words. The figures are those of the final state of the 2026 season (run of 2026-12-09,
Linux).

- Four models were tuned on the validation races of 2015–2021 and then scored on a holdout of 2022
  and later: Ridge, XGBoost regression, an XGBoost ranker with `rank:pairwise` and an XGBoost
  ranker with `rank:ndcg`. Since 2026-12-09 the tuning, the backtests and the automation all run
  on Linux ([the platform](#the-platform-windows--linux)).
- **Final model.** The final model is the chosen model with the best average top-3 prediction
  (podium overlap) on the validation races of the tuning run: the pairwise ranker
  `xgb_ranker_d2_n50_classified_all`, with 296 of the 420 podium places against 292 for Ridge and
  the regression and 289 for the ndcg ranker. These are the settings of the previous final model,
  now trained on classified finishers only.
- **Top 3.** On the holdout the final model still predicts the most podium places correctly of
  all models, by one: 232 of the 345 (2.02 per race), against 231 for Ridge and the ndcg ranker,
  230 for the regression and 221 (1.92 per race) for the qualifying order.
- **Order.** All four models have a lower MAE than the qualifying baseline on the holdout, but
  modestly: Ridge by 0.121 positions (SE 0.045), the regression by 0.102 (0.051), the final model
  by 0.083 (0.048) and the ndcg ranker by 0.036 (0.059, within the noise).
- **Winner.** No model predicts the winner correctly more often than the rule "the pole sitter
  wins" (67 of 115 races): Ridge and the regression get 66, the ndcg ranker 63 and the pairwise
  ranker 60.
- **Classified finishers.** Training on classified finishers only (`label: classified`) was
  chosen in all four families, and the final model gained 0.039 positions of MAE per race on the
  validation races. On the holdout it did not carry over to the final model: +0.016 (SE 0.017)
  against the previously configured model, with Ridge +0.013 and the regression +0.003; only the
  ndcg ranker is better (−0.048, SE 0.027). This is what a larger search (320 instead of 160
  configurations) is expected to do to validation scores ([Limitations](#limitations)).
- **More history.** Adding the seasons 2010–2013 as training history gave no clear validation
  gain: the re-tuned final model had a 0.044 higher MAE (3.5597 against 3.5156), so the data
  keeps starting in 2014 ([More history](#more-history-20102013)).
- **ndcg.** The ndcg ranker has the smallest gain in MAE and, by an approximate count, picks the
  pole sitter most often ([Winner versus pole sitter](#winner-versus-pole-sitter)).
- **Simplicity wins.** The best tree models are small (depth 2–3, 50–100 trees), and the models
  lie so close together that the choice between them is largely noise.
- **Odds.** Since 2026-12-10 a prediction can also carry each driver's chance of a win, a podium
  and the top 10, from a Monte Carlo simulation of the final model's scores
  ([Odds](#odds-monte-carlo)). On the holdout they have a lower mean Brier score than a lookup on
  the qualifying position (0.0805 against 0.0861, Δ −0.0057 with SE 0.0014), are well calibrated
  in the middle, and are under-confident for the strongest favourites. The odds do not change the
  predicted order or the predicted winner.

## Model variants

| Model | Class | Label | Ordering | Missing values |
|---|---|---|---|---|
| Ridge | `RidgeFeaturePredictor` ([linear.py](../src/f1_predictor/models/linear.py)) | `finish_position` | lower predicted finish = better rank | median of the training fold, then standardization |
| XGBoost regression | `XGBRegressorPredictor` ([boosting.py](../src/f1_predictor/models/boosting.py)) | `finish_position` (`reg:squarederror`) | lower predicted finish = better rank | not imputed; XGBoost learns the direction for NaN per split |
| XGBoost ranker (pairwise) | `XGBRankerPredictor` ([boosting.py](../src/f1_predictor/models/boosting.py)) | per race: number of entrants − `finish_position` (`rank:pairwise`) | higher score = better rank | same |
| XGBoost ranker (ndcg) | `XGBNDCGRankerPredictor` ([boosting.py](../src/f1_predictor/models/boosting.py)) | same (`rank:ndcg`) | higher score = better rank | same |

- **Interface.** All models follow the `RacePredictor` protocol: `fit(train)` on only earlier
  races (`run_backtest` guards that) and `predict(race)` gives each row a unique rank 1..n with
  the same index. `predict` reads only the feature columns; a test checks that the race's result
  columns have no influence.
- **Score.** Every family also has `score(race)`, a `pd.Series` with the index of `race` where
  higher is better: the raw XGBoost score for both rankers, minus the predicted finish for the
  regression and Ridge. Only the order and the differences between drivers mean something. It
  feeds the odds ([Odds](#odds-monte-carlo)); `predict` is unchanged and ranking by `score`
  (descending, ties by `driver_id`) gives the same order. The baselines have no `score`.
- **Tie-break.** Equal predictions are sorted alphabetically on `driver_id`, as with the
  baselines.
- **Rankers.** Each race is one group (`qid`). The label gives the winner the highest number and
  the last place 0, so the model learns only the order within a race. XGBoost compares all pairs
  within a race (default `lambdarank_pair_method = "topk"` with an unlimited number of pairs).
  In `fit` the training rows are sorted per race and within it on `driver_id`, so the input
  order does not affect the model.
- **Pairwise or ndcg.** `rank:pairwise` weights every misordered pair equally, also at the back
  of the field. `rank:ndcg` weights pairs by their effect on NDCG with an exponential gain
  (2^label − 1): the winner counts about twice as much as P2, and the back of the field hardly
  at all. This variant was added to investigate the winner problem from the
  [experiment log](features.md#experiment-log).
- **Labels.** By default the official classification is also used for retirements, as in the
  metrics. The optional hyperparameter `label: classified` trains on classified finishers only
  ([Hyperparameters](#hyperparameters)).
- **Feature sets** (`FEATURE_SETS` in [train.py](../src/f1_predictor/models/train.py)):

  | Feature set | Groups | Features |
  |---|---|---:|
  | `all` | the six groups of the first tuning runs: `starting_position` through `teammate` | 17 |
  | `upto_championship` | the groups that improved the Ridge backtest in the [experiment log](features.md#experiment-log): `starting_position`, `driver_form`, `team_form`, `championship` | 13 |
  | `all_quali_pace` | `all` plus `quali_pace` (the gap to pole) | 18 |
  | `upto_championship_quali_pace` | `upto_championship` plus `quali_pace` | 14 |

  `all` keeps its meaning of six groups, also now that a seventh exists, so that a model name
  such as `xgb_ranker_d2_n50_all` means the same in earlier predictions and the history.

A model is described by a `ModelSpec` (family, feature set and parameters) in
[train.py](../src/f1_predictor/models/train.py). It supplies a fresh predictor in each fold.

## Hyperparameters

Fixed settings for all XGBoost models (`DEFAULT_XGB_PARAMS`):

| Parameter | Value | Why |
|---|---|---|
| `learning_rate` | 0.05 | small step size against overfitting |
| `colsample_bytree` | 0.8 | each tree sees 80% of the features |
| `tree_method` | `hist` | default in XGBoost, fast |
| `random_state` | 0 | reproducible |

`max_depth` and `n_estimators` are tuned. Deliberately there is no `subsample` (row sampling).
Measured on the feature table, `subsample = 0.8` gives up to 2.9 positions difference in
predicted finish between runs with 1, 3 and 20 threads. The same code would therefore give
different predictions on another machine (or in GitHub Actions). Column sampling and full rows
give exactly the same outcome at every thread count; this was re-measured for all three
XGBoost targets.

The thread count is therefore a machine setting, not a hyperparameter. The predictors take it as
the runtime argument `threads` (4 by default, `DEFAULT_XGB_THREADS`); it is not part of `params`,
so model names, model metadata and the prediction JSON do not depend on it, and `n_jobs` is
rejected as a model parameter. `f1 tune` sets the threads per worker ([Reproducing](#reproducing)).

**Recency weights (`half_life`).** Every family accepts an optional hyperparameter `half_life`,
in races. The training races then get the weight `0.5 ** (age / half_life)`, where the age is the
number of races before the latest training race, so a race `half_life` races earlier counts half
as much. The weights are normalized to mean 1 (`recency_weights` in
[common.py](../src/f1_predictor/models/common.py)), so `alpha` keeps its scale compared with an
unweighted model. They use only the order of the training races, so nothing leaks from later
races, and a live prediction still equals the backtest fold of that race.

- **Ridge:** weights only the Ridge fit; the median imputer and the scaler stay unweighted.
- **XGBoost regression:** one weight per row.
- **Both rankers:** one weight per race (query group).
- **Names and output.** `half_life` is abbreviated to `h` and always comes last among the
  parameters (after `classified`, below): `xgb_ranker_d2_n50_h24_all`. It is not passed to XGBoost, but it is in the `params`
  of the model metadata and of the prediction JSON, for weighted models only. Unweighted models
  have the same names and output as before, so the JSON needs no `schema_version` bump.
- **Tuned, hardly used.** In the second stage of the Linux tune (2026-12-09) only Ridge chose a
  half-life (48 races), for a validation MAE gain of 0.001; the other families stay unweighted:
  see [the second stage](#second-stage-recency-weights).

**Training on classified finishers (`label: classified`).** Every family accepts an optional
hyperparameter `label`, whose only value is `classified`. Retirements, non-starters and
disqualifications are about 15% of the rows, and their official position (a front-row starter who
retired is labelled about 18) teaches the model a back-of-field position that says nothing about
pace. With `label: classified` the model trains only on the classified finishers, with their rank
within the race, renumbered 1..k, as the target. Classified uses the same definition as the
[position score](evaluation.md#position-score): a numeric `position_text` and a status other than
disqualified or excluded (`classified_mask` and `training_rows` in
[common.py](../src/f1_predictor/models/common.py)). The rankers build their label from that rank
as before.

- **Prediction and evaluation are unchanged.** Every driver in the race is still ranked, including
  those who will retire, and the MAE still counts retirements at their official position. Only
  the training rows and their target differ, and they come from earlier races, so nothing leaks.
- **Names and output.** The value is its own name segment after the other parameters and before
  `h`: `xgb_ranker_d2_n50_classified_h24_all`, `ridge_a10_classified_all`. It is in the `params`
  of the model metadata and the prediction JSON for models that use it. Models without the
  parameter keep their names and output, so the JSON needs no `schema_version` bump.
- **Metadata.** The field with the number of training rows in the model metadata still counts all
  rows of the training races, not the classified rows the model actually fits on.

## Tuning and evaluation protocol

All scores come from the same walk-forward backtest as the baselines and the features: each
test race is predicted by a model trained on all earlier races, with `min_train_races = 20`.

- **Validation:** the test races from 2015 (round 2) through 2021, 140 races. On these,
  hyperparameters, feature set and final model are chosen (`run_model_tuning`). The backtest
  gets only the seasons up to and including 2021. That gives exactly the same folds as on all
  data, because features use only earlier races; this was also recalculated as a check.
- **Holdout:** the test races from 2022 through round 23 of 2026, 115 races, starting with the
  2022 regulation change. The holdout was only scored after the choice was fixed.
- **Why.** Whoever picks the best of 320 configurations on the same races they report on gets an
  overly rosy score. The validation scores of the chosen models are therefore optimistic; the
  holdout is the honest number.

**Grid** (`tuning_candidates` in
[model_selection.py](../src/f1_predictor/evaluation/model_selection.py)), each with all four feature
sets and each with and without `label: classified`, 320 configurations in total (the 160 earlier
ones, each also scored with the classified label):

| Family | Parameters | Configurations |
|---|---|---:|
| Ridge | `alpha` ∈ {0.1, 1, 10, 100} | 32 |
| XGBoost regression | `max_depth` ∈ {1, 2, 3, 4} × `n_estimators` ∈ {50, 100, 300} | 96 |
| XGBoost ranker (pairwise) | same | 96 |
| XGBoost ranker (ndcg) | same | 96 |

**How the grid came to be this way**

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
   ([experiment log](features.md#gap-to-pole-quali_pace-2026-12-08)). The whole grid of 160
   configurations was run again (on Windows, like the earlier runs), in 1 h 56 min. The 80
   existing configurations gave exactly the same scores.
5. The optional hyperparameter `label: classified` ([Hyperparameters](#hyperparameters)) doubled
   the grid to 320 configurations: each of the 160 earlier ones is now scored without and with it.
   Both this grid and a Linux run of the 160 earlier configurations on the unchanged code were
   run in the Tuning workflow on Linux ([the platform](#the-platform-windows--linux)). The scores
   of the 320 are in [Tuning result](#tuning-result).

**Selection rules**, both on the validation races only:

1. **Hyperparameters** (`select_tuned_models`): per family, the configuration with the lowest
   average MAE. On a tie, the simplest: fewer features, then shallower trees, fewer trees and
   stronger regularization, then the official finish position before `label: classified`, and
   without recency weights before a longer half-life. This rule was
   fixed before the holdout was examined, also for the ndcg ranker. Choosing on the share of
   correct winners over 140 races would mostly select noise: one race is 0.7 percentage points. MAE looks at the whole field and is more stable.
2. **Final model** (`select_final_model`): of the four chosen configurations, the one with the
   highest average podium overlap (the best top-3 prediction). On a tie, the highest share of
   correct winners decides, then the lowest MAE.

A tuning summary from an older grid (one that lacks configurations of the current grid) is
rejected with an error that says to rerun `f1 tune`.

**About rule 2.** It was first "the family with the lowest validation MAE". On 2026-11-24 it was
replaced by the podium rule, because the top 3 is the most important goal of the prediction.

- The change came after the holdout had been examined, but the rule uses only validation races.
- The old and the new rule give the same final model.
- The podium overlap is also noisy over 140 races: between the four chosen models it differs by
  at most 8 podium places (7 in the tune of 2026-12-09). In the run of 2026-11-24 Ridge and the
  pairwise ranker ended exactly equal.

## Second stage: recency weights

The grid above has no `half_life`. Since 2026-12-08 `f1 tune` follows it with a second stage
(`run_half_life_tuning`) that scores the winner of every family from the grid unweighted and with
each `half_life` ∈ {12, 24, 48, 96} (`HALF_LIVES`): 4 families × 5 = 20 configurations plus the
baselines, on the same 140 validation races. It writes `output/backtests/model_tuning_half_life.csv`
in the same columns as `model_tuning.csv`.

- **Selection.** The same rules, applied to the rows of this stage only: per family the lowest
  average MAE among the winner and its four variants, and the final model by the podium rule.
  On a tie the simplest wins: no weights first, then the longer half-life.
- **Why a stage and not the grid × half-lives.** The full grid with four extra values would be
  1,600 configurations (320 × 5) against 20 for the stage. Searching that much more on the same
  140 races would also mostly fit noise (step 2 under "How the grid came to be this way").
- **Possible follow-up.** If a half-life clearly wins, a neighbourhood run is possible: the
  half-lives combined with nearby depth, number of trees and `alpha`.
**Result (2026-12-09, Linux).** Only Ridge picks a half-life: `h48`, with a validation MAE of
3.5643 against 3.5655 unweighted. The other three families keep their unweighted winner, so
`config/config.yaml` has `half_life: 48` for Ridge only. Validation MAE per family, from
`output/backtests/model_tuning_half_life.csv` (the grid winners of
[Tuning result](#tuning-result)):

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
    [Tuning result](#tuning-result)).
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

## Tuning result

The full summary per configuration is in `output/backtests/model_tuning.csv`, the second stage in
`output/backtests/model_tuning_half_life.csv`. The table shows the final Linux tune of 2026-12-09
(Tuning workflow, run 48378681846: 320 configurations plus the 20 of the second stage, 140
validation races).

| Family | Chosen | Validation MAE | ΔMAE (SE) vs. qualifying | Podium overlap | Winner correct |
|---|---|---:|---:|---:|---:|
| Baseline qualifying position | – | 3.621 | – | 2.100 | 53.6% |
| Ridge | `ridge_a10_classified_h48_upto_championship` | 3.564 | −0.057 (0.039) | 2.086 | 54.3% |
| XGBoost regression | `xgb_regressor_d2_n100_classified_upto_championship` | 3.541 | −0.080 (0.041) | 2.086 | **56.4%** |
| XGBoost ranker (pairwise) | `xgb_ranker_d2_n50_classified_all` | 3.516 | −0.106 (0.039) | **2.114** | 55.0% |
| XGBoost ranker (ndcg) | `xgb_ranker_ndcg_d3_n100_classified_all` | 3.582 | −0.040 (0.043) | 2.064 | 53.6% |

Final model: **`xgb_ranker_d2_n50_classified_all`**. It has the highest podium overlap: 296 of the
420 podium places correct, against 292 for Ridge and the regression and 289 for the ndcg ranker.
It is the only chosen model above the qualifying order itself on the validation races (294 podium
places). It has the settings of the previous final model (`xgb_ranker_d2_n50_all`: depth 2, 50
trees, feature set `all`), trained on classified finishers only. No configured model uses the gap
to pole (`quali_pace`) any more: all four chosen configurations use the classified label, and
with that label the best configuration with the gap has a higher MAE than the best one without
it in 7 of the 8 comparisons (family × base feature set;
[Patterns in the tuning](#patterns-in-the-tuning)).

The choice is in the `model` section of [config.yaml](../config/config.yaml): `tuned` per family
and `final` for the final model. The test `test_configured_models_follow_from_the_selection_rules`
applies the rules to `output/backtests/model_tuning.csv` and checks that the configuration follows
from them. Both the test and `f1 tune` use `select_configured_models`, which also applies the
rules to the [second stage](#second-stage-recency-weights)
(`output/backtests/model_tuning_half_life.csv`) once that file exists, and rejects a stage that
was not run on the current winners of the grid. Tuning and backtests now run on the same platform:
the validation rows of `output/model_comparison.json` equal the rows of
`model_tuning_half_life.csv`.

### The platform (Windows → Linux)

The tuning moved to Linux with the manual Tuning workflow
([automation.md](automation.md#tuning-on-linux-tuneyml)). Its first run (2026-12-09, run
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
  ([second stage](#second-stage-recency-weights)).
- **By the rules** the final model would have stayed the pairwise ranker (290 podium places, 77
  winners; Ridge also 290, with 72 winners). This configuration was not committed to
  `config/config.yaml`: the final tune followed directly.

### Training on classified finishers

`label: classified` ([Hyperparameters](#hyperparameters)) doubled the grid. The best configuration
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
  whether it carried over: [Comparison with the baselines](#comparison-with-the-baselines).

### Team lineage

The `team_form` group now follows a team through renames, which changed 100 of the 5,611 rows and
moved the Ridge feature backtest by at most 0.005 MAE, within the noise
([experiment log](features.md#team-lineage-team_form-2026-12-09)). On the same configurations
with the official label, the Linux baseline run and the final run differ only by this change: the
pairwise ranker `xgb_ranker_d2_n50_all_quali_pace` went from 3.5434 to 3.5403 and Ridge
`ridge_a100_upto_championship_quali_pace` from 3.5723 to 3.5695. That is small.

### Earlier tuning runs

- **2026-11-24 (Windows).** Ridge `ridge_a10_upto_championship`, the regression
  `xgb_regressor_d2_n100_all` and the pairwise ranker `xgb_ranker_d2_n50_all`, which became the
  final model (Ridge had the same 292 podium places and the ranker won the tie on correct winners,
  75 against 69).
- **2026-12-08 (Windows).** The two feature sets with the gap to pole were added (160
  configurations). Ridge chose `ridge_a100_upto_championship_quali_pace` (MAE 3.572) and the
  regression `xgb_regressor_d2_n100_all_quali_pace` (3.547); both rankers kept their feature set
  (`xgb_ranker_d2_n50_all`, 3.533 and `xgb_ranker_ndcg_d1_n300_all`, 3.577), so the final model and
  every live prediction stayed the same. The gap to pole itself is in the
  [experiment log](features.md#gap-to-pole-quali_pace-2026-12-08).

### Patterns in the tuning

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
  ([experiment log](features.md#more-history-20102013-2026-12-10)).

**Preview (post-race run 48416782024, 4 min).** The four tuned models of
[Tuning result](#tuning-result), validation races. ΔMAE is the paired difference per race, 2010
history minus 2014 history (SE in brackets):

| Model | MAE 2014 → 2010 | ΔMAE (SE) | Podium places | Winners |
|---|---|---:|---:|---:|
| `ridge_a10_classified_h48_upto_championship` | 3.5643 → 3.5681 | +0.0038 (0.0073) | 292 → 293 | 76 → 76 |
| `xgb_regressor_d2_n100_classified_upto_championship` | 3.5410 → 3.5394 | −0.0016 (0.0180) | 292 → 290 | 79 → 76 |
| `xgb_ranker_d2_n50_classified_all` (final) | 3.5156 → 3.5286 | +0.0129 (0.0175) | 296 → 293 | 77 → 75 |
| `xgb_ranker_ndcg_d3_n100_classified_all` | 3.5816 → 3.5871 | +0.0056 (0.0256) | 289 → 293 | 75 → 76 |

No gain for any of the four, all within one standard error. The Ridge feature backtest gives the
same picture ([experiment log](features.md#more-history-20102013-2026-12-10)).

**Re-tune (Tuning workflow, run 48418056178).** The same grid of 320 configurations and the same
second stage, on the 2010 data. The tune step took 51 min 38 s against 29 min for the 2014 data:
the training rows summed over the 140 validation folds go from 258,762 to 511,602 (1.98×). The
selection rules pick, per family (validation MAE, podium places and winners out of 140 races; in
brackets the pick on the 2014 data of [Tuning result](#tuning-result)):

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
- Weighting does not help, consistent with the [second stage](#second-stage-recency-weights):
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
([automation.md](automation.md#tuning-on-linux-tuneyml)) on a branch. The two tuning CSVs of the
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
  classified. A small existing quirk, left as it is ([features.md](features.md#limitations)).

## Comparison with the baselines

Here are the scores of the models against the baselines; the other documents link here instead
of repeating the figures. The tables show the final state of the 2026 season: the run of
2026-12-09 (`post-race.yml`, started by hand on the branch of this re-tune), on data from 2014
through round 23 of 2026 (Abu Dhabi): 275 races, of which 255 test races and 115 on the holdout.
The source is `output/model_comparison.json` (with the same figures in
`output/backtests/model_comparison.csv`). `post-race.yml` updates those files after every race
([automation.md](automation.md)), so after the next race they are ahead of the tables below. The
model rows come from the Linux runner of that workflow, and the tuning behind the model choice ran
on Linux as well. A local run on Windows can differ slightly for the XGBoost models (see "Linux
and Windows differ for XGBoost" in [automation.md](automation.md#when-a-commit-happens)).

**Since the tune of 2026-12-09** all four configured models changed ([Tuning result](#tuning-result)).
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
optimistic ([Limitations](#limitations)). By the protocol the choice stays with the selection
rules and the holdout is only reported; switching back because of the holdout would make the
holdout part of the choice. The phase made the inputs correct (team lineage) and the tuning
reproducible on one platform, but brought no measurable gain in accuracy.

All models and baselines come from one `run_model_backtest` call, so they run on exactly the
same races; the baseline scores are the same as in `output/backtests/backtest_baselines.csv`.
ΔMAE is the average difference per race with the qualifying baseline (paired), with the standard
error in brackets; negative is better. "Better/worse" is the share of races with a lower or
higher MAE than the qualifying baseline. The position score (0–100, higher is better) counts
only classified drivers; see [evaluation.md](evaluation.md#position-score).

**Holdout 2022–2026 (115 races): the fair comparison**

| Model | MAE | Spearman | Winner correct | Podium overlap | Top-10 overlap | Position score | ΔMAE (SE) | Better/worse |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Baseline qualifying position | 3.372 | 0.658 | 58.3% | 1.922 | 7.800 | 58.6 | – | – |
| Baseline championship points | 3.945 | 0.577 | 44.3% | 1.635 | 7.478 | 49.9 | +0.573 (0.103) | 27% / 69% |
| Ridge | 3.251 | 0.682 | 57.4% | 2.009 | 7.922 | 62.0 | −0.121 (0.045) | 52% / 38% |
| XGBoost regression | 3.270 | 0.678 | 57.4% | 2.000 | 7.922 | 62.3 | −0.102 (0.051) | 49% / 41% |
| XGBoost ranker pairwise (final model) | 3.289 | 0.676 | 52.2% | 2.017 | 7.904 | 61.7 | −0.083 (0.048) | 48% / 42% |
| XGBoost ranker ndcg | 3.336 | 0.667 | 54.8% | 2.009 | 7.878 | 60.6 | −0.036 (0.059) | 42% / 49% |

For comparison with the score block in the README: on the holdout the final model averages 61.7
points and the qualifying order 58.6. A single race can deviate strongly from that; only over a
season does the average say something.

Paired against Ridge on the holdout:

| Model | ΔMAE (SE) vs. Ridge |
|---|---:|
| XGBoost regression | +0.019 (0.023) |
| pairwise ranker | +0.038 (0.023) |
| ndcg ranker | +0.085 (0.034) |

**All 255 test races (2015–2026), comparable with the baseline and feature backtests**

| Model | MAE | Spearman | Winner correct | Podium overlap | Top-10 overlap | Position score | ΔMAE (SE) | Better/worse |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Baseline qualifying position | 3.509 | 0.638 | 55.7% | 2.020 | 7.655 | 59.8 | – | – |
| Baseline championship points | 3.994 | 0.564 | 41.2% | 1.761 | 7.278 | 51.4 | +0.486 (0.067) | 31% / 65% |
| Ridge | 3.423 | 0.658 | 55.7% | 2.051 | 7.784 | 62.5 | −0.086 (0.030) | 51% / 40% |
| XGBoost regression | 3.419 | 0.657 | 56.9% | 2.047 | 7.812 | 62.9 | −0.090 (0.032) | 51% / 40% |
| XGBoost ranker pairwise (final model) | 3.414 | 0.659 | 53.7% | 2.071 | 7.788 | 62.9 | −0.095 (0.030) | 49% / 40% |
| XGBoost ranker ndcg | 3.471 | 0.649 | 54.1% | 2.039 | 7.773 | 61.3 | −0.038 (0.036) | 47% / 45% |

The validation period separately is in `output/backtests/model_comparison.csv`
(`period = validation`). `output/backtests/model_tuning.csv` has a `position_score` column since
the run of 2026-12-08; the selection rules do not use it.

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
  in MAE of the four ([Comparison](#comparison-with-the-baselines)).
- **Significance.** The McNemar test compares only the races in which model and pole sitter
  differ (an exact two-sided test on the races where only one of the two is right). None of the
  differences is significant, the smallest p-value being 0.14: there is no evidence that the
  models are worse at picking the winner, but also none that they are better.

## Odds (Monte Carlo)

Besides the predicted order, a prediction can say how likely each result is: the chance that a
driver wins, finishes on the podium and finishes in the top 10. The odds come from simulating the
race 20,000 times from the scores of the final model. They are optional: without an `odds`
section in `config/config.yaml` nothing changes ([usage.md](usage.md#configuration-configconfigyaml)). The
metrics are defined in [evaluation.md](evaluation.md#odds-metrics).

**How to read them.** A win chance of 35% means: if this exact situation were repeated many times,
this driver would win about 35 of 100 times. Per race the win chances add up to 100%, the podium
chances to 300% and the top-10 chances to 10 places (`min(10, n)` with fewer than 10 drivers);
this holds exactly. Per driver win ≤ podium ≤ top 10, because all three come from the same
simulations. A driver can also not be classified (`not_classified_probability` in the JSON, the
same for every driver).

### Method

Per race, `race_odds` in [odds.py](../src/f1_predictor/models/odds.py) does this:

1. The model that predicts the race (trained on all earlier races) gives each driver a score
   `s` (`score(race)`).
2. Each driver is *not classified* with probability `p`: a retirement, non-starter or
   disqualification (`classified_mask` false). `p` is the share of such drivers in the 40 races
   before this race, the same for every driver (`retirement: recent`), or 0 (`retirement: none`).
3. Per simulation, the other drivers finish in the order of `s / T + Gumbel(0, 1)`, highest first.
   Not-classified drivers come after all classified ones (the order of the same key among
   themselves; sorted with `lexsort`, so this is exact at any scale of the scores).
4. The odds are the share of simulations with place 1, place ≤ 3 and place ≤ 10.

`T` is the *temperature*: the larger it is, the more the scores are drowned out by noise and the
flatter the odds. It is chosen on the validation races ([below](#choosing-the-temperature-and-the-retirement-chance)).

**Why this form.**

- *Gumbel noise gives the Plackett–Luce model.* The chance that driver i finishes ahead of driver
  j is then `σ((s_i − s_j) / T)`, with σ the logistic function. That is the pairwise model the
  `rank:pairwise` objective of the final model trains, so `T` only calibrates what the model
  already is. It is also the roadmap's "perturb the model scores with noise".
- *Retirements are a separate event.* The final model is trained on classified finishers only
  and orders those; whether a driver finishes at all is modelled by `p`. Not-classified drivers
  are not `retirement_mask` drivers: the rate counts exactly the rows the model does not see.
- *One simulation gives coherent odds.* The identities above hold and win ≤ podium ≤ top 10 per
  driver, which separate models per event would not guarantee.

**Reproducible.** The number of simulations (`SIMULATIONS = 20_000`) and the seed (`SEED = 0`)
are fixed in code. The random stream of a race is `default_rng([SEED, season, round])` and the
drivers are sorted by `driver_id` before drawing, so the row order cannot change the result.
The same race therefore gets the same odds in the backtest, in a retrospective prediction and in
a re-run; a repeated prediction has identical content, so the scheduled workflow commits nothing
without news ([automation.md](automation.md#when-a-commit-happens)). The Monte Carlo error is at
most ±0.7 percentage points (2 standard errors at 50%).

### Choosing the temperature and the retirement chance

`f1 tune` has a third stage, after the half-life stage, for the final model that the selection
rules give. On the validation races (2015 round 2 to 2021, 140 races; the data is filtered to
2021 before the features are built, so the holdout stays outside the choice):

- It computes the walk-forward scores of the final model and their scale σ, the mean within-race
  standard deviation.
- The candidates are `T = σ × m`, with m on a geometric grid from 0.1 to 1.0 in 21 steps (about
  12% apart), `T` rounded to 4 significant digits, each with `retirement: recent` and `none`: 42
  rows in `output/backtests/odds_tuning.csv`.
- **The rule, fixed in advance:** the lowest validation mean Brier score (the mean of the Brier
  scores for win, podium and top 10). On a tie the larger `T`, then `none`. One `T` serves all
  three events, because separate temperatures would break the coherence above. A warning is
  logged if the chosen `m` is at an edge of the grid.
- The choice is copied by hand into the `odds` section of `config/config.yaml`.
  `test_configured_odds_follow_from_the_selection_rules` checks it against the committed
  `odds_tuning.csv`, and that the CSV belongs to the configured final model.
  **The stage tunes the final model that the selection rules give** for the recorded tuning
  CSVs, the model `model.final` must name. `T` is tied to the scale of that model's scores, so
  after a re-tune that changes the final model, copy the temperature together with the model
  choice; `f1 tune --odds-only` (or the Tuning workflow with `odds_only`) reruns only this stage.

**Result (Linux, run `tune.yml` 48537156883).** Final model `xgb_ranker_d2_n50_classified_all`,
σ = 0.3785. The rule chose m = 0.398, so **`T = 0.1507` with `retirement: recent`**, not at a
grid edge. At that `T`, on the validation races:

| Retirement chance | Brier win | Brier podium | Brier top 10 | Mean Brier | Winner log loss |
|---|---:|---:|---:|---:|---:|
| `recent` | 0.0314 | 0.0638 | 0.1585 | 0.0846 | 1.357 |
| `none` | 0.0312 | 0.0666 | 0.1680 | 0.0886 | 1.354 |

The best `none` row over the whole grid has `T = 0.2129` and a mean of 0.0871, still behind
`recent` (0.0846). So the retirement chance adds nothing to the win odds (a slightly worse win
Brier score and log loss) but clearly improves the podium and especially the top-10 odds, where
whether a driver finishes decides the outcome. A provisional run on Windows chose the same `m`
(σ = 0.3744, `T = 0.1491`); the XGBoost scores differ slightly between platforms, so only the
Linux value is configured. The odds stage took 3 min 35 s on the runner (the job), 2 min 29 s
locally.

**The likelihood temperature is too flat.** A throwaway feasibility check on the validation
races (2026-12-10, Windows) first fitted `T` by maximum likelihood of the full classified order:
0.267. The odds at that `T` are too flat (favourites given 33% won 59% of the time). The
Brier-optimal `T` is about 0.5–0.6 times as large, probably because the likelihood is dominated
by the noisy order of the midfield, which has little to do with the three events. That is why `T`
is chosen on the Brier score of the events themselves. The same check found that a
retirement rate per team came within 0.0003 mean Brier of one shared rate (so it was not built)
and that Gaussian noise instead of Gumbel gave the same quality.

### Results

Compared with the reference forecast `qualifying_lookup`: per qualifying position the share of
earlier drivers who won / reached the podium / reached the top 10, smoothed toward the overall
rate and normalized per race ([evaluation.md](evaluation.md#the-reference-qualifying_lookup)).
Both are scored on the same 255 races. Lower Brier and log loss are better; "Δ" is the paired
difference in mean Brier against the lookup with its standard error. The validation numbers are
**in-sample for `T`**: `T` and the retirement option were chosen on those races. The holdout is
the honest test, because the configuration was fixed before its rows were opened.

| Period | Forecast | Races | Brier win | Brier podium | Brier top 10 | Mean Brier | Winner log loss | Winner probability | Calibration error win / podium / top 10 | Δ mean Brier (SE) |
|---|---|---:|---:|---:|---:|---:|---:|---:|---|---:|
| Validation (in-sample for T) | model odds | 140 | 0.0314 | 0.0638 | 0.1585 | 0.0846 | 1.357 | 0.347 | 0.012 / 0.011 / 0.012 | −0.0048 (0.0009) |
| Validation | `qualifying_lookup` | 140 | 0.0323 | 0.0662 | 0.1697 | 0.0894 | 1.484 | 0.348 | 0.005 / 0.012 / 0.018 | – |
| Holdout 2022–2026 | model odds | 115 | 0.0284 | 0.0669 | 0.1461 | 0.0805 | 1.183 | 0.382 | 0.009 / 0.015 / 0.019 | −0.0057 (0.0014) |
| Holdout | `qualifying_lookup` | 115 | 0.0301 | 0.0708 | 0.1575 | 0.0861 | 1.379 | 0.369 | 0.005 / 0.019 / 0.024 | – |
| All 255 | model odds | 255 | 0.0301 | 0.0652 | 0.1529 | 0.0827 | 1.278 | 0.363 | 0.010 / 0.012 / 0.012 | −0.0052 (0.0008) |
| All 255 | `qualifying_lookup` | 255 | 0.0313 | 0.0683 | 0.1642 | 0.0879 | 1.436 | 0.358 | 0.003 / 0.011 / 0.011 | – |

Source: `output/backtests/odds_comparison.csv` (Linux runner, `post-race.yml` run 48538592904).
The validation row of the model equals its chosen row in `odds_tuning.csv` exactly, and the
baseline, feature and model backtest CSVs of that run were byte-identical to those on `main`.

- **The model odds beat the lookup on every Brier score and on the log loss**, on the validation
  races and on the holdout. On the holdout the gain is −0.0057 mean Brier, about 4 standard
  errors. It did not shrink from validation (−0.0048) to holdout, so choosing `T` on the
  validation races does not seem to have inflated it.
- **The winner probability** (the chance given to the actual winner) is 0.382 against 0.369 on
  the holdout. The winner log loss falls from 1.379 to 1.183.
- **Calibration.** The lookup is better calibrated on the win (calibration error 0.005 against
  0.009 on the holdout), but it is much less sharp: it knows only the qualifying position,
  so its win chances fall in a few bins. The model's podium and top-10 calibration errors on
  the holdout (0.015 and 0.019) are lower than the lookup's (0.019 and 0.024).

**Reliability of the win odds on the holdout** (forecasts in each bin of predicted probability,
mean predicted and observed frequency; the other events and periods are in
`output/backtests/odds_reliability.csv`):

| Predicted win chance | Forecasts | Mean predicted | Observed |
|---|---:|---:|---:|
| 0–2% | 1,723 | 0.003 | 0.001 |
| 2–5% | 187 | 0.033 | 0.011 |
| 5–10% | 121 | 0.069 | 0.050 |
| 10–20% | 119 | 0.142 | 0.151 |
| 20–30% | 59 | 0.247 | 0.271 |
| 30–40% | 44 | 0.344 | 0.318 |
| 40–50% | 33 | 0.462 | 0.455 |
| 50–60% | 39 | 0.552 | 0.641 |
| 60–70% | 16 | 0.633 | 0.875 |
| 70–80% | 3 | 0.720 | 1.000 |

- **Well calibrated in the middle** (10–50%), within what the sample sizes allow.
- **Long shots are slightly too high.** Drivers given 2–10% won less often than that (1.1% against
  3.3% and 5.0% against 6.9%).
- **The strongest favourites are under-confident.** The 58 forecasts above 50% won 72% of the
  time against 58% predicted. That is a small sample, but it is the risk the design
  anticipated: one retirement rate for everyone, while front-runners retire less, and one `T`
  for three events.

### Limitations of the odds

- **Retirements are independent**, also between teammates, and one rate applies to every driver.
  In the data the not-classified share depends on the grid slot: 8.8% from P1–3, 14.8% from
  P4–10 and 20.7% from P11 and lower (2014–2021). The front-runners probably finish more often
  than the odds assume, which would fit the under-confident favourites in the reliability table
  above.
- **One `T` for three events.** A single temperature keeps the odds coherent but cannot be sharp
  for the win and calibrated for the top 10 at the same time.
- **No weather, safety cars or late grid penalties.** The odds know the scores of the model, which
  know the qualifying result and the form, nothing else.
- **Monte Carlo error:** at most ±0.7 percentage points per probability. Two drivers whose
  scores nearly tie can end up swapped by the noise: in a retrospective check of 2026 round 23,
  8 adjacent pairs of nearly tied drivers had the "wrong" order by 0.001 (for example top-10
  chances of 0.852 and 0.853). The odds follow the predicted order only up to that noise.
- **The odds do not change the predicted winner.** The favourite is the predicted P1 (up to that
  noise), so the "winner problem" ([Winner versus pole sitter](#winner-versus-pole-sitter)) is
  unchanged: the odds only say how sure the model is.
- **`T` is tied to the model.** A new final model has scores on another scale. The odds stage
  tunes the final model that the selection rules give, so after a re-tune that changes it, copy
  the temperature together with the model choice. The check against `odds_tuning.csv` guards
  this; a final model chosen by hand against the rules has no odds stage of its own.
- **The validation numbers are in-sample** for `T` and the retirement option (two numbers chosen
  from 42 candidates on 140 races). The holdout does not have that problem, but the strongest
  favourites are few in its 115 races. The 2027 season is the next independent test.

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

## Conclusions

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
   This is the optimism of a larger search ([Limitations](#limitations)), not proof that the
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

## Interpretation of the final model

`train_final_model` writes the feature importance of the final model to
`output/backtests/model_feature_importance.csv` (the `f1 train` run of 2026-12-09 on a Windows
laptop, 5,611 rows: 2014 through 2026 round 23). The model is fitted on the 4,747 classified rows
(5,611 minus 864), so the gain share describes those rows; the SHAP values are averaged over all
5,611 training rows, including the 864 the model did not fit on. XGBoost differs slightly between
platforms, so a run on Linux can give slightly different figures.

| Feature | Gain share | Avg. \|SHAP\| |
|---|---:|---:|
| `start_position` | 55.0% | 0.185 |
| `team_points_mean_5` | 20.8% | 0.078 |
| `driver_points_mean_5` | 10.3% | 0.036 |
| `champ_position_before` | 3.8% | 0.015 |
| `team_finish_mean_5` | 3.3% | 0.016 |
| `champ_points_before` | 2.7% | 0.019 |
| other five features used | 4.0% | ≤ 0.008 per feature |
| `start_quali_missing`, `driver_finish_mean_3`, `driver_retirement_rate_10`, `circuit_prior_races`, `circuit_delta_shrunk`, `teammate_quali_gap` | 0% | 0 |

**How to read this**

- **Gain share** is the part of the total improvement of the training objective that comes from
  splits on this feature. **Avg. |SHAP|** is the average absolute contribution of the feature to
  the model output per row (exact TreeSHAP from XGBoost itself, without an extra dependency).
- For the ranker, SHAP is on the scale of the ranking score: only the ratios between features
  are meaningful; they are not positions. For the XGBoost regression, SHAP would be in finish
  positions. Ridge reports standardized coefficients instead.
- Both measures are **in-sample** and **not causal**. They describe what this model relies on,
  not what causes a result.
- Correlated features share their importance. Team and driver points, or points and finish
  averages, can substitute for each other. A feature at 0% is not chosen by this small model
  (50 trees of depth 2), but that does not prove it is useless.

**What it says.** The model is mainly the starting order, corrected for recent team and driver
form in points. This is consistent with the [experiment log](features.md#experiment-log):
`driver_form`, `team_form` and `championship` added something. `circuit_history` is not used at
all and `teammate` hardly (`teammate_beat_rate_10` 0.4%, `teammate_quali_gap` 0%).

## Final model and storage

```powershell
uv run f1 train
```

`f1 train` trains the final model (`model.final` in `config/config.yaml`) on all races with a
result and writes:

- `output/models/xgb_ranker_d2_n50_classified_all.joblib`: the trained predictor object (with feature
  columns), to load with `joblib.load` and directly usable with `predict(race)`. The input must
  be built with `build_features` and the same `FeatureConfig`.
- `output/models/xgb_ranker_d2_n50_classified_all.json`: metadata (class, parameters, feature
  columns, `FeatureConfig`, first and last training race, number of rows, versions of Python,
  XGBoost, scikit-learn and pandas, git commit with `dirty` flag, creation date). The number of
  rows (5,611 in the run of 2026-12-09) counts all rows of the training races, not only the
  4,747 classified rows the model fits on.
- `output/backtests/model_feature_importance.csv`: the interpretation above.

`output/models/` is in `.gitignore`: the model is binary and can be rebuilt with one command.
Joblib files are pickles. Only load files you created yourself, with the same XGBoost and
scikit-learn versions as in the metadata.

For a prediction, this saved model is not needed: `f1 predict` retrains the final model each time
on all races before the requested race (a few seconds). That way a prediction is identical to
that race in the backtest, also for a race that has already been run. See [usage.md](usage.md).

## Reproducing

```powershell
uv run f1 fetch      # refreshes the current season
uv run f1 tune       # 320 configurations, then the half-life stage: ~18 min, ~14 min with --power high (estimates, ~2x the 160-configuration runs)
uv run f1 tune --half-life-only   # ~1 min: only the half-life stage, on the recorded grid
uv run f1 tune --odds-only        # ~2.5 min: only the odds stage, on the recorded grid and half-life stage
uv run f1 backtest   # ~1 min
uv run f1 train      # seconds
```

`f1 tune --half-life-only` reads `output/backtests/model_tuning.csv` and fails if that file is
missing; `f1 tune --odds-only` also reads `model_tuning_half_life.csv` (and cannot be combined with
`--half-life-only`, which runs the odds stage as well). `f1 tune` runs 4 configurations at the same time by default (`--power high`: 8); the
outcome is the same at every setting ([usage.md](usage.md#parallel-tuning-f1-tune)). Which command
writes which file is in [usage.md](usage.md#output-files). The committed tuning results are meant
to come from the manual Tuning workflow on Linux
([automation.md](automation.md#tuning-on-linux-tuneyml)).

**Durations of the Tuning workflow.** Measured on the GitHub runner (4 vCPUs, 4 workers × 1
thread): the baseline run of 2026-12-09 (160 configurations plus the half-life stage) took 15 min
16 s in total, of which the tune step 14 min 43 s; the final run (320 plus 20 configurations)
took 29 min 47 s in total, of which the tune step 29 min 9 s. The durations of `f1 tune` on the
laptop for the grid of 320 configurations (about 18 min at `low` and about 14 min with
`--power high`) are estimates, twice the measurements for the grid of 160 below.

The outcomes are deterministic on one machine: two runs of `run_model_backtest` gave
byte-identical CSVs. After the switch to `config.yaml` (instead of constants in the code),
`f1 backtest` again gave byte-identical CSVs for all three suites. Between Windows and Linux the
XGBoost models rank some races differently ([automation.md](automation.md#when-a-commit-happens));
the baselines and Ridge give the same results on both.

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
2026-12-09, see [Tuning result](#tuning-result)).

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

## Limitations

- **The holdout is not entirely untouched.**
  - The feature groups were assessed in the experiment log on all races, including 2022 and
    later. The feature set `upto_championship` (which Ridge and the regression use) comes from
    that analysis, which may slightly favor them on the holdout.
  - The ndcg ranker was added after the winner problem had been seen on all races (experiment
    log) and on the holdout.
  - The gap to pole was first measured in the feature backtest on all races, including the
    holdout, before its feature sets joined the grid. It added nothing there.
  - The phase of 2026-12-09 (team lineage, `label: classified`, Linux tuning) was designed after
    the holdout results of the earlier configuration were known. The choices themselves were made
    on the validation races only.
- **The search was repeated.** The grid was expanded after the first run, the ndcg family, the
  feature sets with the gap and the classified label were added later, and the grid is now 320
  configurations. That happened only on validation races, but more searching makes the validation
  scores of the chosen models more optimistic. The last doubling shows it: the final model gained
  0.039 positions of MAE per race on the validation races against the previously configured model
  and lost 0.016 on the holdout ([Comparison](#comparison-with-the-baselines)).
- **Small differences.** The differences between models (0.01–0.04 positions of MAE, excluding
  the ndcg ranker) are of the same order as their standard error (0.02–0.03), and the gain per
  race varies strongly.
- **Platform.** Tuning, backtests and automation now all run on Linux, so their scores match. A
  local run on Windows still differs for the XGBoost models: in the Linux baseline run all 144
  XGBoost grid rows differed from the Windows tune, by up to 0.072 MAE, enough to change the grid
  winner of two families ([the platform](#the-platform-windows--linux)). Ridge and the baselines
  are identical on both. Committed numbers should not be compared with a local Windows run.
- **Training and hyperparameters.**
  - Each model trains on all races since 2014 without greater weight for recent seasons,
    straight through the regulation changes of 2022 and 2026. Recency weights (`half_life`) were
    tuned: only Ridge uses one (48 races, a gain of 0.001 MAE) and for the other families they
    made the validation MAE worse ([second stage](#second-stage-recency-weights)). Adding
    2010–2013 as history was tested too and gave no validation gain
    ([More history](#more-history-20102013)).
  - The validation races (2015–2021) contain only the 2017 regulation change; 2022 and 2026 are
    in the holdout, which may not be used for tuning. The validation may therefore understate
    the benefit of weighting.
  - A short half-life also acts as extra regularization: the effective training set shrinks (the
    total weight is about 1.44 × `half_life` races) and XGBoost's `min_child_weight` works on
    weighted hessians. A gain from a half-life is not purely a recency effect.
  - For Ridge only the fit is weighted; the median imputer and the scaler stay unweighted.
  - With `label: classified` the models do not see retirements, non-starters and
    disqualifications in training, so their predictions say nothing about who will not finish;
    the MAE still counts those drivers at their official position.
  - There is no early stopping; the number of trees is fixed by the tuning.
  - The ndcg ranker may still not have had enough trees at depth 1 and 2 within the grid; its
    chosen configuration (depth 3, 100 trees) is not on the edge.
- **Interpretation.** The interpretation is in-sample and describes one model, trained on all
  data.
- **Odds.** The odds rest on one temperature and one retirement rate for everyone. The strongest
  favourites win more often than the odds say, and the validation scores are in-sample for the
  temperature ([Limitations of the odds](#limitations-of-the-odds)).
- **Features.** All limitations of the features also apply here (see
  [features.md](features.md#limitations)): no weather, strategy or late grid penalties. No
  configured model uses the gap to pole any more.
- **Late qualifying times.** Jolpica had no qualifying times for 2025 round 6 and 2026 round 22,
  so the gap is NaN in those races. No configured model uses the gap any more, so live
  predictions are not affected. If times are missing when a model with the gap predicts live and
  appear in Jolpica later, the prediction and the backtest of that race differ; check this before
  a model with the gap is configured again.

## Next steps

- **A separate winner prediction**, if the winner remains important. For example a classifier on
  "wins this race" with probabilities per driver, or a rule that keeps the pole sitter in P1
  unless the model picks someone else by a large margin. That must likewise be tuned on the
  validation races. Features aimed at the front, such as the pole margin (gap P1–P2) or the gap
  to the car ahead, fit there: the gap to pole moved the podium of the rankers only slightly
  ([experiment log](features.md#gap-to-pole-quali_pace-2026-12-08)).
- **A retirement chance per starting position or per team**, if the strongest favourites stay
  under-confident ([Odds](#odds-monte-carlo)): the holdout reliability table shows 72% won against
  58% predicted above 50%. A per-team rate gave no gain on the validation races in the feasibility
  check, a rate per qualifying position (8.8% from P1–3 against 20.7% from P11) has not been
  tried. Any such change must be chosen on the validation races and `T` retuned.
- **Odds** are done (a chance per driver of a win, podium and top 10, calibrated on the walk-forward
  backtest); what remains for the winner is the separate winner prediction above, because the odds
  do not change the predicted winner.
- **Recency weights after a reset (done, little gain on validation).** The half-life stage made
  every family worse on Windows (2026-12-08); on Linux (2026-12-09) only Ridge gains, by 0.001 MAE
  ([second stage](#second-stage-recency-weights)). Rerun `uv run f1 tune --half-life-only` after
  a change to the grid or the features; the question whether weighting helps right after a
  regulation change can only be answered once a later reset falls in the validation period.
- **Stronger features:** linking team IDs across name changes is done
  ([team lineage](features.md#team-lineage-team_form-2026-12-09)). The gap to pole was measured on
  2026-12-08 and added nothing on top of the qualifying position
  ([experiment log](features.md#gap-to-pole-quali_pace-2026-12-08)); in the Linux tune of
  2026-12-09 no configured model uses it ([Tuning result](#tuning-result)).
- **More history (done, no gain).** The seasons 2010–2013 as extra training history lowered the
  validation MAE of most configurations but not of the best ones; the re-tuned final model was
  0.044 worse than the current one, so the data keeps starting in 2014
  ([More history](#more-history-20102013)). 2006–2009 is not pursued.
- **The next independent test is the 2027 season.** Every race through 2026 round 23 is in the
  holdout, and the holdout results of earlier configurations were known when this phase was
  designed. Judge the final model on new races, not on a further re-tune against the holdout.
- **Automation (done):** the next race is determined automatically and predicted after each
  qualifying; after the race `f1 evaluate` places the prediction next to the result
  ([automation.md](automation.md)).
