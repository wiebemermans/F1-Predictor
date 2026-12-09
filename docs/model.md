# The model

This page describes the models that predict the race result after qualifying and before the
race: which variants there are, how the hyperparameters and the final model were chosen, how
they score against the baselines, and how to read the interpretation. The features are in
[features.md](features.md), the backtest and metric rules in [evaluation.md](evaluation.md).

## Summary

The scores of the models against the baselines are in one place, in
[Comparison with the baselines](#comparison-with-the-baselines). Below is what follows from
them, in words. The figures are those of the final state of the 2026 season (run of 2026-12-08).

- Four models were tuned on the test races of 2015–2021 and then scored on a holdout of 2022
  and later: Ridge, XGBoost regression, an XGBoost ranker with `rank:pairwise` and an XGBoost
  ranker with `rank:ndcg`.
- **Final model.** The final model is the chosen model with the best average top-3 prediction
  (podium overlap) on the validation races of the tuning run: the pairwise ranker, with 292 of
  the 420 podium places against 290 for Ridge and the ndcg ranker.
- **Top 3.** On the holdout the final model predicts the most podium places correctly of all
  models: on average 2.05 of the 3, against 1.92 for the qualifying order. Its lead over the
  other models is small.
- **Order.** Ridge, the regression and the pairwise ranker beat the qualifying baseline on MAE,
  Spearman, podium and top-10 overlap, but modestly. The final model improves the MAE by 0.098
  positions; Ridge does best, with 0.133.
- **Winner.** No model predicts the winner correctly more often than the rule "the pole sitter
  wins". Ridge ties it (67 of 115 races), the regression and the ndcg ranker come close, and the
  pairwise ranker stays behind.
- **ndcg.** The ndcg ranker gets its winner score by more often simply picking the pole sitter.
  In doing so it loses the gain on the rest of the order: its MAE is no better than that of the
  baseline.
- **Simplicity wins.** The best tree models are small (depth 1–2), and the models lie so close
  together that the choice between them is largely noise.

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
- **Tuned, not used.** In the second stage of 2026-12-08 no family chose a half-life, so no
  `half_life` is configured: see [the second stage](#second-stage-recency-weights).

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
- **Why.** Whoever picks the best of 80 configurations on the same races they report on gets an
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
   The scores of that grid are in [Tuning result](#tuning-result).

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
  at most 8 podium places. In the run of 2026-11-24 Ridge and the pairwise ranker ended exactly
  equal.

## Second stage: recency weights

The grid above has no `half_life`. Since 2026-12-08 `f1 tune` follows it with a second stage
(`run_half_life_tuning`) that scores the winner of every family from the grid unweighted and with
each `half_life` ∈ {12, 24, 48, 96} (`HALF_LIVES`): 4 families × 5 = 20 configurations plus the
baselines, on the same 140 validation races. It writes `output/backtests/model_tuning_half_life.csv`
in the same columns as `model_tuning.csv`.

- **Selection.** The same rules, applied to the rows of this stage only: per family the lowest
  average MAE among the winner and its four variants, and the final model by the podium rule.
  On a tie the simplest wins: no weights first, then the longer half-life.
- **Why a stage and not the grid × half-lives.** The full grid with four extra values is about 10 h
  against about 15 min for the stage. Searching that much more on the same 140 races would also
  mostly fit noise (step 2 under "How the grid came to be this way").
- **Possible follow-up.** If a half-life clearly wins, a neighbourhood run is possible: the
  half-lives combined with nearby depth, number of trees and `alpha`.
**Result (2026-12-08, Windows, about 15 min).** In every family the unweighted winner has the
lowest validation MAE, so the rules keep the choice of the grid: `config/config.yaml` gets no
`half_life` and the final model stays `xgb_ranker_d2_n50_all`. Validation MAE per family:

| Family | Unweighted | `h96` | `h48` | `h24` | `h12` |
|---|---:|---:|---:|---:|---:|
| Ridge | **3.572** | 3.582 | 3.579 | 3.590 | 3.589 |
| XGBoost regression | **3.547** | 3.571 | 3.576 | 3.586 | 3.614 |
| XGBoost ranker (pairwise) | **3.533** | 3.545 | 3.558 | 3.550 | 3.582 |
| XGBoost ranker (ndcg) | **3.577** | 3.600 | 3.628 | 3.621 | 3.696 |

- **The stronger the weighting, the worse.** A half-life of 96 races costs least, 12 races costs
  most. With 12 races the ndcg ranker is worse than the qualifying baseline (3.621).
- **The same folds.** The four unweighted rows are identical to their rows in
  `model_tuning.csv`.
- **The front of the field is noise.** A few weighted variants get 3–5 more winners or podium
  places out of 140 races, but not in one direction. For example, the pairwise ranker with
  `h96` has 78 winners instead of 75, Ridge with `h12` 295 podium places instead of 290, and the
  regression with `h12` loses 19 podium places. The rules choose on MAE for this reason.
- **Likely explanation.**
  - Weighting shrinks the effective training set (about 17 races at full weight with `h12`), and
    more variance hurts here, just as more capacity does (see the patterns under
    [Tuning result](#tuning-result)).
  - Recency is already in the features: form over the last 3 and 5 races, this season's
    championship and the qualifying of the race itself. What weighting changes is how features
    map to the result, and that relation looks stable across 2014–2021.
- **What it does not show.** The resets of 2022 and 2026 are in the holdout, so whether weighting
  helps right after a regulation change remains unknown.
- **No neighbourhood run.** It was only planned if a half-life clearly won.

**Combined with the gap to pole (check, 2026-12-08).** Ridge and the XGBoost regression already
use `quali_pace`, so the stage above tested the combination of gap and weighting for them. For the
final model it was checked separately: the pairwise ranker with depth 2 and 50 trees, with the
gap and each half-life, on the same 140 validation races (Windows). This was a one-off script
outside the package and outside the tuning CSVs; it changes nothing in the selection. ΔMAE is the
paired difference per race with the current final model (SE in brackets):

| Variant of `xgb_ranker_d2_n50` | MAE | ΔMAE (SE) | Podium places | Winners |
|---|---:|---:|---:|---:|
| `all` (current final model) | **3.533** | – | 292 | 75 |
| `all_quali_pace` | 3.545 | +0.012 (0.016) | 293 | 76 |
| `h12_all_quali_pace` | 3.572 | +0.039 (0.028) | 283 | 76 |
| `h24_all_quali_pace` | 3.543 | +0.009 (0.021) | 294 | 77 |
| `h48_all_quali_pace` | 3.548 | +0.015 (0.016) | 287 | 80 |
| `h96_all_quali_pace` | 3.546 | +0.012 (0.015) | 290 | 77 |

Every combination has a slightly higher MAE than the current final model, each within about one
standard error. The front of the field moves by a few races out of 140 and not in one direction
(`h48`: five more winners, five fewer podium places). The gap and the weighting each add little on
top of the qualifying position and the form features, and together they do not either.

## Tuning result

The full summary per configuration is in `output/backtests/model_tuning.csv`. The table shows the
run of 2026-12-08 (160 configurations, 140 validation races).

| Family | Chosen | Validation MAE | ΔMAE (SE) vs. qualifying | Podium overlap | Winner correct |
|---|---|---:|---:|---:|---:|
| Baseline qualifying position | – | 3.621 | – | 2.100 | 53.6% |
| Ridge | `ridge_a100_upto_championship_quali_pace` | 3.572 | −0.049 (0.039) | 2.071 | 51.4% |
| XGBoost regression | `xgb_regressor_d2_n100_all_quali_pace` | 3.547 | −0.075 (0.042) | 2.057 | 52.9% |
| XGBoost ranker (pairwise) | `xgb_ranker_d2_n50_all` | 3.533 | −0.088 (0.037) | **2.086** | **53.6%** |
| XGBoost ranker (ndcg) | `xgb_ranker_ndcg_d1_n300_all` | 3.577 | −0.045 (0.046) | 2.071 | 52.9% |

Final model: **`xgb_ranker_d2_n50_all`**, the same as before the gap to pole was added. It has
the highest podium overlap (292 of the 420 podium places correct, against 290 for Ridge and the
ndcg ranker). In the run of 2026-11-24 Ridge had the same 292 and the ranker won the tie on
correct winners (75 vs. 69 races).

**What the gap to pole changed** (the run of 2026-12-08 against that of 2026-11-24):

- Ridge and the XGBoost regression now choose a feature set with `quali_pace`; both rankers keep
  `all`.
- Ridge: MAE 3.574 → 3.572 with `alpha = 100` instead of 10. That is practically a tie, which the
  MAE rule decides.
- XGBoost regression: MAE 3.562 → 3.547, with the same depth and number of trees.
- The pairwise ranker with the gap (`xgb_ranker_d2_n50_all_quali_pace`) has a slightly worse MAE
  (3.545) but one more podium place and one more winner (2.093, 54.3%). The hyperparameter rule
  chooses per family on MAE, so it is not a candidate for the final model. Choosing it anyway for
  its podium score would mean choosing on one race in 140, against the rule fixed beforehand.
- The final model, and therefore every live prediction, stays the same. Only the Ridge and
  regression rows in the comparison below change.

On the validation races no model is better in the top 3 than the qualifying order itself
(2.100). On the holdout all four are (see below).

The validation rows of the XGBoost models in `output/model_comparison.json` (Linux runner) differ
slightly from this tuning run (Windows); the model choice was made on the tuning run, following
the rules in `select_final_model`. For the regression the difference reverses the order of its two
feature sets: on Windows the chosen `xgb_regressor_d2_n100_all_quali_pace` has the lower
validation MAE (3.547 against 3.562 for `xgb_regressor_d2_n100_all`), on the Linux runner the
old one (3.552 against 3.561). Either way the difference is within the noise.

The choice is in the `model` section of [config.yaml](../config/config.yaml): `tuned` per family
and `final` for the final model. The test `test_configured_models_follow_from_the_selection_rules`
applies the rules to `output/backtests/model_tuning.csv` and checks that the configuration follows
from them. Both the test and `f1 tune` use `select_configured_models`, which also applies the
rules to the [second stage](#second-stage-recency-weights)
(`output/backtests/model_tuning_half_life.csv`) once that file exists, and rejects a stage that
was not run on the current winners of the grid.

**Patterns in the tuning**

- **More capacity is worse**, for the regression and the pairwise ranker. From depth 2 onward the
  validation MAE gets almost always worse with deeper and more trees; depth 4 with 300 trees is
  worse than the qualifying baseline. Stumps (depth 1) are slightly less good than depth 2. With
  about 5000 rows and a noisy label, trees overfit quickly, and there is little non-linear
  signal on top of what Ridge already captures.
- **The ndcg ranker learns more slowly.** Its MAE improves at every depth with more trees, and
  the best configuration has 300 trees, the edge of the grid. With more trees or a higher
  `learning_rate` the MAE may still drop slightly; this was not investigated further.
- **Winner per family.** Averaged over the configurations without the gap (24 per XGBoost family,
  8 for Ridge), the ndcg ranker has the highest share of correct winners on the validation races
  (54.0%, against 53.1% for the pairwise ranker, 50.7% for Ridge and 47.0% for the regression).
  That is barely more than the 53.6% of the qualifying baseline, less than one race in 140. With
  the gap the averages stay within 0.3 percentage points, except for the ndcg ranker (52.2%).
- **Feature sets.** Without the gap Ridge does better with the 13 features of
  `upto_championship` and the tree models choose `all`, but the difference is small (0.002–0.02).
  The gap helps the regression a little (0.016 at depth 2 with 100 trees) and Ridge only with
  strong regularization. For both rankers it makes the best MAE per depth worse (the ndcg ranker
  up to 0.05), except for the pairwise ranker at depth 1 (0.002 better).
- **Ridge regularization.** Without the gap `alpha = 10` is best for `upto_championship`; with the
  gap `alpha = 100`, the edge of the grid (as for `all`). The grid was not expanded: Ridge is not
  the final model, and the chosen configuration is only 0.001 better than the best one away from
  the edge (`alpha = 10` without the gap).

## Comparison with the baselines

Here are the scores of the models against the baselines; the other documents link here instead
of repeating the figures. The tables show the final state of the 2026 season: the run of
2026-12-08 (`post-race.yml`, started by hand on the branch of the re-tune), on data from 2014
through round 23 of 2026 (Abu Dhabi): 275 races, of which 255 test races and 115 on the holdout. The source is `output/model_comparison.json` (with the same
figures in `output/backtests/model_comparison.csv`). `post-race.yml` updates those files after
every race ([automation.md](automation.md)), so after the next race they are ahead of the tables
below. The model rows come from the Linux runner of that workflow. The Windows tuning run behind
the model choice, or a local run, can differ slightly for the XGBoost models (see "Linux and
Windows differ for XGBoost" in [automation.md](automation.md#when-a-commit-happens)).

**Since the tune of 2026-12-08** Ridge and the XGBoost regression use their configurations with
the gap to pole ([Tuning result](#tuning-result)). The rows of the baselines and both rankers are
identical to the run of 2026-12-07. On the holdout the two changed models moved slightly:

| Model | MAE | Winner correct | Podium overlap | ΔMAE (SE) |
|---|---:|---:|---:|---:|
| Ridge before (`ridge_a10_upto_championship`) | 3.243 | 58.3% | 1.991 | −0.128 (0.046) |
| Ridge now (`ridge_a100_upto_championship_quali_pace`) | 3.238 | 58.3% | 1.983 | −0.133 (0.048) |
| Regression before (`xgb_regressor_d2_n100_all`) | 3.281 | 53.0% | 2.017 | −0.091 (0.050) |
| Regression now (`xgb_regressor_d2_n100_all_quali_pace`) | 3.268 | 57.4% | 2.035 | −0.104 (0.049) |

These are reporting figures: the choice was made on the validation races, and the holdout does
not change it. A local run of `f1 backtest` on Windows was not used, because its XGBoost rows
differ: for the unchanged final model it gave on the holdout MAE 3.288, 53.9% correct winners and
podium overlap 2.017, against 3.274, 52.2% and 2.052 on Linux.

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
| Ridge | 3.238 | 0.685 | 58.3% | 1.983 | 7.922 | 62.0 | −0.133 (0.048) | 53% / 37% |
| XGBoost regression | 3.268 | 0.677 | 57.4% | 2.035 | 7.930 | 62.0 | −0.104 (0.049) | 54% / 39% |
| XGBoost ranker pairwise (final model) | 3.274 | 0.675 | 52.2% | 2.052 | 7.904 | 61.9 | −0.098 (0.049) | 53% / 41% |
| XGBoost ranker ndcg | 3.384 | 0.660 | 56.5% | 2.000 | 7.896 | 59.9 | +0.012 (0.059) | 48% / 49% |

For comparison with the score block in the README: on the holdout the final model averages 61.9
points and the qualifying order 58.6. A single race can deviate strongly from that; only over a
season does the average say something.

Paired against Ridge on the holdout:

| Model | ΔMAE (SE) vs. Ridge |
|---|---:|
| XGBoost regression | +0.029 (0.026) |
| pairwise ranker | +0.035 (0.026) |
| ndcg ranker | +0.145 (0.034) |

**All 255 test races (2015–2026), comparable with the baseline and feature backtests**

| Model | MAE | Spearman | Winner correct | Podium overlap | Top-10 overlap | Position score | ΔMAE (SE) | Better/worse |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Baseline qualifying position | 3.509 | 0.638 | 55.7% | 2.020 | 7.655 | 59.8 | – | – |
| Baseline championship points | 3.994 | 0.564 | 41.2% | 1.761 | 7.278 | 51.4 | +0.486 (0.067) | 31% / 65% |
| Ridge | 3.422 | 0.658 | 54.5% | 2.031 | 7.796 | 62.5 | −0.087 (0.030) | 51% / 41% |
| XGBoost regression | 3.429 | 0.656 | 53.3% | 2.047 | 7.800 | 62.9 | −0.080 (0.032) | 52% / 41% |
| XGBoost ranker pairwise (final model) | 3.428 | 0.656 | 54.1% | 2.063 | 7.780 | 62.7 | −0.081 (0.030) | 51% / 42% |
| XGBoost ranker ndcg | 3.490 | 0.645 | 55.3% | 2.035 | 7.757 | 60.6 | −0.019 (0.037) | 52% / 44% |

The validation period separately is in `output/backtests/model_comparison.csv`
(`period = validation`). `output/backtests/model_tuning.csv` has a `position_score` column since
the run of 2026-12-08; the selection rules do not use it.

## Winner versus pole sitter

The predicted winner of the qualifying baseline is the pole sitter. On the holdout the pole
sitter won 67 of the 115 races (58.3%). Per model, from the same walk-forward folds:

| Model | Winner correct | Picks the pole sitter | Picks someone else: model right / pole sitter right | McNemar p |
|---|---:|---:|---:|---:|
| Ridge | 58.3% | 60% (69 races) | 17 / 17 | 1.00 |
| XGBoost regression | 57.4% | 63% (73 races)* | 15 / 17* | 0.86 |
| XGBoost ranker pairwise | 52.2% | 74% (85 races)* | 5 / 12 | 0.14 |
| XGBoost ranker ndcg | 56.5% | 79% (91 races)* | 7 / 9 | 0.80 |

"Picks the pole sitter" comes from a refit of every fold on Windows, because the CSV does not
store the predicted winner; the other columns come from `output/backtests/backtest_models.csv`
(Linux runner). \* For the XGBoost models the refit differs from the CSV in the winner hit of a
few holdout races (5 for the regression, 2 for each ranker), so these figures are approximate;
Ridge is identical on both platforms. The Ridge and regression rows were refitted on 2026-12-08
for their new configurations; the new Ridge picks exactly the same winners as the old one.

- **Where it goes wrong.** The loss lies entirely in the races where a model overrules the pole
  sitter. Typical cases are picking Verstappen over another pole sitter in 2022–2024 (based on
  form), picking Norris or Piastri over a Verstappen pole in 2025, and picking Antonelli or
  Russell over another pole sitter in 2026.
- **What ndcg does.** The ndcg ranker follows the pole sitter more often (79% vs. 74% for the
  pairwise ranker) and overrules more sparingly. That brings the winner percentage close to the
  level of the baseline (56.5% vs. 58.3%), but not above it.
- **Significance.** The McNemar test compares only the races in which model and pole sitter
  differ (an exact two-sided test on the races where only one of the two is right). None of the
  differences is significant, the smallest p-value being 0.14: there is no evidence that the
  models are worse at picking the winner, but also none that they are better.

## New races as an independent test

The 2026 races of rounds 18–23 (United States, Mexico City, Brazil, Las Vegas, Qatar, Abu Dhabi)
were fetched after the model choice and so were not part of the selection at all.

| Round | Pole sitter | Winner | Pairwise ranker | ndcg ranker | Ridge |
|---|---|---|---|---|---|
| 18 United States | antonelli | antonelli | antonelli | antonelli | antonelli |
| 19 Mexico City | hamilton | max_verstappen | hamilton | hamilton | max_verstappen |
| 20 Brazil | norris | norris | antonelli | antonelli | antonelli |
| 21 Las Vegas | antonelli | max_verstappen | antonelli | antonelli | max_verstappen |
| 22 Qatar | russell | antonelli | antonelli | antonelli | antonelli |
| 23 Abu Dhabi | hadjar | max_verstappen | antonelli | antonelli | antonelli |

The picks come from a refit of the folds on Windows; the Ridge column is the configuration of
2026-12-08, which picks the same as the old one. For each of these six races the winner hit
of every model is the same as in `output/backtests/backtest_models.csv` (Linux runner), and for
the pairwise ranker in rounds 22 and 23 the refit gives the same top 3 as the pre-race
predictions of the automation (`output/predictions/2026-22.json` and `2026-23.json`).

- **MAE.** Averaged over these six races, from `backtest_models.csv`: qualifying baseline 3.30;
  Ridge 2.92, the regression 2.89, the pairwise ranker 2.97 and the ndcg ranker 3.24.
- **Winner.** The pole sitter won 2 of the 6 races; Ridge picked 4 correctly, both rankers 2.
- **Pre-race predictions.** Rounds 22 and 23 were also predicted before the race. The scores of
  those two predictions are in `output/prediction_history.json`: the MAE is the same as that of
  the pairwise ranker in the backtest (1.909 and 2.636).
- **Reading it.** Six races are an anecdote, not evidence.

## Conclusions

1. **The models beat the starting order on the ordering, but modestly.** On the holdout the MAE
   of Ridge, the regression and the pairwise ranker is lower than that of the qualifying
   baseline, and Spearman, podium and top-10 overlap are higher. Per race, a model is better in
   about half of the races and worse in fewer. Ridge's difference is clearly larger than two
   standard errors (2.78) and that of the regression just (2.11); that of the pairwise ranker is
   borderline (1.99). The MAE of the ndcg ranker is slightly worse than that of the
   baseline (+0.012).
2. **For no model is the winner prediction better than "the pole sitter wins".** Ridge ties it
   (67 of 115 races), the regression (66) and the ndcg ranker (65) come close, and the pairwise
   ranker (60) stays behind. The ndcg ranker gets there only by following the pole sitter more
   often, and in doing so loses the gain on the rest of the field. The `rank:ndcg` objective is
   therefore not an improvement as final model.
3. **The final model is the best on the holdout in podium overlap, but not in MAE or winners.**
   - **Top 3:** it predicts the most podium places correctly of all models, which is what it was
     chosen on (on the validation races): 236 of the 345 on the holdout (2.052 per race). The
     regression gets 234, the ndcg ranker 230, Ridge 228 and the qualifying order 221. Only the
     gain over the qualifying order (+0.130 per race, SE 0.047) is larger than two standard
     errors, the lead over the other models is not.
   - **Order:** Ridge has a lower MAE (3.238 against 3.274) and also the best Spearman and
     position score, while the ranker was better on the validation races. The MAE difference is
     0.035 (SE 0.026): within the noise.
   - **Winner:** Ridge gets 67 winners right, as many as the pole sitter, the final model 60.
   - **Why the choice stays:** such reversals fit models that are nearly equivalent, between
     which the selection mostly picks up noise. Switching the final model now based on the
     holdout would take away the holdout's independence.
4. **What this means.** According to the roadmap, a model that slightly beats the starting grid
   is already a good result. Anyone who later still picks a different model based on the holdout
   makes a decision influenced by the holdout. An example is Ridge, which has the lowest MAE and
   the most winners (a tie with the pole sitter). From then on, only new races are still an
   independent test.

These are historical backtest scores, not a guarantee for future races.

## Interpretation of the final model

`train_final_model` writes the feature importance of the final model to
`output/backtests/model_feature_importance.csv`, computed on all training rows (5567 rows, 2014
through 2026 round 21: the `f1 train` run of 2026-11-24).

| Feature | Gain share | Avg. \|SHAP\| |
|---|---:|---:|
| `start_position` | 58.0% | 0.163 |
| `team_points_mean_5` | 19.0% | 0.059 |
| `driver_points_mean_5` | 9.4% | 0.027 |
| `champ_position_before` | 4.4% | 0.016 |
| `team_finish_mean_5` | 2.1% | 0.010 |
| other seven features used | 7.0% | ≤ 0.009 per feature |
| `driver_finish_mean_3`, `driver_retirement_rate_10`, `start_quali_missing`, `circuit_prior_races`, `teammate_beat_rate_10` | 0% | 0 |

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
`driver_form`, `team_form` and `championship` added something. `circuit_history` and `teammate`
are barely used (`circuit_delta_shrunk` and `teammate_quali_gap` each 0.2%).

## Final model and storage

```powershell
uv run f1 train
```

`f1 train` trains the final model (`model.final` in `config/config.yaml`) on all races with a
result and writes:

- `output/models/xgb_ranker_d2_n50_all.joblib`: the trained predictor object (with feature
  columns), to load with `joblib.load` and directly usable with `predict(race)`. The input must
  be built with `build_features` and the same `FeatureConfig`.
- `output/models/xgb_ranker_d2_n50_all.json`: metadata (class, parameters, feature columns,
  `FeatureConfig`, first and last training race, number of rows, versions of Python, XGBoost,
  scikit-learn and pandas, git commit with `dirty` flag, creation date).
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
uv run f1 backtest   # ~1 min
uv run f1 train      # seconds
```

`f1 tune --half-life-only` reads `output/backtests/model_tuning.csv` and fails if that file is
missing. `f1 tune` runs 4 configurations at the same time by default (`--power high`: 8); the
outcome is the same at every setting ([usage.md](usage.md#parallel-tuning-f1-tune)). Which command
writes which file is in [usage.md](usage.md#output-files). The committed tuning results are meant
to come from the manual Tuning workflow on Linux
([automation.md](automation.md#tuning-on-linux-tuneyml)).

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
checks were not repeated for every later run, and since the model rows come from the Linux runner
the second check no longer holds for the XGBoost models (see [Tuning result](#tuning-result)):

- the baseline rows in `backtest_models.csv` are identical to `backtest_baselines.csv`;
- the validation scores of the chosen models are identical to their row in `model_tuning.csv`;
- after fetching rounds 18–21 of 2026, rounds 1–17 and all validation scores are unchanged;
- the saved model gives the same predictions after reloading.

The winner analysis above (the share that picks the pole sitter, and the picks in the new races)
comes from a separate analysis on the same folds: a refit of every fold on Windows, which is not
included as a function in the package. It reproduces `winner_hit` in `backtest_models.csv` for
Ridge and the baselines in all 255 races and for the XGBoost models in all but 20 of the 765
model-races (Windows against Linux).

## Limitations

- **The holdout is not entirely untouched.**
  - The feature groups were assessed in the experiment log on all races, including 2022 and
    later. The feature set `upto_championship` (which Ridge uses) comes from that analysis, which
    may slightly favor Ridge on the holdout.
  - The ndcg ranker was added after the winner problem had been seen on all races (experiment
    log) and on the holdout.
  - The gap to pole was first measured in the feature backtest on all races, including the
    holdout, before its feature sets joined the grid. It added nothing there.
- **The search was repeated.** The grid was expanded after the first run, and the ndcg family and
  the feature sets with the gap were added later. That happened only on validation races, but more searching makes the validation
  scores of the chosen models more optimistic.
- **Small differences.** The differences between models (0.01–0.04 positions of MAE, excluding
  the ndcg ranker) are of the same order as their standard error (0.02–0.03), and the gain per
  race varies strongly.
- **Platform.** `f1 tune` ran on Windows, the automation runs on Linux, and the XGBoost scores
  differ slightly between the two. For the regression that is enough to reverse the order of its
  two best configurations ([Tuning result](#tuning-result)).
- **Training and hyperparameters.**
  - Each model trains on all races since 2014 without greater weight for recent seasons,
    straight through the regulation changes of 2022 and 2026. Recency weights (`half_life`) were
    tuned and made every family worse on the validation races
    ([second stage](#second-stage-recency-weights)).
  - The validation races (2015–2021) contain only the 2017 regulation change; 2022 and 2026 are
    in the holdout, which may not be used for tuning. The validation may therefore understate
    the benefit of weighting.
  - A short half-life also acts as extra regularization: the effective training set shrinks (the
    total weight is about 1.44 × `half_life` races) and XGBoost's `min_child_weight` works on
    weighted hessians. A gain from a half-life is not purely a recency effect.
  - For Ridge only the fit is weighted; the median imputer and the scaler stay unweighted.
  - There is no early stopping; the number of trees is fixed by the tuning.
  - The ndcg ranker may still not have had enough trees within the grid.
- **Interpretation.** The interpretation is in-sample and describes one model, trained on all
  data.
- **Features.** All limitations of the features also apply here (see
  [features.md](features.md#limitations)): no weather, strategy or late grid penalties. The gap to pole is used by Ridge and the XGBoost
  regression, not by the final model.
- **Late qualifying times.** Jolpica had no qualifying times for 2025 round 6 and 2026 round 22,
  so the gap is NaN in those races. If times are missing when a model with the gap predicts live
  and appear in Jolpica later, the prediction and the backtest of that race differ. The final
  model does not use the gap; check this before a model with the gap becomes the final model.

## Next steps

- **A separate winner prediction**, if the winner remains important. For example a classifier on
  "wins this race" with probabilities per driver, or a rule that keeps the pole sitter in P1
  unless the model picks someone else by a large margin. That must likewise be tuned on the
  validation races. Features aimed at the front, such as the pole margin (gap P1–P2) or the gap
  to the car ahead, fit there: the gap to pole moved the podium of the rankers only slightly
  ([experiment log](features.md#gap-to-pole-quali_pace-2026-12-08)).
- **Recency weights after a reset (done, no gain on validation).** The half-life stage of
  2026-12-08 made every family worse ([second stage](#second-stage-recency-weights)). Rerun
  `uv run f1 tune --half-life-only` after a change to the grid or the features; the question
  whether weighting helps right after a regulation change can only be answered once a later
  reset falls in the validation period.
- **Stronger features:** linking team IDs across name changes is done
  ([team lineage](features.md#team-lineage-team_form-2026-12-09)). The gap to pole was measured on
  2026-12-08 and added nothing on top of the qualifying position
  ([experiment log](features.md#gap-to-pole-quali_pace-2026-12-08)). In the tune of the same day
  Ridge and the XGBoost regression chose it, the final model did not
  ([Tuning result](#tuning-result)).
- **Automation (done):** the next race is determined automatically and predicted after each
  qualifying; after the race `f1 evaluate` places the prediction next to the result
  ([automation.md](automation.md)).
