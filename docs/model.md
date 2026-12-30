# The model

This page describes the models that predict the race result after qualifying and before the
race: which variants there are, how the hyperparameters and the final model were chosen, how
they score against the baselines, and how to read the interpretation. The features are in
[features.md](features.md), the backtest and metric rules in [evaluation.md](evaluation.md).
Earlier runs, experiments and measurements (the Windows and Linux comparison, the classified-label
tables, 2010–2013 as extra history, patterns in the tuning, timings) are archived in
[history/model-experiments.md](history/model-experiments.md).

## Summary

The scores are in [Comparison with the baselines](#comparison-with-the-baselines) (run of
2026-12-09, Linux). Four models (Ridge, XGBoost regression, and XGBoost rankers with
`rank:pairwise` and `rank:ndcg`) were tuned on the validation races of 2015–2021 and scored on a
holdout of 2022 and later.

- **Final model:** `xgb_ranker_d2_n50_classified_all` (pairwise ranker, trained on classified
  finishers), chosen on the best validation podium overlap (296 of 420 places).
- **Top 3:** on the holdout it predicts the most podium places, by one: 232 of 345 (2.02 per race),
  against 231 for Ridge and the ndcg ranker, 230 for the regression and 221 for the qualifying order.
- **Order:** all four models have a lower MAE than the qualifying baseline on the holdout, but
  modestly: Ridge −0.121 (SE 0.045), regression −0.102 (0.051), final model −0.083 (0.048), ndcg
  ranker −0.036 (0.059, within the noise).
- **Winner:** no model beats "the pole sitter wins" (67 of 115 races; the models get 60–66), and
  no difference is significant ([Winner versus pole sitter](#winner-versus-pole-sitter)).
- **Later changes gave no holdout gain.** Training on classified finishers gained 0.039 MAE on the
  validation races but is 0.016 worse on the holdout (the optimism of a larger search,
  [Limitations](#limitations)); recency weights help only Ridge, by 0.001; the seasons 2010–2013
  as extra history gave no clear gain. The best tree models are small (depth 2–3, 50–100 trees).
- **Odds:** a prediction can carry each driver's chance of a win, podium and top 10
  ([Odds](#odds-monte-carlo)); on the holdout they beat a qualifying-position lookup on mean Brier
  score (0.0805 against 0.0861) and do not change the predicted order. The chance that a driver
  is not classified follows the qualifying band (P1–3, P4–10, P11+); on the holdout that gave no
  gain in mean Brier over one shared rate (phase 16).
- **Elo:** a combined driver + team Elo rating is a third baseline and a feature group
  ([Elo rating](#elo-rating)). On its own it is worse than the qualifying order. As a feature it
  helped every family a little in a re-tune, but not the final model, so by the rule fixed in
  advance no configured model uses it.

These are historical backtest scores, not a guarantee. All races through 2026 round 23 are in the
holdout, so the next independent test is the 2027 season.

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
  within a race (default `lambdarank_pair_method = "topk"`, unlimited pairs). In `fit` the training
  rows are sorted per race and on `driver_id`, so the input order does not affect the model.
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

  `all` keeps its meaning of six groups, also now that more groups exist, so that a model name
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

`max_depth` and `n_estimators` are tuned. Deliberately there is no `subsample` (row sampling):
measured on the feature table, `subsample = 0.8` gives up to 2.9 positions difference in predicted
finish between runs with 1, 3 and 20 threads, so the same code would give different predictions on
another machine (or in GitHub Actions). Column sampling and full rows give exactly the same outcome
at every thread count (re-measured for all three XGBoost targets).

The thread count is therefore a machine setting, not a hyperparameter. The predictors take it as
the runtime argument `threads` (4 by default, `DEFAULT_XGB_THREADS`); it is not part of `params`,
so model names, metadata and the prediction JSON do not depend on it, and `n_jobs` is rejected as a
model parameter. `f1 tune` sets the threads per worker ([Reproducing](#reproducing)).

**Recency weights (`half_life`).** Every family accepts an optional `half_life`, in races: the
training races get the weight `0.5 ** (age / half_life)`, where the age is the number of races
before the latest training race. The weights are normalized to mean 1 (`recency_weights` in
[common.py](../src/f1_predictor/models/common.py)), so `alpha` keeps its scale. They use only the
order of the training races, so nothing leaks and a live prediction still equals the backtest fold
of that race. Ridge weights only the fit (the median imputer and the scaler stay unweighted), the
regression takes one weight per row and both rankers one per race (query group).

- **Names and output.** `half_life` is abbreviated to `h` and comes last among the parameters
  (after `classified`): `xgb_ranker_d2_n50_h24_all`. It is not passed to XGBoost, but it is in the
  `params` of the model metadata and the prediction JSON, for weighted models only. Unweighted
  models keep their names and output, so the JSON needs no `schema_version` bump.
- **Tuned, hardly used.** After tuning only Ridge uses one (48 races, a validation MAE gain of
  0.001): [the second stage](#second-stage-recency-weights).

**Training on classified finishers (`label: classified`).** Every family accepts an optional `label`,
whose only value is `classified`. Retirements, non-starters and disqualifications are about 15% of
the rows, and their official position (a front-row starter who retired is labelled about 18) teaches
the model a back-of-field position that says nothing about pace. With `label: classified` the model
trains only on the classified finishers, with their rank within the race, renumbered 1..k, as the
target. Classified uses the same definition as the
[position score](evaluation.md#position-score): a numeric `position_text` and a status other than
disqualified or excluded (`classified_mask` and `training_rows` in
[common.py](../src/f1_predictor/models/common.py)). The rankers build their label from that rank.

- **Prediction and evaluation are unchanged.** Every driver is still ranked, including those who
  will retire, and the MAE still counts retirements at their official position. Only the training
  rows and their target differ, and they come from earlier races, so nothing leaks.
- **Names and output.** The value is its own name segment before `h`:
  `xgb_ranker_d2_n50_classified_h24_all`, `ridge_a10_classified_all`. It is in the `params` of the
  metadata and prediction JSON for models that use it; other models keep their names and output
  (no `schema_version` bump). The metadata's row count still counts all rows of the training races.

## Tuning and evaluation protocol

All scores come from the same walk-forward backtest as the baselines and the features: each
test race is predicted by a model trained on all earlier races, with `min_train_races = 20`.

- **Validation:** the test races from 2015 (round 2) through 2021, 140 races. On these,
  hyperparameters, feature set and final model are chosen (`run_model_tuning`). The backtest
  gets only the seasons up to and including 2021, which gives exactly the same folds as on all
  data, because features use only earlier races.
- **Holdout:** the test races from 2022 through round 23 of 2026, 115 races, starting with the
  2022 regulation change, scored only after the choice was fixed.
- **Why.** The best of 320 configurations on the races it is reported on gets an overly rosy
  score, so the validation scores of the chosen models are optimistic; the holdout is the honest
  number.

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

**How the grid grew.** It started at depth 2–4 with 100 or 300 trees; depth 1 and 50 trees were added
because the smallest settings won, and it was then not expanded further (the neighbours of the best
configuration are only about 0.02 positions worse, less than the standard error). Later came the
ndcg ranker, the feature sets with the gap to pole and `label: classified` (160 → 320
configurations). The steps are in
[the archive](history/model-experiments.md#how-the-grid-came-to-be-this-way).

**Selection rules**, both on the validation races only:

1. **Hyperparameters** (`select_tuned_models`): per family, the configuration with the lowest
   average MAE. On a tie, the simplest: fewer features, then shallower trees, fewer trees and
   stronger regularization, then the official finish position before `label: classified`, and
   without recency weights before a longer half-life. This rule was fixed before the holdout was
   examined, also for the ndcg ranker. Choosing on the share of correct winners over 140 races
   would mostly select noise (one race is 0.7 percentage points); MAE looks at the whole field.
2. **Final model** (`select_final_model`): of the four chosen configurations, the one with the
   highest average podium overlap (the best top-3 prediction). On a tie, the highest share of
   correct winners decides, then the lowest MAE.

A tuning summary from an older grid (one that lacks configurations of the current grid) is
rejected with an error that says to rerun `f1 tune`.

**About rule 2.** It was first "the family with the lowest validation MAE" and was replaced on
2026-11-24 by the podium rule, because the top 3 is the most important goal of the prediction. The
change came after the holdout had been examined, but the rule uses only validation races and gave
the same final model. The podium overlap is noisy over 140 races: between the four chosen models
it differs by at most 8 places (7 in the tune of 2026-12-09).

## Second stage: recency weights

The grid has no `half_life`. After it, `f1 tune` runs a second stage (`run_half_life_tuning`)
that scores the winner of every family unweighted and with each `half_life` ∈ {12, 24, 48, 96}
(`HALF_LIVES`): 4 families × 5 = 20 configurations plus the baselines, on the same 140 validation
races. It writes `output/backtests/model_tuning_half_life.csv` in the same columns as
`model_tuning.csv`.

- **Selection.** The same rules, applied to the rows of this stage only; on a tie the simplest
  wins: no weights first, then the longer half-life. A stage rather than the grid × half-lives
  (1,600 configurations instead of 20), because searching that much more on the same 140 races
  would mostly fit noise.
- **Outcome (Linux, 2026-12-09).** Only Ridge picks a half-life, `h48`, with a validation MAE of
  3.5643 against 3.5655 unweighted (all five Ridge rows lie within 0.0012), so `config.yaml` has
  `half_life: 48` for Ridge only. For the other families every half-life is worse than no weights,
  and for the regression and the pairwise ranker the stronger the weighting, the worse
  (the pairwise ranker: 3.5156 unweighted, 3.5578 at `h12`). Recency is already in the features
  (form, this season's championship, the qualifying itself) and weighting shrinks the effective
  training set.
- **Not evidence of recency.** Earlier runs disagreed (Windows: every half-life worse; a first
  Linux run: `h48` won for the pairwise ranker). The resets of 2022 and 2026 are in the holdout,
  so whether weighting helps right after a regulation change is unknown.

Result table and follow-ups: [the archive](history/model-experiments.md#second-stage-recency-weights-results-2026-12-09).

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
420 podium places correct, against 292 for Ridge and the regression and 289 for the ndcg ranker,
and it is the only chosen model above the qualifying order itself on the validation races (294
places). It has the settings of the previous final model (`xgb_ranker_d2_n50_all`), trained on
classified finishers only. No configured model uses the gap to pole (`quali_pace`) any more: with
the classified label the best configuration with the gap has a higher MAE than the best one
without it in 7 of the 8 comparisons (family × base feature set).

The choice is in the `model` section of [config.yaml](../config/config.yaml): `tuned` per family
and `final` for the final model. The test `test_configured_models_follow_from_the_selection_rules`
checks that it follows from the rules applied to `output/backtests/model_tuning.csv` and, once it
exists, the [second stage](#second-stage-recency-weights) in `model_tuning_half_life.csv`. Both the
test and `f1 tune` use `select_configured_models`, which also rejects a stage that was not run on
the current winners of the grid.

Across the grid more capacity is worse: with the official label, depth 4 with 300 trees is worse
than the qualifying baseline (3.744 against 3.621 for the regression). Patterns per family,
feature set and `alpha`: [the archive](history/model-experiments.md#patterns-in-the-tuning).

### Training on classified finishers

`label: classified` ([Hyperparameters](#hyperparameters)) doubled the grid and was chosen in all
four families. In pairs of otherwise equal configurations it is better in 12 of 16 for Ridge, 38 of
48 for the regression, 44 of 48 for the pairwise ranker and 23 of 48 for the ndcg ranker (mean
change −0.006, −0.040, −0.039 and +0.005 MAE), but per configuration the gain is within the noise
and for XGBoost it differs between Windows and Linux. It did not carry over to the holdout
([Comparison with the baselines](#comparison-with-the-baselines)). Tables:
[the archive](history/model-experiments.md#training-on-classified-finishers).

## More history (2010–2013)

The seasons 2010–2013 as extra training history were tested on 2026-12-09 and 2026-12-10, on the
validation races only, with the rule fixed in advance: switch only if the re-tuned final model beats
the current one by more than one standard error. 266 of the 320 configurations improved, but not
the best ones: the re-tuned final model had a validation MAE of 3.5597 against 3.5156 (+0.044).
The data keeps starting in 2014 (`backtest.min_train_races: 20`); 2006–2009 is not pursued. Design,
preview, holdout and data notes are in
[the archive](history/model-experiments.md#more-history-20102013).

## Comparison with the baselines

The scores of the models against the baselines; the other documents link here instead of
repeating the figures (only the README repeats a few holdout figures, so update it together with
these tables). The tables show the final state of the 2026 season: the run of 2026-12-09
(`post-race.yml`), on data from 2014 through round 23 of 2026 (Abu Dhabi): 275 races, of which 255
test races and 115 on the holdout. The source is `output/model_comparison.json` (the same figures
are in `output/backtests/model_comparison.csv`). `post-race.yml` updates those files after every
race ([automation.md](automation.md)), so after the next race they are ahead of the tables below.
The model rows come from the Linux runner, like the tuning behind the model choice; a local run on
Windows can differ slightly for the XGBoost models ([Reproducing](#reproducing)).

The validation gain of the classified final model did not carry over to the holdout (+0.016 MAE
against the previously configured model, SE 0.017); the full comparison with the previously
configured models is in
[the archive](history/model-experiments.md#comparison-with-the-baselines-the-tune-of-2026-12-09).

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

The predicted winner of the qualifying baseline is the pole sitter, who won 67 of the 115 holdout
races (58.3%). Ridge and the regression get 66 winners right, the ndcg ranker 63 and the pairwise
ranker 60. The loss lies in the races where a model overrules the pole sitter and only one of the
two is right (the pairwise ranker is right in 5 of those 17 races, the pole sitter in 12), but an
exact McNemar test finds no significant difference for any model (smallest p-value 0.14): no
evidence that the models are worse at picking the winner, and none that they are better. The ndcg
ranker, added to investigate this, follows the pole sitter most often (about 84% of the races by an
approximate count) and has the smallest gain in MAE. The odds do not change the predicted winner.
The per-model table is in [the archive](history/model-experiments.md#winner-versus-pole-sitter).

A separate winner model (logistic regression, nine variants) was tried on the validation races in
December 2026 and not adopted: the best one had a 0.041 higher winner log loss than the odds (SE
0.036, 140 races) ([winner experiment](history/winner-experiment.md)).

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
simulations. A driver can also not be classified (`not_classified_probability` in the JSON, per
driver with `retirement: position`, otherwise the same for every driver).

### Method

Per race, `race_odds` in [odds.py](../src/f1_predictor/models/odds.py) does this:

1. The model that predicts the race (trained on all earlier races) gives each driver a score
   `s` (`score(race)`).
2. Each driver is *not classified* with probability `p_i`: a retirement, non-starter or
   disqualification (`classified_mask` false). Three options (`retirement`):
   - `none`: `p_i = 0`.
   - `recent`: `p_i` is the share of such drivers in the 40 races before this race, the same for
     every driver.
   - `position`: `p_i = clip(level × RR(bucket_i), 0, 1)`
     (`position_not_classified_rates`). `level` is the `recent` share. The bucket is the
     qualifying band of the driver on `quali_position` (never `grid`): P1–3, P4–10, P11 and
     lower, or a bucket of its own when the qualifying position is missing (`QUALI_BANDS`).
     `RR = band_rate / overall` is the relative risk of the bucket over **all** earlier races,
     with `band_rate = (k + 20 · overall) / (n + 20)` for `k` not-classified rows out of `n` in
     the bucket (`RETIREMENT_PRIOR = 20`, about one race field, shrinks small buckets towards
     the overall rate). So the shape (who is at risk) uses much data, while the level follows the
     current era. The bands and the prior are fixed in code and not tuned. Nothing leaks: only
     the labels of earlier races and the `quali_position` of this race are read.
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
  and orders those; whether a driver finishes at all is modelled by `p_i`. Not-classified drivers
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
  12% apart), `T` rounded to 4 significant digits, each with `retirement: none`, `recent` and
  `position`: 63 rows in `output/backtests/odds_tuning.csv`. The rows also carry the diagnostic
  `brier_not_classified`, the Brier score of the not-classified chance itself against who was
  actually not classified; it is not part of the rule.
- **The rule, fixed in advance:** the lowest validation mean Brier score (the mean of the Brier
  scores for win, podium and top 10). On a tie the larger `T`, then the simpler option (order
  `none`, `recent`, `position`). One `T` serves all
  three events, because separate temperatures would break the coherence above. A warning is
  logged if the chosen `m` is at an edge of the grid.
- The choice is copied by hand into the `odds` section of `config/config.yaml`.
  `test_configured_odds_follow_from_the_selection_rules` checks it against the committed
  `odds_tuning.csv`, and that the CSV belongs to the configured final model.
  **The stage tunes the final model that the selection rules give** for the recorded tuning
  CSVs, the model `model.final` must name. `T` is tied to the scale of that model's scores, so
  after a re-tune that changes the final model, copy the temperature together with the model
  choice; `f1 tune --odds-only` (or the Tuning workflow with `odds_only`) reruns only this stage.

**Result (Linux, run `tune.yml` 50500902067).** Final model `xgb_ranker_d2_n50_classified_all`,
σ = 0.3785, 140 validation races. The rule chose m = 0.447, so **`T = 0.1691` with
`retirement: position`**, not at a grid edge (phase 13 had chosen `recent` with `T = 0.1507`).
The best row per option over the whole grid:

| Retirement chance | `T` | Brier win | Brier podium | Brier top 10 | Mean Brier | Winner log loss | Winner probability | `brier_not_classified` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `none` | 0.2129 | 0.03220 | 0.06454 | 0.16470 | 0.087148 | 1.410 | 0.301 | 0.1646 |
| `recent` | 0.1507 | 0.03142 | 0.06379 | 0.15849 | 0.084566 | 1.357 | 0.347 | 0.1372 |
| `position` | 0.1691 | 0.03146 | 0.06421 | 0.15791 | 0.084528 | 1.357 | 0.342 | 0.1356 |

At the chosen `T = 0.1691` the three options score (win / podium / top 10 / mean / log loss):
`position` 0.0315 / 0.0642 / 0.1579 / 0.0845 / 1.357, `recent` 0.0317 / 0.0638 / 0.1585 / 0.0847 /
1.368, `none` 0.0314 / 0.0656 / 0.1665 / 0.0878 / 1.356.

- **The band chance predicts who is not classified better**: `brier_not_classified` falls from
  0.1372 (`recent`) to 0.1356, with 0.1646 for `none`.
- **The gain in mean Brier is noise level**: 0.000038 (0.084528 against 0.084566). A provisional
  Windows run (σ = 0.3744) chose the same `m` (`T = 0.1673`) with the same small margin
  (0.084385 against 0.084414); the XGBoost scores differ slightly between platforms, so only the
  Linux value is configured.
- **The chosen `T` went up** (0.151 to 0.169). A per-driver chance makes the favourites more
  likely to finish, and the larger `T` flattens the order noise again, so most of the extra
  confidence is given back. The gain sits in the top 10; the podium is slightly worse.
- **Why it is adopted anyway:** the rule is fixed in advance and the holdout is only reported
  ([Results](#results)). As in phase 13, the retirement chance matters most for the top-10 odds,
  where whether a driver finishes decides the outcome: `none` is 0.0314 / 0.0656 / 0.1665 at this
  `T`, against 0.0315 / 0.0642 / 0.1579 for `position`.

The odds stage took about 4 min on the runner (21 temperatures × 3 options; about 8.5 min on Windows).

**The likelihood temperature is too flat.** A throwaway check on the validation races (Windows)
fitted `T` by maximum likelihood of the full classified order: 0.267, too flat (favourites given
33% won 59% of the time). The Brier-optimal `T` is about 0.5–0.6 times as large, probably because
the likelihood is dominated by the noisy midfield order, so `T` is chosen on the Brier score of
the events themselves. The same check found that a retirement rate per team came within 0.0003
mean Brier of one shared rate (so it stays unbuilt) and that Gaussian noise gave the same quality.
The rate per qualifying band was built in phase 16 (above): a noise-level gain.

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
| Validation (in-sample for T) | model odds, `position` | 140 | 0.0315 | 0.0642 | 0.1579 | 0.0845 | 1.357 | 0.342 | 0.012 / 0.021 / 0.028 | −0.0048 (0.0009) |
| Validation | model odds, `recent` (phase 13) | 140 | 0.0314 | 0.0638 | 0.1585 | 0.0846 | 1.357 | 0.347 | 0.012 / 0.011 / 0.012 | −0.0048 (0.0009) |
| Validation | `qualifying_lookup` | 140 | 0.0323 | 0.0662 | 0.1697 | 0.0894 | 1.484 | 0.348 | 0.005 / 0.012 / 0.018 | – |
| Holdout 2022–2026 | model odds, `position` | 115 | 0.0286 | 0.0674 | 0.1454 | 0.0805 | 1.203 | 0.369 | 0.010 / 0.020 / 0.024 | −0.0056 (0.0014) |
| Holdout | model odds, `recent` (phase 13) | 115 | 0.0284 | 0.0669 | 0.1461 | 0.0805 | 1.183 | 0.382 | 0.009 / 0.015 / 0.019 | −0.0057 (0.0014) |
| Holdout | `qualifying_lookup` | 115 | 0.0301 | 0.0708 | 0.1575 | 0.0861 | 1.379 | 0.369 | 0.005 / 0.019 / 0.024 | – |
| All 255 | model odds, `position` | 255 | 0.0302 | 0.0657 | 0.1523 | 0.0827 | 1.288 | 0.354 | 0.010 / 0.020 / 0.021 | −0.0052 (0.0008) |
| All 255 | model odds, `recent` (phase 13) | 255 | 0.0301 | 0.0652 | 0.1529 | 0.0827 | 1.278 | 0.363 | 0.010 / 0.012 / 0.012 | −0.0052 (0.0008) |
| All 255 | `qualifying_lookup` | 255 | 0.0313 | 0.0683 | 0.1642 | 0.0879 | 1.436 | 0.358 | 0.003 / 0.011 / 0.011 | – |

Source: `output/backtests/odds_comparison.csv` (Linux runner, `post-race.yml` run 50501663985; the
`recent` rows are those of run 48538592904, no longer in the CSV). The validation row of the model
matches its chosen row in `odds_tuning.csv`, the lookup rows did not change, and the other
backtest CSVs of that run were byte-identical to those on `main`.

- **The model odds still beat the lookup on every Brier score and on the log loss** on the
  validation races and the holdout. On the holdout the gain is −0.0056 mean Brier (SE 0.0014),
  about 4 standard errors, and it did not shrink from validation (−0.0048).
- **`position` against `recent` on the holdout is a wash, not a gain.** The mean Brier is the same
  (0.0805). The top 10 is slightly better (0.1461 to 0.1454); win and podium are slightly worse
  (0.0284 to 0.0286 and 0.0669 to 0.0674), the winner log loss is worse (1.183 to 1.203) and the
  winner probability is lower (0.382 to 0.369). The validation gain of 0.00004 mean Brier did
  not carry over. The option was adopted because the rule fixed in advance chose it; the 2027
  season is the next independent test.
- **Calibration got worse.** The calibration errors of the podium and the top 10 rose on the
  holdout (0.015 to 0.020 and 0.019 to 0.024) and on the validation races (0.011 to 0.021 and
  0.012 to 0.028). On the holdout they are now no better than the lookup's (0.019, 0.024); the
  lookup is also better calibrated on the win (0.005 against 0.010) but much less sharp, as it
  knows only the qualifying position.

**Reliability of the win odds on the holdout** (forecasts in each bin of predicted probability,
mean predicted and observed frequency; the other events and periods are in
`output/backtests/odds_reliability.csv`):

| Predicted win chance | Forecasts | Mean predicted | Observed |
|---|---:|---:|---:|
| 0–2% | 1,692 | 0.003 | 0.001 |
| 2–5% | 202 | 0.033 | 0.015 |
| 5–10% | 133 | 0.070 | 0.045 |
| 10–20% | 125 | 0.142 | 0.144 |
| 20–30% | 65 | 0.250 | 0.277 |
| 30–40% | 41 | 0.346 | 0.366 |
| 40–50% | 34 | 0.457 | 0.500 |
| 50–60% | 41 | 0.545 | 0.659 |
| 60–70% | 9 | 0.639 | 0.889 |
| 70–80% | 2 | 0.716 | 1.000 |

- **Well calibrated in the middle** (10–50%), within what the sample sizes allow.
- **Long shots are slightly too high.** Drivers given 2–10% won less often than that (1.5% against
  3.3% and 4.5% against 7.0%).
- **The strongest favourites are still under-confident.** The 52 forecasts above 50% won about
  71% of the time (37 of 52) against about 57% predicted; in phase 13 it was 72% against 58% for
  58 forecasts. The per-driver retirement chance did not fix this: one retirement rate for
  everyone was therefore not the main cause. The likelier cause is the single `T` for three events
  (see [below](#limitations-of-the-odds)).
- **The podium odds are now over-confident at the top.** In the 0.8–0.9 bin of the podium
  reliability table the 94 forecasts had a mean of 0.858 and an observed frequency of 0.777
  (`output/backtests/odds_reliability.csv`).

### Limitations of the odds

- **Retirements are independent**, also between teammates, and the chance depends only on the
  qualifying band (P1–3, P4–10, P11+ or missing). In the data the not-classified share is 8.8%
  from P1–3, 14.8% from P4–10 and 20.7% from P11 and lower (2014–2021). There is no team factor
  (a rate per team gave no gain in a phase-13 check), no circuit or weather factor, and a first-lap
  crash that takes out both teammates is not modelled.
- **One `T` for three events.** A single temperature keeps the odds coherent but cannot be sharp
  for the win and calibrated for the top 10 at the same time. This is the likely reason why the
  strongest favourites stay under-confident even with a retirement chance per band (a hypothesis;
  it was not tested with separate temperatures).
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
  from 63 candidates on 140 races). The holdout does not have that problem, but the strongest
  favourites are few in its 115 races. The 2027 season is the next independent test.

## Elo rating

A combined driver + team Elo rating ([features.md](features.md#elo)) serves three purposes:

- the feature group `elo`;
- the third baseline `elo` (`EloPredictor` in [models/elo.py](../src/f1_predictor/models/elo.py),
  the order by strength `D + T`, which ignores the qualifying);
- the ratings file `output/elo_ratings.json` for a website ([usage.md](usage.md)).

**Choosing the four numbers.** `f1 tune --elo-only` (`run_elo_tuning` in
[elo_tuning.py](../src/f1_predictor/evaluation/elo_tuning.py)) scores 225 sets on the 140
validation races, as the Elo baseline:

- `K` for drivers and for teams ∈ {8, 16, 32, 64, 128}, reversion for drivers and for teams ∈
  {0, 0.25, 0.5};
- the data is filtered to 2021 first, and the folds are those of `walk_forward_folds`;
- the rule, fixed in advance: the lowest mean MAE, then the smaller numbers;
- the stage writes `output/backtests/elo_tuning.csv`. The choice is copied by hand into
  `features`, and `test_configured_elo_follows_from_the_selection_rules` checks it.

The stage has no XGBoost, so the Linux run gave a byte-identical CSV to the local run. It takes
about 2.5 minutes on a Linux VM with 4 vCPUs (one process). It is not part of a plain `f1 tune`:
run it before the grid, whose feature table uses the configured values.

**Result.** `k_driver` 16, `k_team` 64, `reversion_driver` 0.25, `reversion_team` 0.5. The team
reversion is at the edge of the grid. The surface is flat there (the best MAE is 3.781, 3.772 and
3.768 at a team reversion of 0, 0.25 and 0.5), so the grid stayed as fixed in advance. The car
rating is largely rebuilt every winter; the driver rating carries over.

**The baseline** on the same races as the other baselines (computed locally; the Elo baseline has
no XGBoost):

| Period | Baseline | MAE | Spearman | Winner correct | Podium overlap | Position score | ΔMAE (SE) vs. qualifying |
|---|---|---:|---:|---:|---:|---:|---:|
| Validation (140) | `elo` | 3.768 | 0.608 | 50.0% | 1.957 | 58.0 | +0.147 (0.066) |
| Holdout (115) | `elo` | 3.830 | 0.600 | 44.3% | 1.513 | 52.7 | +0.458 (0.089) |
| Holdout (115) | championship points | 3.945 | 0.577 | 44.3% | 1.635 | 49.9 | +0.573 (0.103) |

The rating alone is clearly worse than the qualifying order and somewhat better than the
championship points on MAE. On the holdout it is worse on the podium (1.51 places a race), probably
because the strong team reversion is slow to catch up with the order of the 2022 and 2026
regulation resets.

**As a feature: not adopted.** The adoption rule was fixed before any result
([archive](history/feature-experiments.md#elo-ratings-elo-2026-12-15)).

- **The feature backtest.** On the validation races Ridge gains 0.030 MAE (SE 0.011).
- **The re-tune.** The Linux re-tune with the feature sets `all_elo` and `upto_championship_elo`
  (480 configurations) chose an Elo set in every family, each with a 0.008–0.028 lower MAE.
- **The final model it would give** is `xgb_ranker_ndcg_d1_n300_classified_all_elo`: equal podium
  overlap, more correct winners. It has a validation MAE of 3.554 against 3.516 for the current
  final model.
- **The rule** asked for a lower MAE by more than one standard error. So the final model, the
  grid (320) and the configured models stay as they are. The group is still built, and the
  baseline is in every backtest.

## Interpretation of the final model

`train_final_model` writes the feature importance of the final model to
`output/backtests/model_feature_importance.csv` (the `f1 train` run of 2026-12-09 on a Windows
laptop, 5,611 rows). The model is fitted on the 4,747 classified rows, so the gain share describes
those rows; the SHAP values are averaged over all 5,611 training rows. A run on Linux can give
slightly different figures.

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
- Correlated features share their importance, so a feature at 0% is not chosen by this small model
  (50 trees of depth 2), which does not prove it is useless.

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
  rows counts all rows of the training races, not only the classified rows the model fits on.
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
uv run f1 tune       # 320 configurations, then the half-life stage and the odds stage
uv run f1 tune --half-life-only   # ~1 min: only the half-life stage, on the recorded grid (plus the odds stage)
uv run f1 tune --odds-only        # ~4 min (Linux): only the odds stage, on the recorded grid and half-life stage
uv run f1 backtest   # ~1 min
uv run f1 train      # seconds
```

`f1 tune --half-life-only` reads `output/backtests/model_tuning.csv` and fails if that file is
missing; `f1 tune --odds-only` also reads `model_tuning_half_life.csv` (and cannot be combined with
`--half-life-only`, which runs the odds stage as well). `f1 tune` runs 4 configurations at the same
time by default (`--power high`: 8); the outcome is the same at every setting
([usage.md](usage.md#parallel-tuning-f1-tune)). Which command writes which file is in
[usage.md](usage.md#output-files).

**Durations of `f1 tune`.** 320 configurations plus the half-life stage take about 18 min at
`--power low` (4 workers × 1 thread) and about 14 min at `--power high` (8 × 1) on the laptop
(estimates), and about 30 min in the Tuning workflow on GitHub (4 vCPUs; the run of 2026-12-09
took 29 min 47 s in total). The odds stage comes on top (about 4 min on the runner).

**Why the committed tuning CSVs come from Linux.** XGBoost results differ between Windows and Linux:
in a comparison run all 144 XGBoost rows of the grid differed, by up to 0.072 MAE, enough to change
the grid winner of two families, while Ridge and the baselines were identical. The automation runs
on Linux, so the committed tuning CSVs come from the manual Tuning workflow `tune.yml` on Linux
([automation.md](automation.md#tuning-on-linux-tuneyml)); tuning, backtests and predictions then
agree. A local run on Windows can differ slightly for the XGBoost models.

The outcomes are deterministic on one machine: repeated runs of `run_model_backtest` and
`f1 backtest` gave byte-identical CSVs. Between Windows and Linux the XGBoost models rank some
races differently ([automation.md](automation.md#when-a-commit-happens)); the baselines and Ridge
give the same results on both. Because tuning and model rows come from the same runner, the
validation rows of `output/model_comparison.json` equal their rows in
`model_tuning_half_life.csv`.

**Threads and GPU.** Every command except `f1 tune` (above) trains XGBoost with 4 threads (the
runtime argument `threads`);
this does not change the predictions and a whole backtest is not faster with all 20 threads. The
GPU is not faster for data this small, gives other orders and does not exist on GitHub Actions, so
it is not used. Measurements and earlier durations:
[the archive](history/model-experiments.md#reproducing-durations-cpu-load-gpu-and-checks).

## Limitations

- **The holdout is not entirely untouched.** The feature groups were assessed in the experiment log
  on all races, including 2022 and later (`upto_championship`, used by Ridge and the regression,
  comes from that analysis); the ndcg ranker was added after the winner problem had been seen on
  all races; the gap to pole was first measured on all races before its feature sets joined the
  grid; and the phase of 2026-12-09 (team lineage, `label: classified`, Linux tuning) was designed
  after the holdout results of the earlier configuration were known. The choices themselves were
  made on the validation races only.
- **The search was repeated.** The grid was expanded several times (ndcg family, feature sets with
  the gap, the classified label; now 320 configurations). That happened only on validation races,
  but more searching makes the validation scores of the chosen models more optimistic. The last
  doubling shows it: the final model gained 0.039 positions of MAE per race on the validation
  races against the previously configured model and lost 0.016 on the holdout
  ([Comparison](#comparison-with-the-baselines)).
- **Small differences.** The differences between models (0.01–0.04 positions of MAE, excluding
  the ndcg ranker) are of the order of their standard error (0.02–0.03).
- **Platform.** Tuning, backtests and automation all run on Linux, so their scores match. A
  local run on Windows still differs for the XGBoost models, by up to 0.072 MAE per configuration
  in the comparison run ([Reproducing](#reproducing)). Ridge and the baselines are identical on
  both. Committed numbers should not be compared with a local Windows run.
- **Training and hyperparameters.**
  - Each model trains on all races since 2014, straight through the regulation changes of 2022 and
    2026. Recency weights were tuned ([second stage](#second-stage-recency-weights)) and extra
    history from 2010 was tested ([More history](#more-history-20102013)); neither gave a clear
    gain. The validation races (2015–2021) contain only the 2017 regulation change, so they may
    understate the benefit of weighting.
  - A short half-life also acts as extra regularization (the total weight is about
    1.44 × `half_life` races), so a gain from it is not purely a recency effect.
  - With `label: classified` the models do not see retirements, non-starters and
    disqualifications in training, so their predictions say nothing about who will not finish;
    the MAE still counts those drivers at their official position.
  - There is no early stopping; the number of trees is fixed by the tuning.
- **Interpretation.** In-sample, for one model trained on all data.
- **Odds.** One temperature for three events and a retirement chance that depends only on the
  qualifying band; see [Limitations of the odds](#limitations-of-the-odds).
- **Features.** All limitations of the features also apply here
  ([features.md](features.md#limitations)): no weather, strategy or late grid penalties.
- **Late qualifying times.** Jolpica has no qualifying times for 2025 round 6, so the gap is NaN in
  that race. Those of 2026 round 22 were missing at first and came later. No configured model uses
  the gap, but if times are missing when a model with the gap predicts live and appear later, the
  prediction and the backtest of that race differ; check this before such a model is configured
  again.

## Next steps

- **A separate winner prediction** was tried and not adopted
  ([winner experiment](history/winner-experiment.md)). The odds do not change the predicted winner.
- **Rain in the odds** was tried and not pursued: even with perfect knowledge of which races were
  wet, a temperature of their own did not improve the odds of the 17 wet validation races
  ([rain experiment](history/rain-experiment.md)).
- **Sharper odds at the top**, if the strongest favourites stay under-confident
  ([Odds](#odds-monte-carlo)). A retirement chance per qualifying band was built in phase 16 and
  gave a noise-level validation gain and none on the holdout; a rate per team gave nothing in
  phase 13. What remains is the single `T`: a separate `T` per event (which breaks the coherence
  win ≤ podium ≤ top 10) or an extra sharpness parameter for the top. Either must be chosen on the
  validation races only, with a retune of `T`, and judged on the 2027 season.
- **Recency weights after a reset.** Every full `f1 tune` includes the half-life stage, so rerun it
  after a change to the grid or the features; whether weighting helps right after a regulation change can only be
  answered once a later reset falls in the validation period ([second
  stage](#second-stage-recency-weights)).
- **Done:** team lineage
  ([archive](history/feature-experiments.md#team-lineage-team_form-2026-12-09)), the gap to pole (no
  gain; no configured model uses it) and 2010–2013 as extra history (no gain,
  [More history](#more-history-20102013)), and the automation: the next race is determined
  automatically and predicted after each qualifying, and `f1 evaluate` places the prediction next to
  the result ([automation.md](automation.md)).
- **The next independent test is the 2027 season.** Judge the final model on new races, not on a
  further re-tune against the holdout.
