# The model

This page describes the models that predict the race result after qualifying and before the
race: which variants there are, how the hyperparameters and the final model were chosen, how
they score against the baselines, and how to read the interpretation. The features are in
[features.md](features.md), the backtest and metric rules in [evaluation.md](evaluation.md).

## Summary

The scores of the models against the baselines are in one place, in
[Comparison with the baselines](#comparison-with-the-baselines). Below is what follows from
them, in words.

- Four models were tuned on the test races of 2015–2021 and then scored on a holdout of 2022
  and later: Ridge, XGBoost regression, an XGBoost ranker with `rank:pairwise` and an XGBoost
  ranker with `rank:ndcg`.
- **Final model.** The final model is the chosen model with the best average top-3 prediction
  (podium overlap) on the validation races: the pairwise ranker. Ridge scores equally high
  there, but the ranker predicts the correct winner more often.
- **Top 3.** On the holdout the final model predicts on average slightly more podium places
  correctly than the qualifying order.
- **Order.** Ridge, the regression and the pairwise ranker beat the qualifying baseline on MAE,
  Spearman, podium and top-10 overlap, but modestly. The final model improves the MAE slightly;
  Ridge does best.
- **Winner.** No model predicts the winner correctly more often than the rule "the pole sitter
  wins". Ridge and the ndcg ranker come closest; the pairwise ranker stays behind.
- **ndcg.** The ndcg ranker gets its winner score by more often simply picking the pole sitter.
  In doing so it loses the gain on the rest of the order: its MAE equals that of the baseline.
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
- **Labels.** The official classification is also used for retirements, as in the metrics.
- **Feature sets.** `all` uses all 17 features. `upto_championship` uses the 13 features from
  the groups that improved the Ridge backtest in the [experiment log](features.md#experiment-log)
  (`starting_position`, `driver_form`, `team_form`, `championship`).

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

## Tuning and evaluation protocol

All scores come from the same walk-forward backtest as the baselines and the features: each
test race is predicted by a model trained on all earlier races, with `min_train_races = 20`.

- **Validation:** the test races from 2015 (round 2) through 2021, 140 races. On these,
  hyperparameters, feature set and final model are chosen (`run_model_tuning`). The backtest
  gets only the seasons up to and including 2021. That gives exactly the same folds as on all
  data, because features use only earlier races; this was also recalculated as a check.
- **Holdout:** the test races from 2022 through round 21 of 2026, 113 races, starting with the
  2022 regulation change. The holdout was only scored after the choice was fixed.
- **Why.** Whoever picks the best of 80 configurations on the same races they report on gets an
  overly rosy score. The validation scores of the chosen models are therefore optimistic; the
  holdout is the honest number.

**Grid** (`tuning_candidates` in
[model_selection.py](../src/f1_predictor/evaluation/model_selection.py)), each with both feature
sets:

| Family | Parameters | Configurations |
|---|---|---:|
| Ridge | `alpha` ∈ {0.1, 1, 10, 100} | 8 |
| XGBoost regression | `max_depth` ∈ {1, 2, 3, 4} × `n_estimators` ∈ {50, 100, 300} | 24 |
| XGBoost ranker (pairwise) | same | 24 |
| XGBoost ranker (ndcg) | same | 24 |

**How the grid came to be this way**

1. The original grid had `max_depth` ∈ {2, 3, 4} and `n_estimators` ∈ {100, 300}. In that first
   run, for the regression and the pairwise ranker the smallest settings (depth 2, 100 trees)
   were best, at the edge of the grid. Therefore depth 1 and 50 trees were added and the whole
   grid was run again; this used validation races only.
2. In that second run the best pairwise ranker is again on an edge (50 trees). The grid was
   nevertheless not expanded further. The neighbours (depth 2 with 100 trees, depth 1 with 300
   trees) are only about 0.02 positions worse, much less than the standard error. Searching even
   more on the same 140 races would mostly fit noise.
3. The ndcg ranker was then added as a fourth family on the same grid, and the whole grid was run
   again. The 56 existing configurations gave exactly the same scores.

**Selection rules**, both on the validation races only:

1. **Hyperparameters** (`select_tuned_models`): per family, the configuration with the lowest
   average MAE. On a tie, the simplest: fewer features, then shallower trees, fewer trees and
   stronger regularization. This rule was fixed before the holdout was examined, also for the
   ndcg ranker. Choosing on the share of correct winners over 140 races would mostly select
   noise: one race is 0.7 percentage points. MAE looks at the whole field and is more stable.
2. **Final model** (`select_final_model`): of the four chosen configurations, the one with the
   highest average podium overlap (the best top-3 prediction). On a tie, the highest share of
   correct winners decides, then the lowest MAE.

**About rule 2.** It was first "the family with the lowest validation MAE". On 2026-11-24 it was
replaced by the podium rule, because the top 3 is the most important goal of the prediction.

- The change came after the holdout had been examined, but the rule uses only validation races.
- The old and the new rule give the same final model.
- The podium overlap is also noisy over 140 races: between the four models it differs by at most
  8 podium places, and Ridge and the pairwise ranker end exactly equal.

## Tuning result

The full summary per configuration is in `output/model_tuning.csv`.

| Family | Chosen | Validation MAE | ΔMAE (SE) vs. qualifying | Podium overlap | Winner correct |
|---|---|---:|---:|---:|---:|
| Baseline qualifying position | – | 3.621 | – | 2.100 | 53.6% |
| Ridge | `ridge_a10_upto_championship` | 3.574 | −0.048 (0.036) | **2.086** | 49.3% |
| XGBoost regression | `xgb_regressor_d2_n100_all` | 3.562 | −0.059 (0.043) | 2.029 | 50.7% |
| XGBoost ranker (pairwise) | `xgb_ranker_d2_n50_all` | 3.533 | −0.088 (0.037) | **2.086** | **53.6%** |
| XGBoost ranker (ndcg) | `xgb_ranker_ndcg_d1_n300_all` | 3.577 | −0.045 (0.046) | 2.071 | 52.9% |

Final model: **`xgb_ranker_d2_n50_all`**. Ridge and the pairwise ranker have the same podium
overlap (292 of the 420 podium places correct). The ranker picks the correct winner more often
(75 vs. 69 races) and so wins the tie.

On the validation races no model is better in the top 3 than the qualifying order itself
(2.100). On the holdout all four are (see below).

The choice is in the `model` section of [config.yaml](../config/config.yaml): `tuned` per family
and `final` for the final model. The test `test_configured_models_follow_from_the_selection_rules`
applies the rules to `output/model_tuning.csv` and checks that the configuration follows from
them.

**Patterns in the tuning**

- **More capacity is worse**, for the regression and the pairwise ranker. From depth 2 onward the
  validation MAE gets almost always worse with deeper and more trees; depth 4 with 300 trees is
  worse than the qualifying baseline. Stumps (depth 1) are slightly less good than depth 2. With
  about 5000 rows and a noisy label, trees overfit quickly, and there is little non-linear
  signal on top of what Ridge already captures.
- **The ndcg ranker learns more slowly.** Its MAE improves at every depth with more trees, and
  the best configuration has 300 trees, the edge of the grid. With more trees or a higher
  `learning_rate` the MAE may still drop slightly; this was not investigated further.
- **Winner per family.** Averaged over all 24 configurations, the ndcg ranker has the highest
  share of correct winners on the validation races (54.0%, against 53.1% for the pairwise
  ranker, 50.7% for Ridge and 47.0% for the regression). That is barely more than the 53.6% of
  the qualifying baseline, less than one race in 140.
- **Feature sets.** Ridge does better with the 13 features of `upto_championship`; the tree
  models choose `all`, but the difference is small (0.002–0.02).
- **Ridge regularization.** `alpha = 10` is best and lies within the grid.

## Comparison with the baselines

Here are the scores of the models against the baselines; the other documents link here instead
of repeating the figures. The tables are a snapshot of the 2026-11-24 run, on data from 2014
through round 21 of 2026: 273 races, of which 253 test races and 113 on the holdout. The source
is `output/model_comparison.json` (with the same figures in `output/model_comparison.csv`):
`post-race.yml` updates those files after every race ([automation.md](automation.md)), so they
are ahead of the tables below.

All models and baselines come from one `run_model_backtest` call, so they run on exactly the
same races; the baseline scores are the same as in `output/backtest_baselines.csv`. ΔMAE is the
average difference per race with the qualifying baseline (paired), with the standard error in
brackets; negative is better. "Better/worse" is the share of races with a lower or higher MAE
than the qualifying baseline. The position score (0–100, higher is better) counts only
classified drivers; see [evaluation.md](evaluation.md#position-score). That column was added
later (November 2026), calculated on the same 253 races with the same code and data: the other
columns came back exactly in that run.

**Holdout 2022–2026 (113 races): the fair comparison**

| Model | MAE | Spearman | Winner correct | Podium overlap | Top-10 overlap | Position score | ΔMAE (SE) | Better/worse |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Baseline qualifying position | 3.388 | 0.655 | 59.3% | 1.929 | 7.788 | 58.3 | – | – |
| Baseline championship points | 3.971 | 0.573 | 44.2% | 1.637 | 7.451 | 49.4 | +0.583 (0.105) | 27% / 69% |
| Ridge | 3.260 | 0.680 | 58.4% | 1.991 | 7.920 | 61.7 | −0.128 (0.047) | 50% / 37% |
| XGBoost regression | 3.300 | 0.674 | 52.2% | 2.035 | 7.885 | 61.6 | −0.088 (0.050) | 50% / 44% |
| XGBoost ranker pairwise (final model) | 3.306 | 0.672 | 54.0% | 2.018 | 7.876 | 61.5 | −0.082 (0.051) | 50% / 41% |
| XGBoost ranker ndcg | 3.381 | 0.660 | 58.4% | 2.035 | 7.841 | 59.9 | −0.007 (0.060) | 49% / 47% |

For comparison with the score block in the README: on the holdout the final model averages 61.5
points and the qualifying order 58.3. One race deviates strongly from that; only over a season
does the average say something.

Paired against Ridge on the holdout:

| Model | ΔMAE (SE) vs. Ridge |
|---|---:|
| XGBoost regression | +0.041 (0.026) |
| pairwise ranker | +0.046 (0.028) |
| ndcg ranker | +0.122 (0.033) |

**All 253 test races (2015–2026), comparable with the baseline and feature backtests**

| Model | MAE | Spearman | Winner correct | Podium overlap | Top-10 overlap | Position score | ΔMAE (SE) | Better/worse |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Baseline qualifying position | 3.517 | 0.637 | 56.1% | 2.024 | 7.648 | 59.7 | – | – |
| Baseline championship points | 4.006 | 0.561 | 41.1% | 1.763 | 7.265 | 51.2 | +0.489 (0.067) | 31% / 66% |
| Ridge | 3.433 | 0.656 | 53.4% | 2.043 | 7.798 | 62.3 | −0.084 (0.029) | 50% / 39% |
| XGBoost regression | 3.445 | 0.655 | 51.4% | 2.032 | 7.783 | 62.4 | −0.072 (0.032) | 49% / 45% |
| XGBoost ranker pairwise (final model) | 3.432 | 0.656 | 53.8% | 2.055 | 7.775 | 62.6 | −0.085 (0.031) | 50% / 42% |
| XGBoost ranker ndcg | 3.490 | 0.645 | 55.3% | 2.055 | 7.711 | 60.4 | −0.028 (0.037) | 51% / 44% |

The validation period separately is in `output/model_comparison.csv` (`period = validation`).
`output/model_tuning.csv` does not yet have a `position_score` column: it will only appear at the
next `f1 tune`. The selection rules do not use the position score.

## Winner versus pole sitter

The predicted winner of the qualifying baseline is the pole sitter. On the holdout the pole
sitter won 67 of the 113 races (59.3%). Per model, from the same walk-forward folds:

| Model | Winner correct | Picks the pole sitter | Picks someone else: model right / pole sitter right | McNemar p |
|---|---:|---:|---:|---:|
| Ridge | 58.4% | 61% (69 races) | 16 / 17 | 1.00 |
| XGBoost regression | 52.2% | 65% (74 races) | 11 / 19 | 0.20 |
| XGBoost ranker pairwise | 54.0% | 75% (85 races) | 6 / 12 | 0.24 |
| XGBoost ranker ndcg | 58.4% | 81% (91 races) | 7 / 8 | 1.00 |

- **Where it goes wrong.** The loss lies entirely in the races where a model overrules the pole
  sitter. Typical cases are picking Verstappen over another pole sitter in 2022–2024 (based on
  form), and picking Norris or Piastri over a Verstappen pole in 2025.
- **What ndcg does.** The ndcg ranker follows the pole sitter more often (81% vs. 75%) and
  overrules more sparingly. That brings the winner percentage back to the level of the baseline,
  but not above it.
- **Significance.** The McNemar test compares only the races in which model and pole sitter
  differ. None of the differences is significant: there is no evidence that the models are worse
  at picking the winner, but also none that they are better.

## New races as an independent test

The 2026 races of rounds 18–21 (United States, Mexico City, Brazil, Las Vegas) were fetched after
the model choice and so were not part of the selection at all.

| Round | Pole sitter | Winner | Pairwise ranker | ndcg ranker | Ridge |
|---|---|---|---|---|---|
| 18 United States | antonelli | antonelli | antonelli | antonelli | antonelli |
| 19 Mexico City | hamilton | max_verstappen | hamilton | hamilton | max_verstappen |
| 20 Brazil | norris | norris | antonelli | antonelli | antonelli |
| 21 Las Vegas | antonelli | max_verstappen | antonelli | antonelli | max_verstappen |

- **MAE.** Averaged over these four races: qualifying baseline 3.73; Ridge, the regression and
  the pairwise ranker all three 3.23; ndcg ranker 3.34.
- **Winner.** The pole sitter won 2 of the 4 races; Ridge picked 3 correctly, both rankers 1.
- **Reading it.** Four races are an anecdote, not evidence.

## Conclusions

1. **The models beat the starting order on the ordering, but modestly.** On the holdout the MAE
   of Ridge, the regression and the pairwise ranker is lower than that of the qualifying
   baseline, and Spearman, podium and top-10 overlap are higher. Per race, a model is better in
   about half of the races and worse in fewer. Only Ridge's difference is larger than two
   standard errors.
2. **For no model is the winner prediction better than "the pole sitter wins".** The ndcg ranker
   closes the gap with the pairwise ranker on winners, but only by following the pole sitter more
   often, and in doing so loses the gain on the rest of the field. The `rank:ndcg` objective is
   therefore not an improvement as final model.
3. **The final model is not the best on the holdout.**
   - **Top 3:** on average it predicts more podium places correctly than the qualifying order,
     but slightly fewer than the regression and the ndcg ranker (a few podium places over the
     whole holdout).
   - **Order:** Ridge has a lower MAE, while the ranker was better on the validation races.
   - **Why the choice stays:** such reversals fit models that are nearly equivalent, between
     which the selection mostly picks up noise. Switching the final model now based on the
     holdout would take away the holdout's independence.
4. **What this means.** According to the roadmap, a model that slightly beats the starting grid
   is already a good result. Anyone who later still picks a different model based on the holdout
   makes a decision influenced by the holdout. Examples are the regression or the ndcg ranker for
   the top 3, or Ridge for the whole order. From then on, only new races are still an
   independent test.

These are historical backtest scores, not a guarantee for future races.

## Interpretation of the final model

`train_final_model` writes the feature importance of the final model to
`output/model_feature_importance.csv`, computed on all training rows (5567 rows, 2014 through
2026 round 21).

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
- `output/model_feature_importance.csv`: the interpretation above.

`output/models/` is in `.gitignore`: the model is binary and can be rebuilt with one command.
Joblib files are pickles. Only load files you created yourself, with the same XGBoost and
scikit-learn versions as in the metadata.

For a prediction, this saved model is not needed: `f1 predict` retrains the final model each time
on all races before the requested race (a few seconds). That way a prediction is identical to
that race in the backtest, also for a race that has already been run. See [usage.md](usage.md).

## Reproducing

```powershell
uv run f1 fetch      # refreshes the current season
uv run f1 tune       # ~45 min
uv run f1 backtest   # ~1 min
uv run f1 train      # seconds
```

Which command writes which file is in [usage.md](usage.md#output-files).

The outcomes are deterministic: two runs of `run_model_backtest` gave byte-identical CSVs. After
the switch to `config.yaml` (instead of constants in the code), `f1 backtest` again gave
byte-identical CSVs for all three suites. Checks performed on the 2026-11-24 run:

- the baseline rows in `backtest_models.csv` are identical to `backtest_baselines.csv`;
- the validation scores of the chosen models are identical to their row in `model_tuning.csv`;
- after fetching rounds 18–21 of 2026, rounds 1–17 and all validation scores are unchanged;
- the saved model gives the same predictions after reloading.

The winner analysis above comes from a separate analysis on the same folds; it is not included as
a function in the package.

## Limitations

- **The holdout is not entirely untouched.**
  - The feature groups were assessed in the experiment log on all races, including 2022 and
    later. The feature set `upto_championship` (which Ridge uses) comes from that analysis, which
    may slightly favor Ridge on the holdout.
  - The ndcg ranker was added after the winner problem had been seen on all races (experiment
    log) and on the holdout.
- **The search was repeated.** The grid was expanded after the first run, and the ndcg family was
  added later. That happened only on validation races, but more searching makes the validation
  scores of the chosen models more optimistic.
- **Small differences.** The differences between models (0.04–0.05 positions, excluding the ndcg
  ranker) are of the same order as their standard error, and the gain per race varies strongly.
- **Training and hyperparameters.**
  - Each model trains on all races since 2014, without greater weight for recent seasons and
    straight through the regulation changes of 2022 and 2026.
  - There is no early stopping; the number of trees is fixed by the tuning.
  - The ndcg ranker may still not have had enough trees within the grid.
- **Interpretation.** The interpretation is in-sample and describes one model, trained on all
  data.
- **Features.** All limitations of the features also apply here (see
  [features.md](features.md#limitations)): no qualifying times, weather, strategy or late grid
  penalties, and no linking of team IDs on name changes.

## Next steps

- **A separate winner prediction**, if the winner remains important. For example a classifier on
  "wins this race" with probabilities per driver, or a rule that keeps the pole sitter in P1
  unless the model picks someone else by a large margin. That must likewise be tuned on the
  validation races.
- **Weigh recent races more heavily** (sample weights with a half-life), because of regulation
  changes.
- **Stronger features:** qualifying times (gap to pole) and linking team IDs across name changes.
- **Automation (done):** the next race is determined automatically and predicted after each
  qualifying; after the race `f1 evaluate` places the prediction next to the result
  ([automation.md](automation.md)).
