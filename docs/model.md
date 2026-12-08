# The model

This page describes the models that predict the race result after qualifying and before the
race: which variants there are, how the hyperparameters and the final model were chosen, how
they score against the baselines, and how to read the interpretation. The features are in
[features.md](features.md), the backtest and metric rules in [evaluation.md](evaluation.md).

## Summary

The scores of the models against the baselines are in one place, in
[Comparison with the baselines](#comparison-with-the-baselines). Below is what follows from
them, in words. The figures are those of the final state of the 2026 season (run of 2026-12-07).

- Four models were tuned on the test races of 2015–2021 and then scored on a holdout of 2022
  and later: Ridge, XGBoost regression, an XGBoost ranker with `rank:pairwise` and an XGBoost
  ranker with `rank:ndcg`.
- **Final model.** The final model is the chosen model with the best average top-3 prediction
  (podium overlap) on the validation races of the tuning run: the pairwise ranker. Ridge scores
  equally high there, but the ranker predicts the correct winner more often.
- **Top 3.** On the holdout the final model predicts the most podium places correctly of all
  models: on average 2.05 of the 3, against 1.92 for the qualifying order. Its lead over the
  other models is small.
- **Order.** Ridge, the regression and the pairwise ranker beat the qualifying baseline on MAE,
  Spearman, podium and top-10 overlap, but modestly. The final model improves the MAE by 0.098
  positions; Ridge does best, with 0.128.
- **Winner.** No model predicts the winner correctly more often than the rule "the pole sitter
  wins". Ridge ties it (67 of 115 races) and the ndcg ranker comes close; the regression and
  the pairwise ranker stay behind.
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
- **Holdout:** the test races from 2022 through round 23 of 2026, 115 races, starting with the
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
   nevertheless not expanded further. The neighbors (depth 2 with 100 trees, depth 1 with 300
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

The full summary per configuration is in `output/backtests/model_tuning.csv`.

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

The validation rows of the XGBoost models in `output/model_comparison.json` (Linux runner) differ
slightly from this tuning run (Windows); the model choice was made on the tuning run, following
the rules in `select_final_model`.

The choice is in the `model` section of [config.yaml](../config/config.yaml): `tuned` per family
and `final` for the final model. The test `test_configured_models_follow_from_the_selection_rules`
applies the rules to `output/backtests/model_tuning.csv` and checks that the configuration follows
from them.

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
of repeating the figures. The tables show the final state of the 2026 season: the run of
2026-12-07, on data from 2014 through round 23 of 2026 (Abu Dhabi): 275 races, of which 255 test
races and 115 on the holdout. The source is `output/model_comparison.json` (with the same
figures in `output/backtests/model_comparison.csv`). `post-race.yml` updates those files after
every race ([automation.md](automation.md)), so after the next race they are ahead of the tables
below. The model rows come from the Linux runner of that workflow. The Windows tuning run behind
the model choice, or a local run, can differ slightly for the XGBoost models (see "Linux and
Windows differ for XGBoost" in [automation.md](automation.md#when-a-commit-happens)).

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
| Ridge | 3.243 | 0.683 | 58.3% | 1.991 | 7.930 | 62.0 | −0.128 (0.046) | 51% / 37% |
| XGBoost regression | 3.281 | 0.676 | 53.0% | 2.017 | 7.904 | 61.7 | −0.091 (0.050) | 51% / 44% |
| XGBoost ranker pairwise (final model) | 3.274 | 0.675 | 52.2% | 2.052 | 7.904 | 61.9 | −0.098 (0.049) | 53% / 41% |
| XGBoost ranker ndcg | 3.384 | 0.660 | 56.5% | 2.000 | 7.896 | 59.9 | +0.012 (0.059) | 48% / 49% |

For comparison with the score block in the README: on the holdout the final model averages 61.9
points and the qualifying order 58.6. A single race can deviate strongly from that; only over a
season does the average say something.

Paired against Ridge on the holdout:

| Model | ΔMAE (SE) vs. Ridge |
|---|---:|
| XGBoost regression | +0.038 (0.026) |
| pairwise ranker | +0.030 (0.026) |
| ndcg ranker | +0.140 (0.035) |

**All 255 test races (2015–2026), comparable with the baseline and feature backtests**

| Model | MAE | Spearman | Winner correct | Podium overlap | Top-10 overlap | Position score | ΔMAE (SE) | Better/worse |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Baseline qualifying position | 3.509 | 0.638 | 55.7% | 2.020 | 7.655 | 59.8 | – | – |
| Baseline championship points | 3.994 | 0.564 | 41.2% | 1.761 | 7.278 | 51.4 | +0.486 (0.067) | 31% / 65% |
| Ridge | 3.425 | 0.658 | 53.3% | 2.043 | 7.804 | 62.5 | −0.084 (0.029) | 50% / 38% |
| XGBoost regression | 3.430 | 0.656 | 52.5% | 2.016 | 7.800 | 62.7 | −0.079 (0.033) | 51% / 44% |
| XGBoost ranker pairwise (final model) | 3.428 | 0.656 | 54.1% | 2.063 | 7.780 | 62.7 | −0.081 (0.030) | 51% / 42% |
| XGBoost ranker ndcg | 3.490 | 0.645 | 55.3% | 2.035 | 7.757 | 60.6 | −0.019 (0.037) | 52% / 44% |

The validation period separately is in `output/backtests/model_comparison.csv`
(`period = validation`). `output/backtests/model_tuning.csv` does not yet have a `position_score`
column: it will only appear at the next `f1 tune`. The selection rules do not use the position
score.

## Winner versus pole sitter

The predicted winner of the qualifying baseline is the pole sitter. On the holdout the pole
sitter won 67 of the 115 races (58.3%). Per model, from the same walk-forward folds:

| Model | Winner correct | Picks the pole sitter | Picks someone else: model right / pole sitter right | McNemar p |
|---|---:|---:|---:|---:|
| Ridge | 58.3% | 60% (69 races) | 17 / 17 | 1.00 |
| XGBoost regression | 53.0% | 64% (74 races)* | 13 / 19 | 0.38 |
| XGBoost ranker pairwise | 52.2% | 74% (85 races)* | 5 / 12 | 0.14 |
| XGBoost ranker ndcg | 56.5% | 79% (91 races)* | 7 / 9 | 0.80 |

"Picks the pole sitter" comes from a refit of every fold on Windows, because the CSV does not
store the predicted winner; the other columns come from `output/backtests/backtest_models.csv`
(Linux runner). \* For the XGBoost models the refit differs from the CSV in the winner hit of a
few holdout races (1 for the regression, 2 for each ranker), so these shares are approximate;
Ridge is identical on both platforms.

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

The picks come from a refit of the folds on Windows. For each of these six races the winner hit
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
   about half of the races and worse in fewer. Only Ridge's difference is clearly larger than
   two standard errors (2.78); that of the pairwise ranker is borderline (1.99) and that of the
   regression is not (1.82). The MAE of the ndcg ranker is slightly worse than that of the
   baseline (+0.012).
2. **For no model is the winner prediction better than "the pole sitter wins".** Ridge ties it
   (67 of 115 races) and the ndcg ranker comes close (65); the regression (61) and the pairwise
   ranker (60) stay behind. The ndcg ranker gets there only by following the pole sitter more
   often, and in doing so loses the gain on the rest of the field. The `rank:ndcg` objective is
   therefore not an improvement as final model.
3. **The final model is the best on the holdout in podium overlap, but not in MAE or winners.**
   - **Top 3:** it predicts the most podium places correctly of all models, which is what it was
     chosen on (on the validation races): 236 of the 345 on the holdout (2.052 per race). The
     regression gets 232, the ndcg ranker 230, Ridge 229 and the qualifying order 221. Only the
     gain over the qualifying order (+0.130 per race, SE 0.047) is larger than two standard
     errors, the lead over the other models is not.
   - **Order:** Ridge has a lower MAE (3.243 against 3.274) and also the best Spearman, top-10
     overlap and position score, while the ranker was better on the validation races. The MAE
     difference is 0.030 (SE 0.026): within the noise.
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
uv run f1 tune       # ~45 min
uv run f1 backtest   # ~1 min
uv run f1 train      # seconds
```

Which command writes which file is in [usage.md](usage.md#output-files).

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
  expected without `subsample`. About 4 threads is faster here and leaves the rest of the
  machine free during `f1 tune`; that is on the
  [backlog](../F1-prediction-model-roadmap.md#backlog-optional-no-fixed-order).
- The GPU is not faster for data this small, and for three of the four configurations it gives
  a different order than the CPU. GitHub Actions has no GPU either, so the automation could not
  reproduce a GPU run. The project therefore does not use the GPU. Ridge (scikit-learn) and the
  feature building run on the CPU anyway.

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
- **The search was repeated.** The grid was expanded after the first run, and the ndcg family was
  added later. That happened only on validation races, but more searching makes the validation
  scores of the chosen models more optimistic.
- **Small differences.** The differences between models (0.01–0.04 positions of MAE, excluding
  the ndcg ranker) are of the same order as their standard error (0.02–0.03), and the gain per
  race varies strongly.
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
