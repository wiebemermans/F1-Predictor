# Baselines and walk-forward backtest

## Prediction moment and input

The prediction is meant for after qualifying and before the race. The first baseline uses
`quali_position`, because the current parquet data does not contain qualifying times. `grid` is
the actual starting position and can include grid penalties; that baseline belongs to a different
prediction moment and is not mixed with the qualifying baseline.

The result of the test race is used only as an evaluation label (`finish_position`). The
championship baseline uses exclusively `points` and `sprint_points` from earlier races of the same
season. The standings are rebuilt from scratch at the start of each season. Ties on points are not
broken with the official countback rules.

## Baselines and tie-breaks

- `QualifyingPositionBaseline`: a lower qualifying position predicts a higher final rank. Missing
  positions go to the back. Equal positions are sorted alphabetically by `driver_id`.
- `ChampionshipPointsBaseline`: more earlier race plus sprint points predicts a higher final rank.
  A driver without points in that season gets zero; equal points are sorted alphabetically by
  `driver_id`.

Both predictors provide `fit(train).predict(race)` and return, per input row, a unique predicted
rank from 1 up to and including the number of participants.

## Metrics

`score_race` reports per race:

- `mae_positions`: average absolute deviation of the predicted rank from the official
  `finish_position`; lower is better.
- `spearman`: Spearman correlation between predicted rank and finishing position; higher is
  better. Equal official positions get the standard average rank. With one participant the
  correlation is undefined and is reported as empty (`None`).
- `winner_hit`: 1 if the predicted and official winner match, otherwise 0. With equal winner
  positions, `driver_id` determines the order.
- `podium_overlap`: number of shared drivers in the predicted and official podium (0–3).
- `top10_overlap`: number of shared drivers in the predicted and official top 10; with fewer than
  ten participants the overlap is at most the number of participants.
- `position_score`: the position score from 0 to 100 (higher is better), over the classified
  drivers only; see [Position score](#position-score).

Except for `position_score`, the official finishing position is also used for retirements. The
evaluation requires a unique, finite predicted ranking, a valid finishing position for every
driver, and the columns `position_text` and `status` (for the position score).

## Position score

One number per race that says how good the predicted order was, also when a driver is not in the
right place: the further off, the more points it costs.

```text
position_score  = 100 × (1 − MAE / MAE_random)
MAE_random      = (k² − 1) / (3k)
```

- **MAE** is the average distance between the predicted and the actual place, over the k
  classified drivers. An exact place scores 0, two places off scores 2.
- **MAE_random** is the expected MAE of a completely random order of k drivers, for example 7.3 for
  22 and 6.0 for 18 drivers. Because the score divides by this, it stays comparable between races
  with more or fewer retirements.
- **Scale:** 100 is a perfect prediction, 0 is as good as guessing, negative is worse than
  guessing. The reversed order gives about −50 (−100 with two drivers). With fewer than two
  classified drivers there is nothing to order and the score stays empty (`None`); this has not
  occurred in the data yet (at least 11 classified drivers per race).
- **Example:** an MAE of 3.0 with 18 classified drivers gives `100 × (1 − 3.0 / 5.98) ≈ 50`.

| k (classified) | 10 | 15 | 18 | 20 | 22 |
|---|---:|---:|---:|---:|---:|
| MAE_random | 3.30 | 4.98 | 5.98 | 6.65 | 7.32 |

### Who counts: only classified drivers

A driver is classified if `position_text` is a number and the `status` is not a disqualification
(`Disqualified` or `Excluded`):

- Not classified are retirements (`R`), non-starters (`W`) and disqualifications (`D`). Three
  disqualifications nevertheless have a number as `position_text` in the source (2023 round 18:
  Hamilton "19" and Leclerc "20"; 2024 round 14: Russell "20"); the status excludes them.
- A driver who retired late but was still classified (usually after 90% of the race distance) has
  a number and counts at that place.
- Only `position_text` and two disqualification statuses are used; the rule therefore works for
  both status vocabularies (see [data_schema.md](data_schema.md)).

Within the classified drivers, both the predicted and the official order are renumbered to 1..k,
with `driver_id` as tie-break (as in the other metrics). If the predicted winner retires, the
driver who was predicted second and wins is therefore an exact hit. The qualifying baseline gets
exactly the same drivers, so model and baseline are compared on the same drivers.

**Why without retirements.** The model predicts an order on the assumption that everyone
finishes; engine failure or a crash on the first lap cannot be foreseen. If a driver predicted P2
retires and is classified P20, that costs about 11 points with 22 drivers. A score per race would
then mainly measure bad luck. Moreover, the order of retirements (by laps completed) cannot be
predicted. The downside: the model gets no points for ranking an unreliable driver lower.
`mae_positions` and the other metrics do count retirements, at their official position; nothing
changes there.

The score is in every backtest CSV, in `model_comparison.csv/.json`, in
`output/prediction_history.json` (per race and on average), in the output of `f1 evaluate` and in
the score block of the README; see [usage.md](usage.md). An average over races counts only races
with a score.

## Walk-forward and output

`run_backtest` sorts by season and round. With the default `min_train_races=20`, the first twenty
historical races are only training history; from the next race onwards, each race is scored
separately. Each predictor gets only races that were run strictly earlier. Both baselines use
identical test races.

Generate the CSV from the available parquet files:

```powershell
uv run f1 backtest --suite baselines
```

The output is `output/backtests/backtest_baselines.csv`, with one row per baseline and test race.
The data is written atomically. To inspect the test folds on a small synthetic dataset,
`run_backtest` can be called directly with a DataFrame and predictor factories.

## Results

The scores of both baselines are shown next to those of the models, on exactly the same races, in
[model.md](model.md#comparison-with-the-baselines). `output/backtests/backtest_baselines.csv` has
the scores per race and baseline; `output/model_comparison.json` and
`output/backtests/model_comparison.csv` summarize them and are updated after every race.

These are aggregated historical scores, not a guarantee for future races or independently held-out
test data. They form the reproducible reference for the models. The implementation details are in
[`metrics.py`](../src/f1_predictor/evaluation/metrics.py),
[`baselines.py`](../src/f1_predictor/models/baselines.py) and
[`backtest.py`](../src/f1_predictor/evaluation/backtest.py).
