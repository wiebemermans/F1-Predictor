# Winner experiment (archive)

Can a model of its own pick the race winner better than the current model? The question comes from
[Winner versus pole sitter](../model.md#winner-versus-pole-sitter).

## Rule, fixed before the first run on real data (2026-12-25)

Nothing below changes after the first run. A code error is fixed in a commit of its own and named
under the result; the candidates and the rule stay as they are.

### Data

- Only the 140 validation races of 2015–2021. Season files after 2021 are not read, so the holdout
  is neither loaded nor scored.
- Walk-forward with the folds of `run_backtest` (`walk_forward_folds`) and the configured
  `backtest.min_train_races` (20): every race is predicted by a model fitted on the earlier races.
- The winner is the driver with official `finish_position` 1. A race without exactly one such
  driver stops the run with an error, as in the odds backtest.

### Reference and measure

- **Reference:** the win chance of the current odds, computed in the same run on the same machine:
  the configured final model, features, temperature, retirement option, seed and number of
  simulations (`race_odds`).
- **Main measure:** the mean `log_loss_win` over the races, `−ln max(p_winner, 1e-4)`, as in the
  odds metrics.
- **Comparison:** the difference candidate − reference per race, its mean (negative is better) and
  the standard error `std(ddof=1) / √races`.
- **Winners correct:** the predicted winner is the driver with the highest win chance, ties by
  `driver_id`. The pole sitter is the predicted winner of the qualifying baseline
  (`QualifyingPositionBaseline`).

### Candidates (12, no others)

**Nine models:** a logistic regression (scikit-learn) on one row per driver with the label "won
the race", with median imputation and standardization fitted on the training rows, L2
regularization and no class weights. The chances of a race are divided by their sum, so they add
up to 1. A conditional logit would be the more natural model, but needs an optimizer of our own or
a direct SciPy dependency; the normalized logistic regression needs neither.

Three feature sets:

| Set | Features |
|---|---|
| `grid` | `start_position`, `start_quali_missing` |
| `pole` | `grid` plus `pole_margin_pct`, `quali_gap_pct` |
| `form` | `pole` plus `driver_finish_mean_5`, `driver_points_mean_5`, `team_finish_mean_5`, `team_points_mean_5` |

Each with `C` = 0.01, 0.1 and 1.

**Three override rules:** "the pole sitter, unless the current odds give another driver a win
chance that is more than a margin higher than the pole sitter's", with margins 0.10, 0.20 and 0.30
(probability, so 10, 20 and 30 percentage points). A rule changes only the predicted winner, not
the chances. It has no `log_loss_win` of its own, so it cannot be adopted under this rule; only
its number of correct winners is reported.

### Missing values and ties

- `pole_margin_pct` is the lead of the pole sitter over P2 in the qualifying of the race itself,
  in percent of the pole time, from the last session (Q3, Q2, Q1) in which both set a time. It is
  on the pole sitter's row; every other driver has 0.
- It is also 0 (no measured lead) when the race has not exactly one driver on qualifying position
  1 and one on position 2 (a shared first place included), or when the two have no session in
  common (a pole sitter without a time included).
- `quali_gap_pct` is the existing feature: in a race in which the pole sitter has no time it is
  empty and gets the training median; a driver without a time in common gets the 7% cap.
- A missing qualifying position counts as last place in `start_position`, with
  `start_quali_missing` 1.
- Two drivers on qualifying position 1: the pole sitter is the first by `driver_id`, as in the
  baseline.

### Choice and recommendation

- **Best candidate:** the lowest mean `log_loss_win` of the nine models, compared rounded to 9
  decimals. On a tie the smaller feature set (`grid`, `pole`, `form`), then the smaller `C`.
- **Adopt** only if the best candidate (1) beats the reference by more than one standard error
  (mean difference < −SE) **and** (2) has at least as many winners correct as the pole sitter.
  Otherwise: do not adopt.
- **What the numbers are worth.** The candidate is chosen out of nine on the same 140 races it is
  scored on. The reference's temperature and retirement option, like its final model, were also
  chosen on these races. So both sides are in-sample, not equally so, and a win here is not an
  out-of-sample confirmation; the 2027 season would be the next independent test.
- Whether to adopt remains a decision of the project owner: this experiment changes neither the
  configuration nor the predictions.

### Running it

```powershell
uv run python -m f1_predictor.evaluation.winner_experiment
```

It writes `output/backtests/winner_experiment.csv` (another path can be given as argument).

## Result (2026-12-25)

**Do not adopt.** The best candidate, the logistic model on the `form` features with `C` = 1, has a
mean `log_loss_win` 0.0410 *higher* than the current odds (SE 0.0360, 140 races), so condition (1)
fails. It does meet condition (2): 77 winners correct against 75 for the pole sitter.

Run on a Linux VM with 4 vCPUs, on the 140 validation races. Two runs gave byte-identical CSVs
([winner_experiment.csv](../../output/backtests/winner_experiment.csv)). No code error was found
after the first run. The reference's `log_loss_win` (1.3571) equals the validation value in
`odds_comparison.csv`.

| Forecast | `log_loss_win` | Difference (SE) | Winners correct (of 140) |
|---|---:|---:|---:|
| Current odds (reference) | 1.357 | | 76 |
| Pole sitter | | | 75 |
| `grid`, C 0.01 | 2.290 | +0.933 (0.076) | 75 |
| `grid`, C 0.1 | 1.686 | +0.329 (0.051) | 75 |
| `grid`, C 1 | 1.490 | +0.133 (0.051) | 75 |
| `pole`, C 0.01 | 1.970 | +0.613 (0.066) | 75 |
| `pole`, C 0.1 | 1.552 | +0.195 (0.054) | 75 |
| `pole`, C 1 | 1.461 | +0.104 (0.058) | 75 |
| `form`, C 0.01 | 1.605 | +0.248 (0.046) | 80 |
| `form`, C 0.1 | 1.424 | +0.067 (0.032) | 76 |
| **`form`, C 1** (best) | 1.398 | +0.041 (0.036) | 77 |
| Pole sitter unless margin 0.10 | | | 76 |
| Pole sitter unless margin 0.20 | | | 76 |
| Pole sitter unless margin 0.30 | | | 76 |

The three override rules get one winner more than the pole sitter. That the margin does not matter
for the count is a coincidence of small numbers, checked after the run: the odds favourite differs
from the pole sitter in 22 races (the favourite wins 7 of them, the pole sitter 6).

### Limitations

- `C` = 1, the weakest regularization, is best in every feature set, so it lies at the edge of the
  three values. Weaker regularization was not tried, because the candidates were fixed.
- The model is a normalized logistic regression, not a conditional logit: it does not learn from
  the drivers of a race together.
- The fits stop at scikit-learn's default tolerance. Checked after the run: fitted to full
  convergence, `form`, C 1 is 0.0418 worse than the current odds instead of 0.0410 and has 78
  winners instead of 77; the other eight move by at most 0.0005. The conclusion is the same.
- `form`, C 0.01 has the most winners (80), but clearly worse chances. It was not the measure
  fixed in advance, the difference was not tested, and it is one of twelve candidates.
- Everything is in-sample (see above), on 140 races, with one seed for the reference, on one
  platform. The holdout was not used.
