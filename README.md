# F1 Predictor

This program predicts the finishing order of a Formula 1 race. It makes the prediction after
qualifying (the session that sets the starting order) and before the race starts, using the results
of earlier races and that qualifying. A small machine-learning model does the ranking, and it is
compared with simple rules such as "everyone finishes where they qualified".

![CI](https://github.com/wiebemermans/F1-Predictor/actions/workflows/ci.yml/badge.svg)
![Python 3.13 or newer](https://img.shields.io/badge/python-%E2%89%A53.13-blue)
[![License: MIT](https://img.shields.io/badge/license-MIT-blue)](LICENSE)

In short: on races it was not tuned on, the model orders the field a little better than the
qualifying order, but it picks the winner less often than "the driver who starts first wins".

The [project page on my website](https://wiebemermans.be/projects/f1-predictor/) shows the latest
prediction, the Elo ranking of the drivers and all scored races.

## Latest prediction

<!-- prediction:start -->
**Abu Dhabi Grand Prix 2026** (round 23, race on 2026-12-06), predicted after qualifying with model `xgb_ranker_d2_n50_all`:

| Pos | Driver | Team | Qualifying | Result |
|---:|---|---|---:|---:|
| 1 | ANT | mercedes | P2 | P3 |
| 2 | HAD | red_bull | P1 | P8 |
| 3 | VER | red_bull | P4 | P1 |

[Full prediction](output/predictions/2026-23.json)
<!-- prediction:end -->

This block is updated automatically after every qualifying; after the race it also shows the result
of each predicted driver ([docs/automation.md](docs/automation.md)).

## Prediction scores

<!-- score:start -->
| Position score | Prediction | Qualifying order |
|---|---:|---:|
| Previous race: Abu Dhabi Grand Prix 2026 (round 23) | 75 | 73 |
| Average (2 races) | 80 | 76 |

[All scores per race](output/prediction_history.json)
<!-- score:end -->

The position score compares the predicted order with the result: 100 is perfect, 0 is as good as a
random order, and every place off costs points. Only drivers who are classified at the finish count
([explanation](docs/evaluation.md#position-score)). This block shows the predictions saved before
each race; an average over a few races says little. It is updated automatically after every race.

## How it is tested

- **Only the past.** To test a race, the model is trained on earlier races only and then predicts
  that race from its qualifying. This is repeated race by race (a walk-forward backtest). The data
  starts in 2014.
- **A separate test period.** The model and its settings were chosen on the races of 2015–2021.
  The results below come from the 115 races from 2022 up to round 23 of 2026.
- **One caveat.** That test period is not entirely untouched: some ideas for inputs and changes to
  the method came up after its results had been seen. The choices themselves were made on
  2015–2021 ([details](docs/model.md#limitations)).

## Results

The 115 test races of 2022–2026
([full comparison](docs/model.md#comparison-with-the-baselines)):

| Measure | Model | Qualifying order | Championship standing |
|---|---:|---:|---:|
| Places off per driver, on average (MAE, lower is better) | 3.289 | 3.372 | 3.945 |
| Position score (higher is better) | 61.7 | 58.6 | 49.9 |
| Winner correct | 52.2% | 58.3% | 44.3% |
| Drivers correct in the top 3, per race | 2.017 | 1.922 | 1.635 |

- **The gain over the qualifying order is small:** 0.083 places per driver, with a standard error
  (the uncertainty of that difference) of 0.048.
- **The winner is not better predicted.** The driver on pole (first place in qualifying) won 67 of
  the 115 races; the model picked the winner in 60. The difference is too small to rule out chance
  ([winner versus pole sitter](docs/model.md#winner-versus-pole-sitter)).
- **Other variants** score about the same, some slightly better than the chosen model on these
  races. It was chosen on the 2015–2021 races and was not swapped afterwards
  ([summary](docs/model.md#summary)).
- **Chances.** A prediction can also give each driver's chance to win, reach the top 3 or the top
  10. These score better than chances based on the qualifying position alone (mean Brier score,
  a measure of error for probabilities: 0.0805 against 0.0861). They are not exact: strong
  favourites win more often than their win chance says
  ([odds](docs/model.md#results)). When a prediction has them, the top 3 above gets a `Win chance`
  column.

These are historical scores, not a promise for future races.

## Install and use

You need Git and [uv](https://docs.astral.sh/uv/); uv installs Python 3.13 or newer if needed.

```powershell
git clone https://github.com/wiebemermans/F1-Predictor.git; cd F1-Predictor
uv sync --locked
uv run f1 fetch                                # download the seasons from 2014 -> data/raw/
uv run f1 predict --season 2026 --round 22     # a race already run, predicted from earlier races
uv run f1 predict --next                       # the next race, once its qualifying is published
```

The first `f1 fetch` takes a few minutes. `f1 predict` shows a table and writes JSON to
`output/predictions/`; `--next` does nothing if there is no qualifying to predict from yet. All
commands, the settings in [`config/config.yaml`](config/config.yaml) and the output format are in
[docs/usage.md](docs/usage.md).

## How it works

1. Race results and qualifying are downloaded from the Jolpica-F1 API.
2. Per driver, a table of inputs is built: the qualifying position, recent form of driver and team,
   the championship standing and a few others ([features](docs/features.md)).
3. The model (XGBoost, a set of small decision trees) is retrained on all earlier races and ranks
   the drivers ([model and tuning](docs/model.md)).
4. GitHub Actions runs this around every race weekend and updates the two blocks above
   ([automation](docs/automation.md)).

## What the model does not know

- **Weather.** Rain and temperature are not inputs.
- **Retirements.** It cannot foresee a crash or an engine failure. The order assumes drivers reach
  the finish; the chances only include a general risk based on the qualifying position.
- **Strategy and incidents.** Tyre choices, pit stops and safety cars are unknown.
- **Grid penalties after qualifying.** The prediction uses the qualifying result, not the final
  starting grid.
- **Practice sessions.** Practice lap times are not used.

## Ideas for later

Data from the practice sessions and other model types are on the
[backlog](F1-prediction-model-roadmap.md#backlog-optional-no-fixed-order). The items that need
practice data are blocked, because that data now requires a login.

A separate model for the winner has been tried and was not adopted: its chances were no better than
the current odds ([winner experiment](docs/history/winner-experiment.md)). Flatter odds for wet races
have been tried too: even knowing afterwards which races were wet, they gave no measurable gain
([rain experiment](docs/history/rain-experiment.md)).

## Project structure and documentation

The code is in `src/f1_predictor/`, the tests in `tests/` and the generated results in `output/`;
[docs/development.md](docs/development.md) describes each folder and module.

More: [usage](docs/usage.md), [data](docs/data_schema.md),
[data exploration](docs/exploration.md), [features](docs/features.md), [model](docs/model.md),
[evaluation](docs/evaluation.md), [tests](docs/testing.md), [automation](docs/automation.md) and
the [roadmap](F1-prediction-model-roadmap.md) (finished phases and experiments:
[docs/history/](docs/history/)).

## Data and license

Data: [Jolpica-F1](https://github.com/jolpica/jolpica-f1) API. The code is released under the
[MIT license](LICENSE). This is a personal hobby project, not affiliated with Formula 1 or the FIA.

## Transparency

This project was largely developed with the help of a large language model (LLM). The code and
results are checked with tests, linting and reproducible analyses where possible; LLM use does not
replace those checks or human review.
