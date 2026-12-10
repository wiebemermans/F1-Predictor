# F1 Predictor

A machine-learning model that predicts the results of Formula 1 races, tested with a walk-forward backtest against simple baselines (qualifying order and championship standings).

![CI](https://github.com/wiebemermans/F1-Predictor/actions/workflows/ci.yml/badge.svg)

Data: [Jolpica-F1](https://github.com/jolpica/jolpica-f1) API.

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

This block is updated automatically after every qualifying; after the race it also shows the result of each predicted driver ([docs/automation.md](docs/automation.md)).

## Prediction scores

<!-- score:start -->
| Position score | Prediction | Qualifying order |
|---|---:|---:|
| Previous race: Abu Dhabi Grand Prix 2026 (round 23) | 75 | 73 |
| Average (2 races) | 80 | 76 |

[All scores per race](output/prediction_history.json)
<!-- score:end -->

The position score compares the predicted order with the result: 100 is perfect, 0 is as good as a random order, and every place off costs points. Only classified drivers count (including those who retired late but were still classified); unclassified retirements, non-starters and disqualifications do not. The qualifying order on the same drivers is the reference. Explanation: [docs/evaluation.md](docs/evaluation.md#position-score); the backtest scores are in [docs/model.md](docs/model.md). This block is updated automatically after every race.

## Transparency

This project was largely developed with the help of a large language model (LLM). The code and results are checked with tests, linting and reproducible analyses where possible; LLM use does not replace those checks or human review.

## Documentation

- [Development environment, project layout and quality checks](docs/development.md)
- [Data pipeline and fetching data](docs/data_pipeline.md)
- [Data schema and leakage boundaries](docs/data_schema.md)
- [Data exploration](docs/exploration.md)
- [Baselines, metrics and backtest method](docs/evaluation.md)
- [Features, leakage tests and experiment log](docs/features.md)
- [Model, tuning and comparison with the baselines](docs/model.md)
- [Usage: configuration, CLI commands and JSON output](docs/usage.md)
- [Tests, coverage, integration test and CI](docs/testing.md)
- [Automation with GitHub Actions](docs/automation.md)
- [Running the heavy commands on another machine (idea)](docs/remote_compute.md)
- [Full roadmap](F1-prediction-model-roadmap.md)

## Quick start

With Git and [uv](https://docs.astral.sh/uv/) installed, four commands are enough for a
prediction. It is only possible after qualifying:

```powershell
git clone https://github.com/wiebemermans/F1-Predictor.git; cd F1-Predictor
uv sync --locked
uv run f1 fetch                                # seasons 2014 up to now -> data/raw/
uv run f1 predict --season 2026 --round 22     # after qualifying, before the race
```

The output, all commands, the configuration in [`config/config.yaml`](config/config.yaml) and the
JSON format are described in [docs/usage.md](docs/usage.md). The prediction and the score above
are updated by the project itself every race weekend: [docs/automation.md](docs/automation.md).

## Backtests and model

The backtest is walk-forward: every race is predicted with only earlier races as training, the
first 20 races are training history only. On the holdout (2022 and later) all four models
beat the qualifying baseline on MAE modestly (for the ndcg ranker within the noise), and the final
model predicts the most podium places correctly, by one. No model predicts the winner correctly
more often than the rule "the pole sitter wins". The gain of training on classified finishers only,
seen on the validation races, did not carry over to the final model on the holdout. The commands
are described in [docs/usage.md](docs/usage.md#commands), the scores of the models against the baselines in
[docs/model.md](docs/model.md#comparison-with-the-baselines) and the feature choice in the
[experiment log](docs/features.md#experiment-log).

Predictions can also carry odds: each driver's chance of winning, reaching the podium and finishing
in the top 10, from a Monte Carlo simulation of the final model. On the holdout they score better
than a lookup on the qualifying position (Brier score), but they do not change the predicted order
or the predicted winner, and the strongest favourites are under-confident
([docs/model.md](docs/model.md#odds-monte-carlo)). When a prediction has odds, the top 3 above gets a
`Win chance` column.

> 🚧 Work in progress
