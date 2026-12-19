"""Walk-forward runs of the Monte Carlo odds: the tuning of the temperature and the backtest.

`evaluation/odds.py` holds the pure scoring functions; this module fits models, runs the
simulations per fold and writes the CSVs. Both runs iterate over `walk_forward_folds`, the same
folds as `run_backtest`, so they score the same races as every other backtest.

- `run_odds_tuning` (`f1 tune`): the final model of the selection rules, on the validation races
  only, for every candidate temperature with each of the three retirement options.
- `run_odds_backtest` (`f1 backtest`): the odds of the configured final model and the
  `qualifying_lookup` reference on all test races, with the summary and reliability tables.
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from f1_predictor.data.load import load_all_results
from f1_predictor.features.build import FeatureConfig, build_features
from f1_predictor.models.common import classified_mask
from f1_predictor.models.odds import (
    RETIREMENTS,
    SEED,
    SIMULATIONS,
    OddsConfig,
    not_classified_rates,
    odds_from_rates,
    race_odds,
)
from f1_predictor.models.train import ModelSpec
from f1_predictor.paths import BACKTESTS_DIR, RAW_DIR

from .backtest import _write_csv, walk_forward_folds
from .model_selection import (
    VALIDATION_LAST_SEASON,
    half_life_candidates,
    select_configured_models,
    stage_one_winners,
)
from .odds import (
    PROBABILITY,
    RACE_SCORE_COLUMNS,
    REFERENCE,
    event_outcomes,
    is_edge_multiplier,
    odds_race_scores,
    qualifying_lookup_odds,
    reliability_by_period,
    score_spread,
    select_odds,
    summarize_odds_backtest,
    temperature_candidates,
)

log = logging.getLogger(__name__)

TUNING_COLUMNS = [
    "model",
    "retirement",
    "multiplier",
    "temperature",
    "score_spread",
    "races",
    *RACE_SCORE_COLUMNS,
    "brier_not_classified",
]
RACE_COLUMNS = ["forecast", "season", "round", "race_name", "drivers", *RACE_SCORE_COLUMNS]
# The columns of `race` that the scores and the not-classified Brier score read: the outcomes of
# the events (`event_outcomes`) and `classified_mask`.
_RACE_COLUMNS = ["season", "round", "driver_id", "finish_position", "position_text", "status"]
# The probability column per event, in the order of the events.
_EVENT_PROBABILITIES = list(PROBABILITY.values())
# The outcomes, in the order of the events.
_OUTCOME_COLUMNS = ["win", "podium", "top10"]


def _final_spec(summary: pd.DataFrame, half_life_summary: pd.DataFrame) -> ModelSpec:
    """The final model of the selection rules, from the two recorded tuning stages."""
    tuned, final = select_configured_models(summary, half_life_summary)
    specs = {spec.name: spec for spec in half_life_candidates(stage_one_winners(summary))}
    return specs[tuned[final]]


def brier_not_classified_race(rates: pd.Series, race: pd.DataFrame) -> float:
    """Mean over the drivers of the squared error of the not-classified chance.

    `rates` is the chance per driver (index of `race`); the outcome is 1 for a driver who was not
    classified (`classified_mask` false: a retirement, non-starter or disqualification) and 0
    otherwise. Diagnostic of the retirement options; it is not part of the selection rule.
    """
    outcome = (~classified_mask(race)).to_numpy(dtype=float)
    return float(np.mean((rates.to_numpy(dtype=float) - outcome) ** 2))


def run_odds_tuning(
    summary: pd.DataFrame,
    half_life_summary: pd.DataFrame,
    data_dir: Path = RAW_DIR,
    output_path: Path = BACKTESTS_DIR / "odds_tuning.csv",
    min_train_races: int = 20,
    *,
    config: FeatureConfig | None = None,
    threads: int | None = None,
) -> pd.DataFrame:
    """Third tuning stage: score every candidate temperature of the final model's odds.

    The final model is the one the selection rules give for `summary` (the grid) and
    `half_life_summary` (the half-life stage). Only seasons up to `VALIDATION_LAST_SEASON` are
    used, filtered before the features are built, so the holdout stays outside the choice. The
    model is fitted once per fold and gives a score per driver; σ is the mean within-race spread
    of those scores and the candidates are `temperature_candidates(σ)`. Every candidate is
    simulated with each of the three `RETIREMENTS` and scored with the Brier scores of
    `odds_race_scores`. The odds are those of `race_odds` for that option, with the rates computed
    once per race and option (they do not depend on the temperature) and passed to
    `odds_from_rates`.

    Returns and writes one row per candidate and retirement option (`TUNING_COLUMNS`, 21 x 3
    rows); the rule that picks one is `select_odds`. The extra column `brier_not_classified` is
    the Brier score of the chance of not being classified itself, a diagnostic for comparing the
    options that the rule does not read.
    """
    config = config or FeatureConfig()
    spec = _final_spec(summary, half_life_summary)
    data = load_all_results(data_dir)
    data = build_features(data.loc[data["season"] <= VALIDATION_LAST_SEASON], config)

    folds = []
    for _, _, train, race in walk_forward_folds(data, min_train_races):
        predictor = spec.predictor(config, threads).fit(train.copy())
        scores = predictor.score(race.copy())
        # The rates do not depend on the temperature: once per fold and option.
        rates = {
            retirement: not_classified_rates(train, race, retirement) for retirement in RETIREMENTS
        }
        folds.append((scores, rates, race[_RACE_COLUMNS]))
    spread = score_spread(scores for scores, _, _ in folds)
    log.info("Odds tuning for %s: %d races, score spread %.4f", spec.name, len(folds), spread)

    # The Brier score of the chance of not being classified itself (a diagnostic, not the rule):
    # per race the mean over the drivers of (p - y)^2, with y = 1 for a driver not classified.
    brier_not_classified = {
        retirement: float(
            np.mean(
                [brier_not_classified_race(rates[retirement], race) for _, rates, race in folds]
            )
        )
        for retirement in RETIREMENTS
    }

    rows = []
    for multiplier, temperature in temperature_candidates(spread):
        for retirement in RETIREMENTS:
            # Same odds as `race_odds` with this option: the rates and the simulation, split.
            scored = pd.DataFrame(
                [
                    odds_race_scores(
                        odds_from_rates(scores, race, rates[retirement], temperature)[
                            _EVENT_PROBABILITIES
                        ],
                        event_outcomes(race),
                    )
                    for scores, rates, race in folds
                ]
            )
            rows.append(
                {
                    "model": spec.name,
                    "retirement": retirement,
                    "multiplier": multiplier,
                    "temperature": temperature,
                    "score_spread": spread,
                    "races": len(scored),
                    **scored[RACE_SCORE_COLUMNS].astype("float64").mean().to_dict(),
                    "brier_not_classified": brier_not_classified[retirement],
                }
            )
    tuning = pd.DataFrame.from_records(rows, columns=TUNING_COLUMNS)
    _write_csv(tuning, output_path)
    _log_choice(tuning)
    return tuning


def _log_choice(tuning: pd.DataFrame) -> None:
    temperature, retirement = select_odds(tuning)
    chosen = tuning.loc[
        (tuning["temperature"] == temperature) & (tuning["retirement"] == retirement)
    ].iloc[0]
    log.info(
        "Odds rule: temperature %g (%.3f x the score spread), retirement %s, validation "
        "mean Brier %.4f",
        temperature,
        chosen["multiplier"],
        retirement,
        chosen["brier_mean"],
    )
    if is_edge_multiplier(float(chosen["multiplier"])):
        log.warning(
            "The chosen temperature is at the edge of the grid (multiplier %.3f): the best value "
            "may lie outside it; consider widening TEMPERATURE_MULTIPLIERS",
            chosen["multiplier"],
        )


def run_odds_backtest(
    data_dir: Path = RAW_DIR,
    output_path: Path = BACKTESTS_DIR / "backtest_odds.csv",
    summary_path: Path = BACKTESTS_DIR / "odds_comparison.csv",
    reliability_path: Path = BACKTESTS_DIR / "odds_reliability.csv",
    min_train_races: int = 20,
    *,
    spec: ModelSpec,
    odds: OddsConfig,
    config: FeatureConfig | None = None,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Score the odds of `spec` and the `qualifying_lookup` reference on all test races.

    The features are built once on all data (leakage-free, as in `run_feature_backtest`), the
    folds are those of `run_backtest` and the model is refitted per fold. The model's odds come
    from `race_odds(score, train, race, odds)`, the same call as a prediction, so they are the
    odds that `f1 predict` would have given. Writes three CSVs and returns the frames:

    - `output_path`: per race and forecast (`RACE_COLUMNS`);
    - `summary_path`: the means per period and forecast, with the paired Brier difference against
      the reference and the calibration error (`summarize_odds_backtest`);
    - `reliability_path`: the reliability table per period, forecast and event
      (`reliability_by_period`).
    """
    config = config or FeatureConfig()
    data = build_features(load_all_results(data_dir), config)

    race_rows: list[dict[str, Any]] = []
    driver_frames: list[pd.DataFrame] = []
    for season, round_number, train, race in walk_forward_folds(data, min_train_races):
        predictor = spec.predictor(config).fit(train.copy())
        forecasts = {
            spec.name: race_odds(predictor.score(race.copy()), train, race, odds)[
                _EVENT_PROBABILITIES
            ],
            REFERENCE: qualifying_lookup_odds(train, race),
        }
        outcomes = event_outcomes(race)
        for forecast, probabilities in forecasts.items():
            race_rows.append(
                {
                    "forecast": forecast,
                    "season": int(season),
                    "round": int(round_number),
                    "race_name": str(race["race_name"].iloc[0]),
                    **odds_race_scores(probabilities, outcomes),
                }
            )
            driver_frames.append(
                pd.DataFrame(
                    {
                        "forecast": forecast,
                        "season": int(season),
                        "round": int(round_number),
                        "driver_id": race["driver_id"].to_numpy(),
                        **{
                            column: probabilities[column].to_numpy()
                            for column in _EVENT_PROBABILITIES
                        },
                        **{event: outcomes[event].to_numpy() for event in _OUTCOME_COLUMNS},
                    }
                )
            )
    per_race = pd.DataFrame.from_records(race_rows, columns=RACE_COLUMNS)
    per_driver = pd.concat(driver_frames, ignore_index=True)
    summary = summarize_odds_backtest(per_race, per_driver)
    reliability = reliability_by_period(per_driver)
    _write_csv(per_race, output_path)
    _write_csv(summary, summary_path)
    _write_csv(reliability, reliability_path)
    return per_race, summary, reliability


def _records(frame: pd.DataFrame) -> list[dict[str, Any]]:
    return frame.drop(columns="period").to_dict(orient="records")


def odds_payload(
    summary: pd.DataFrame, reliability: pd.DataFrame, model: str, odds: OddsConfig
) -> dict[str, Any]:
    """The odds calibration as a JSON structure for a website (`odds` in model_comparison.json).

    `summary` and `reliability` are the frames of `run_odds_backtest`. Per period (validation,
    holdout, all) the `forecasts` are the summary rows and `reliability` the reliability rows;
    `model` is the forecast name of the final model and `reference` the name of the reference.
    Missing numbers stay NaN here and become `null` in the JSON writer.
    """
    periods = {
        str(period): {
            "forecasts": _records(rows),
            "reliability": _records(reliability.loc[reliability["period"] == period]),
        }
        for period, rows in summary.groupby("period", sort=False)
    }
    return {
        "model": model,
        "reference": REFERENCE,
        "temperature": odds.temperature,
        "retirement": odds.retirement,
        "simulations": SIMULATIONS,
        "seed": SEED,
        "periods": periods,
    }
