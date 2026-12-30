"""Rain experiment: would the odds be better if the model knew that a race is wet?

The labels, the measure and the decision rule were fixed before the first run on real data; they
are described in docs/history/rain-experiment.md. Only the validation races (seasons up to
`VALIDATION_LAST_SEASON`) are read. The labels are knowledge from after the race: they are never a
feature, and nothing here changes the configuration or a prediction.

Run with `uv run python -m f1_predictor.evaluation.rain_experiment [output folder]`.
"""

from __future__ import annotations

import logging
import math
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from f1_predictor.config import ProjectConfig, load_config
from f1_predictor.data.load import load_all_results
from f1_predictor.features.build import build_features
from f1_predictor.models.common import classified_mask
from f1_predictor.models.odds import not_classified_rates, odds_from_rates
from f1_predictor.paths import BACKTESTS_DIR, RAIN_LABELS_PATH, RAW_DIR

from .backtest import _write_csv, walk_forward_folds
from .metrics import score_race
from .model_selection import VALIDATION_LAST_SEASON
from .odds import event_outcomes, odds_race_scores, score_spread, temperature_candidates

log = logging.getLogger(__name__)

# The first label decides; the second is a side check.
LABELS = ("wet", "rain_tyres")
MEASURES = ("mae_positions", "brier_mean", "log_loss_win", "not_classified_share")
# The improvement must be larger than this many standard errors.
REQUIRED_SE = 2.0

_KEYS = ["season", "round"]
_FLAGS = [*LABELS, "excluded"]
RACE_COLUMNS = [*_KEYS, "race_name", *_FLAGS, *MEASURES]


def load_rain_labels(path: Path = RAIN_LABELS_PATH) -> pd.DataFrame:
    """The labels per race, indexed by (season, round), with boolean flags."""
    labels = pd.read_csv(path)
    missing = {*_KEYS, *_FLAGS}.difference(labels.columns)
    if missing:
        raise ValueError(f"Rain labels lack columns: {sorted(missing)}")
    if labels.duplicated(_KEYS).any():
        raise ValueError("Rain labels must have one row per race")
    if not labels[_FLAGS].isin([0, 1]).all(axis=None):
        raise ValueError("Rain labels must be 0 or 1")
    return labels.set_index(_KEYS)[_FLAGS].astype(bool)


def score_races(
    data: pd.DataFrame, labels: pd.DataFrame, config: ProjectConfig
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """The current odds per walk-forward test race, and the wet races at every temperature.

    `data` is a raw results table. Returns `(per_race, grid)`: `per_race` has one row per test
    race (`RACE_COLUMNS`) and `grid` the `brier_mean` per wet race (rows, the index of `per_race`)
    and candidate temperature (columns). The model is fitted once per race; the labels are only
    joined to the scores and never reach it.
    """
    if config.odds is None:
        raise ValueError("The rain experiment needs the odds section of the configuration")
    spec, odds = config.final_spec, config.odds
    table = build_features(data, config.features)

    def scored(scores, race, rates, temperature):
        return odds_race_scores(
            odds_from_rates(scores, race, rates, temperature), event_outcomes(race)
        )

    folds, rows = [], []
    for season, round_number, train, race in walk_forward_folds(
        table, config.backtest.min_train_races
    ):
        key = (int(season), int(round_number))
        if key not in labels.index:
            raise ValueError(f"No rain label for {key[0]} round {key[1]}")
        predictor = spec.predictor(config.features).fit(train.copy())
        scores = predictor.score(race.copy())
        rates = not_classified_rates(train, race, odds.retirement)
        current = scored(scores, race, rates, odds.temperature)
        folds.append((scores, race, rates))
        rows.append(
            {
                "season": key[0],
                "round": key[1],
                "race_name": str(race["race_name"].iloc[0]),
                **labels.loc[key].to_dict(),
                "mae_positions": score_race(race, predictor.predict(race.copy()))["mae_positions"],
                "brier_mean": current["brier_mean"],
                "log_loss_win": current["log_loss_win"],
                "not_classified_share": float((~classified_mask(race)).mean()),
            }
        )
    per_race = pd.DataFrame.from_records(rows, columns=RACE_COLUMNS)

    temperatures = [t for _, t in temperature_candidates(score_spread(s for s, _, _ in folds))]
    any_label = per_race[list(LABELS)].any(axis=1) & ~per_race["excluded"]
    grid = pd.DataFrame(
        {
            t: {int(i): scored(*folds[i], t)["brier_mean"] for i in np.flatnonzero(any_label)}
            for t in temperatures
        }
    )
    return per_race, grid


def best_temperature(grid: pd.DataFrame) -> float:
    """The column with the lowest mean, rounded to 9 decimals; on a tie the larger temperature."""
    means = grid.mean()
    return float(min(means.index, key=lambda t: (round(float(means[t]), 9), -t)))


def leave_one_out(grid: pd.DataFrame) -> pd.DataFrame:
    """Per race the temperature chosen on the other races and its `brier_mean` on this race."""
    if len(grid) < 2:
        raise ValueError(f"Leave one out needs at least two wet races, got {len(grid)}")
    chosen = {race: best_temperature(grid.drop(index=race)) for race in grid.index}
    return pd.DataFrame(
        {
            "wet_temperature": chosen,
            "brier_mean_wet_temperature": {race: grid.at[race, t] for race, t in chosen.items()},
        }
    )


def continue_with_forecasts(delta: float, se: float) -> bool:
    """The rule: better by more than `REQUIRED_SE` standard errors."""
    return delta < -REQUIRED_SE * se


def summarize_rain(per_race: pd.DataFrame, grid: pd.DataFrame) -> pd.DataFrame:
    """One row per label: wet against dry, and the wet temperature against the current odds.

    An excluded race counts as neither. The gap is wet minus dry with a standard error for two
    separate groups; `delta_brier_mean` is the paired difference of the leave-one-out temperature
    (negative is better) and `delta_in_sample` that of `best_temperature` on all wet races.
    """
    counted = per_race.loc[~per_race["excluded"]]
    rows = []
    for label in LABELS:
        wet, dry = counted.loc[counted[label]], counted.loc[~counted[label]]
        row = {"label": label, "wet_races": len(wet), "dry_races": len(dry)}
        for measure in MEASURES:
            row[f"{measure}_wet"] = float(wet[measure].mean())
            row[f"{measure}_dry"] = float(dry[measure].mean())
            row[f"{measure}_gap"] = row[f"{measure}_wet"] - row[f"{measure}_dry"]
            row[f"{measure}_gap_se"] = math.sqrt(
                wet[measure].var(ddof=1) / len(wet) + dry[measure].var(ddof=1) / len(dry)
            )
        wet_grid = grid.loc[wet.index]
        delta = leave_one_out(wet_grid)["brier_mean_wet_temperature"] - wet["brier_mean"]
        best = best_temperature(wet_grid)
        row |= {
            "delta_brier_mean": float(delta.mean()),
            "delta_brier_mean_se": float(delta.std(ddof=1) / math.sqrt(len(delta))),
            "best_temperature": best,
            "delta_in_sample": float((wet_grid[best] - wet["brier_mean"]).mean()),
        }
        rows.append(row)
    return pd.DataFrame.from_records(rows)


def run_rain_experiment(
    data_dir: Path = RAW_DIR,
    output_dir: Path = BACKTESTS_DIR,
    labels_path: Path = RAIN_LABELS_PATH,
    *,
    config: ProjectConfig,
) -> pd.DataFrame:
    """Score the validation races, write both CSVs, log the conclusion, return the summary."""
    data = load_all_results(data_dir, last_season=VALIDATION_LAST_SEASON)
    per_race, grid = score_races(data, load_rain_labels(labels_path), config)
    summary = summarize_rain(per_race, grid)
    wet = per_race.index[per_race[LABELS[0]] & ~per_race["excluded"]]
    _write_csv(per_race.join(leave_one_out(grid.loc[wet])), output_dir / "rain_experiment.csv")
    _write_csv(summary, output_dir / "rain_experiment_summary.csv")

    main_row = summary.iloc[0]
    verdict = continue_with_forecasts(main_row["delta_brier_mean"], main_row["delta_brier_mean_se"])
    log.info(
        "Own temperature for %d wet races: delta mean Brier %+.6f (SE %.6f): %s",
        main_row["wet_races"],
        main_row["delta_brier_mean"],
        main_row["delta_brier_mean_se"],
        "continue" if verdict else "stop",
    )
    return summary


def main(argv: list[str] | None = None) -> None:
    arguments = sys.argv[1:] if argv is None else argv
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    paths = {"output_dir": Path(arguments[0])} if arguments else {}
    run_rain_experiment(config=load_config(), **paths)


if __name__ == "__main__":
    main()
