"""Chronological walk-forward evaluation of race predictors."""

from __future__ import annotations

from collections.abc import Callable, Iterator, Mapping
from dataclasses import replace
from functools import partial
from pathlib import Path

import pandas as pd

from f1_predictor.data.load import load_all_results
from f1_predictor.features.build import FeatureConfig, build_features, feature_columns
from f1_predictor.models.baselines import (
    ChampionshipPointsBaseline,
    QualifyingPositionBaseline,
    RacePredictor,
)
from f1_predictor.models.elo import EloPredictor
from f1_predictor.models.linear import RidgeFeaturePredictor
from f1_predictor.paths import BACKTESTS_DIR, RAW_DIR

from .metrics import METRIC_COLUMNS, score_race

BACKTEST_COLUMNS = ["model", "season", "round", "race_name", *METRIC_COLUMNS]

BASELINE_FACTORIES: dict[str, Callable[[], RacePredictor]] = {
    "qualifying_position": QualifyingPositionBaseline,
    "championship_points": ChampionshipPointsBaseline,
    "elo": EloPredictor,
}


def walk_forward_folds(
    df: pd.DataFrame, min_train_races: int
) -> Iterator[tuple[int, int, pd.DataFrame, pd.DataFrame]]:
    """The folds of a walk-forward evaluation: `(season, round, train, race)` per test race.

    Races are ordered by (season, round) with a stable sort; the first `min_train_races` races
    are only ever training data. For every later race `train` holds exactly the rows of the
    strictly earlier races and `race` the rows of that race. Every backtest that must score the
    same races as `run_backtest` (the odds backtest, the odds tuning) iterates over this
    generator. Raises a `ValueError` if there is no race left to test.
    """
    ordered = df.reset_index(drop=True).sort_values(["season", "round"], kind="stable")
    race_keys = ordered[["season", "round"]].drop_duplicates().itertuples(index=False, name=None)
    races = list(race_keys)
    if len(races) <= min_train_races:
        raise ValueError(
            f"Insufficient races: {len(races)} available for at least "
            f"{min_train_races} training races and one test race"
        )
    for race_index in range(min_train_races, len(races)):
        season, round_number = races[race_index]
        is_train = (ordered["season"] < season) | (
            (ordered["season"] == season) & (ordered["round"] < round_number)
        )
        is_test = (ordered["season"] == season) & (ordered["round"] == round_number)
        yield season, round_number, ordered.loc[is_train], ordered.loc[is_test]


def run_backtest(
    df: pd.DataFrame,
    predictor_factories: Mapping[str, Callable[[], RacePredictor]],
    min_train_races: int = 20,
) -> pd.DataFrame:
    """Evaluate every predictor on the same races, with only earlier races as training."""
    required = {
        "season",
        "round",
        "race_name",
        "driver_id",
        "quali_position",
        "finish_position",
        "points",
        "sprint_points",
    }
    missing = required.difference(df.columns)
    if missing:
        raise ValueError(f"Data lacks required columns: {sorted(missing)}")
    if (
        isinstance(min_train_races, bool)
        or not isinstance(min_train_races, int)
        or min_train_races < 0
    ):
        raise ValueError("min_train_races must be a non-negative integer")
    if not predictor_factories or any(not name for name in predictor_factories):
        raise ValueError("Give at least one predictor with a non-empty name")
    if df.empty:
        raise ValueError("Cannot run a backtest on empty data")
    if df[["season", "round", "driver_id"]].isna().any().any():
        raise ValueError("season, round and driver_id must be complete")
    if df.duplicated(["season", "round", "driver_id"]).any():
        raise ValueError("(season, round, driver_id) must be unique")

    records: list[dict[str, object]] = []
    for season, round_number, train, race in walk_forward_folds(df, min_train_races):
        for name, factory in predictor_factories.items():
            predictor = factory()
            predicted_rank = predictor.fit(train.copy()).predict(race.copy())
            records.append(
                {
                    "model": name,
                    "season": int(season),
                    "round": int(round_number),
                    "race_name": str(race["race_name"].iloc[0]),
                    **score_race(race, predicted_rank),
                }
            )
    return pd.DataFrame.from_records(records, columns=BACKTEST_COLUMNS)


def _write_csv(results: pd.DataFrame, output_path: Path) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    temporary_path = output_path.with_suffix(output_path.suffix + ".tmp")
    results.to_csv(temporary_path, index=False)
    temporary_path.replace(output_path)


def run_baseline_backtest(
    data_dir: Path = RAW_DIR,
    output_path: Path = BACKTESTS_DIR / "backtest_baselines.csv",
    min_train_races: int = 20,
) -> pd.DataFrame:
    """Load the season parquets, run the baselines and write the race scores."""
    data = load_all_results(data_dir)
    results = run_backtest(data, BASELINE_FACTORIES, min_train_races=min_train_races)
    _write_csv(results, output_path)
    return results


def feature_experiments(
    config: FeatureConfig | None = None,
) -> dict[str, Callable[[], RacePredictor]]:
    """Ridge experiments in which the feature groups are added one by one, cumulatively."""
    config = config or FeatureConfig()
    experiments: dict[str, Callable[[], RacePredictor]] = {}
    enabled = config.enabled_groups
    for count, group in enumerate(enabled, start=1):
        columns = feature_columns(replace(config, groups=tuple(enabled[:count])))
        experiments[f"ridge_upto_{group}"] = partial(RidgeFeaturePredictor, columns)
    return experiments


def run_feature_backtest(
    data_dir: Path = RAW_DIR,
    output_path: Path = BACKTESTS_DIR / "backtest_features.csv",
    min_train_races: int = 20,
    config: FeatureConfig | None = None,
) -> pd.DataFrame:
    """Score the baselines and the cumulative feature experiments on exactly the same races.

    The features are built once on all data; that is leakage-free because every feature of
    race N uses only earlier races and the qualifying of race N (see the leakage tests).
    """
    config = config or FeatureConfig()
    data = build_features(load_all_results(data_dir), config)
    predictors = {**BASELINE_FACTORIES, **feature_experiments(config)}
    results = run_backtest(data, predictors, min_train_races=min_train_races)
    _write_csv(results, output_path)
    return results
