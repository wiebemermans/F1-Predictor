"""Build the feature table: raw columns, `race_index` and the enabled feature groups."""

from __future__ import annotations

import logging
import math
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

import pandas as pd

from f1_predictor.data.load import load_all_results
from f1_predictor.data.parse import QUALI_TIME_COLUMNS
from f1_predictor.paths import PROCESSED_DIR, RAW_DIR

from .elo import ELO_COLUMNS, EloParams, check_k_factor, check_reversion, elo
from .groups import (
    championship,
    circuit_history,
    driver_form,
    quali_pace,
    starting_position,
    team_form,
    teammate,
)

log = logging.getLogger(__name__)

# Fixed order: also determines the column order in the feature table and the cumulative
# experiments of the feature backtest. New groups go at the end, so earlier experiments stay
# the same.
FEATURE_GROUPS: dict[str, Callable[[pd.DataFrame, FeatureConfig], pd.DataFrame]] = {
    "starting_position": starting_position,
    "driver_form": driver_form,
    "team_form": team_form,
    "championship": championship,
    "circuit_history": circuit_history,
    "teammate": teammate,
    "quali_pace": quali_pace,
    "elo": elo,
}

REQUIRED_COLUMNS = frozenset(
    {
        "season",
        "round",
        "driver_id",
        "constructor_id",
        "circuit_id",
        "quali_position",
        "finish_position",
        "status",
        "points",
        "sprint_points",
    }
)

# Raw columns that only one group needs, checked only when that group is enabled.
GROUP_REQUIRED_COLUMNS: dict[str, frozenset[str]] = {
    "quali_pace": frozenset(QUALI_TIME_COLUMNS),
    "elo": frozenset({"position_text"}),
}


def _is_positive_int(value: object) -> bool:
    return isinstance(value, int) and not isinstance(value, bool) and value > 0


@dataclass(frozen=True)
class FeatureConfig:
    """Which feature groups are enabled and with which windows they are computed.

    The CLI reads these values from the `features` section of `config/config.yaml`; the
    defaults here are the same as in that file.
    """

    groups: tuple[str, ...] = tuple(FEATURE_GROUPS)
    form_windows: tuple[int, ...] = (3, 5)
    rate_window: int = 10
    circuit_shrinkage: float = 3.0
    # Chosen by the Elo stage of `f1 tune` (`f1 tune --elo-only`, see docs/model.md).
    elo_k_driver: float = 16.0
    elo_k_team: float = 64.0
    elo_reversion_driver: float = 0.25
    elo_reversion_team: float = 0.5

    def __post_init__(self) -> None:
        # Lists (e.g. from YAML) become tuples, so the config stays immutable.
        object.__setattr__(self, "groups", tuple(self.groups))
        object.__setattr__(self, "form_windows", tuple(self.form_windows))

        if not self.groups:
            raise ValueError("Choose at least one feature group")
        unknown = [group for group in self.groups if group not in FEATURE_GROUPS]
        if unknown:
            raise ValueError(
                f"Unknown feature groups: {unknown}; choose from {list(FEATURE_GROUPS)}"
            )
        if len(set(self.groups)) != len(self.groups):
            raise ValueError("Every feature group may occur only once")
        if not self.form_windows or not all(map(_is_positive_int, self.form_windows)):
            raise ValueError("form_windows must contain positive integers")
        if len(set(self.form_windows)) != len(self.form_windows):
            raise ValueError("form_windows must not contain duplicate windows")
        if not _is_positive_int(self.rate_window):
            raise ValueError("rate_window must be a positive integer")
        shrinkage = self.circuit_shrinkage
        if (
            isinstance(shrinkage, bool)
            or not isinstance(shrinkage, int | float)
            or not math.isfinite(shrinkage)
            or shrinkage < 0
        ):
            raise ValueError("circuit_shrinkage must be a finite, non-negative number")
        check_k_factor(self.elo_k_driver, "elo_k_driver")
        check_k_factor(self.elo_k_team, "elo_k_team")
        check_reversion(self.elo_reversion_driver, "elo_reversion_driver")
        check_reversion(self.elo_reversion_team, "elo_reversion_team")

    @property
    def enabled_groups(self) -> list[str]:
        """Enabled groups in the fixed order of `FEATURE_GROUPS`."""
        return [group for group in FEATURE_GROUPS if group in self.groups]

    @property
    def elo_params(self) -> EloParams:
        """The four Elo numbers as `EloParams` (used by the `elo` group and `EloPredictor`)."""
        return EloParams(
            self.elo_k_driver,
            self.elo_k_team,
            self.elo_reversion_driver,
            self.elo_reversion_team,
        )


def group_columns(group: str, config: FeatureConfig) -> list[str]:
    """Names of the feature columns that one group yields with this config."""
    windows = config.form_windows
    rate = config.rate_window
    columns = {
        "starting_position": ["start_position", "start_quali_missing"],
        "driver_form": [
            *(f"driver_finish_mean_{window}" for window in windows),
            *(f"driver_points_mean_{window}" for window in windows),
            f"driver_retirement_rate_{rate}",
        ],
        "team_form": [
            *(f"team_finish_mean_{window}" for window in windows),
            *(f"team_points_mean_{window}" for window in windows),
        ],
        "championship": ["champ_points_before", "champ_position_before"],
        "circuit_history": ["circuit_prior_races", "circuit_delta_shrunk"],
        "teammate": ["teammate_quali_gap", f"teammate_beat_rate_{rate}"],
        "quali_pace": ["quali_gap_pct"],
        "elo": list(ELO_COLUMNS),
    }
    if group not in columns:
        raise ValueError(f"Unknown feature group: {group}")
    return columns[group]


def feature_columns(config: FeatureConfig | None = None) -> list[str]:
    """All feature columns for the config; models read only these columns."""
    config = config or FeatureConfig()
    return [column for group in config.enabled_groups for column in group_columns(group, config)]


def add_race_index(df: pd.DataFrame) -> pd.DataFrame:
    """Add `race_index`: chronological race number 0..n-1 on (`season`, `round`)."""
    race_index = df.groupby(["season", "round"], sort=True).ngroup().astype("int64")
    return df.assign(race_index=race_index)


def _validate_input(df: pd.DataFrame, config: FeatureConfig) -> None:
    missing = REQUIRED_COLUMNS.difference(df.columns)
    if missing:
        raise ValueError(f"Data lacks required columns: {sorted(missing)}")
    for group in config.enabled_groups:
        missing = GROUP_REQUIRED_COLUMNS.get(group, frozenset()).difference(df.columns)
        if missing:
            raise ValueError(
                f"Feature group {group} needs the columns {sorted(missing)}; season files from "
                "before they existed are refreshed by `uv run f1 fetch`"
            )
    if df.empty:
        raise ValueError("Cannot build features on empty data")
    if not df.index.is_unique:
        raise ValueError("The index of the data must be unique")
    if df[["season", "round", "driver_id"]].isna().any().any():
        raise ValueError("season, round and driver_id must be complete")
    if df.duplicated(["season", "round", "driver_id"]).any():
        raise ValueError("(season, round, driver_id) must be unique")
    clashes = {"race_index", *feature_columns(config)}.intersection(df.columns)
    if clashes:
        raise ValueError(f"Data already contains feature columns: {sorted(clashes)}")


def build_features(df: pd.DataFrame, config: FeatureConfig | None = None) -> pd.DataFrame:
    """Return a new table: raw columns + `race_index` + feature columns.

    Index and row order stay equal to the input; the raw columns are not
    modified. Labels such as `finish_position` stay for training, but must
    never be used as a feature; use `feature_columns(config)` for that.
    """
    config = config or FeatureConfig()
    _validate_input(df, config)
    table = add_race_index(df)
    parts = [FEATURE_GROUPS[group](table, config) for group in config.enabled_groups]
    return pd.concat([table, *parts], axis=1)


def write_feature_table(
    raw_dir: Path = RAW_DIR,
    output_path: Path = PROCESSED_DIR / "features.parquet",
    config: FeatureConfig | None = None,
) -> pd.DataFrame:
    """Build the feature table from all season parquets and write it atomically."""
    config = config or FeatureConfig()
    table = build_features(load_all_results(raw_dir), config)

    output_path.parent.mkdir(parents=True, exist_ok=True)
    temporary_path = output_path.with_suffix(output_path.suffix + ".tmp")
    table.to_parquet(temporary_path, index=False)
    temporary_path.replace(output_path)
    log.info(
        "Feature table: %d rows, %d races, %d features -> %s",
        len(table),
        table["race_index"].nunique(),
        len(feature_columns(config)),
        output_path,
    )
    return table
