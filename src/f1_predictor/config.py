"""Project configuration from `config/config.yaml`: data, features, models and backtest.

The CLI reads this file and passes the settings as explicit arguments to the
library functions. Fields, defaults and allowed values are described in `docs/usage.md`.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field, fields
from datetime import date
from pathlib import Path
from typing import Any

import yaml

from f1_predictor.features.build import FeatureConfig
from f1_predictor.models.odds import OddsConfig
from f1_predictor.models.train import FEATURE_SETS, MODEL_FAMILIES, ModelSpec
from f1_predictor.paths import CONFIG_PATH

FIRST_F1_SEASON = 1950


class ConfigError(ValueError):
    """The configuration file is missing or contains an invalid value."""


def _is_int(value: object) -> bool:
    return isinstance(value, int) and not isinstance(value, bool)


@dataclass(frozen=True)
class DataConfig:
    """Which seasons `f1 fetch` fetches by default; `end_season=None` is the current year."""

    start_season: int = 2014
    end_season: int | None = None

    def __post_init__(self) -> None:
        if not _is_int(self.start_season) or self.start_season < FIRST_F1_SEASON:
            raise ValueError(f"start_season must be an integer from {FIRST_F1_SEASON} onwards")
        if self.end_season is not None and (
            not _is_int(self.end_season) or self.end_season < self.start_season
        ):
            raise ValueError("end_season must be empty or an integer ≥ start_season")

    def resolved_end_season(self, today: date | None = None) -> int:
        """The last season; without `end_season` the calendar year of today."""
        if self.end_season is not None:
            return self.end_season
        return (today or date.today()).year


@dataclass(frozen=True)
class BacktestConfig:
    """Settings of the walk-forward backtest and the minimum history for `predict`."""

    min_train_races: int = 20

    def __post_init__(self) -> None:
        if not _is_int(self.min_train_races) or self.min_train_races < 0:
            raise ValueError("min_train_races must be a non-negative integer")


@dataclass(frozen=True)
class ModelConfig:
    """The chosen configuration per model family (`tuned`) and which of them is the final model."""

    final: str
    tuned: Mapping[str, ModelSpec]

    def __post_init__(self) -> None:
        object.__setattr__(self, "tuned", dict(self.tuned))
        if not self.tuned:
            raise ValueError("tuned must contain at least one model")
        for family, spec in self.tuned.items():
            if spec.family != family:
                raise ValueError(f"tuned.{family} contains a model of family {spec.family}")
        if self.final not in self.tuned:
            raise ValueError(f"final ({self.final}) must be one of the models in tuned")

    @property
    def final_spec(self) -> ModelSpec:
        return self.tuned[self.final]


@dataclass(frozen=True)
class ProjectConfig:
    """The full configuration; every section except `model` and `odds` has defaults.

    `odds=None` (no `odds` section) means no odds: there is deliberately no default temperature,
    because a wrong one would silently give miscalibrated odds.
    """

    model: ModelConfig
    data: DataConfig = field(default_factory=DataConfig)
    features: FeatureConfig = field(default_factory=FeatureConfig)
    backtest: BacktestConfig = field(default_factory=BacktestConfig)
    odds: OddsConfig | None = None

    def __post_init__(self) -> None:
        # A model can only train on feature groups that are also built.
        enabled = set(self.features.groups)
        for family, spec in self.model.tuned.items():
            missing = [group for group in FEATURE_SETS[spec.feature_set] if group not in enabled]
            if missing:
                raise ValueError(
                    f"model.tuned.{family} uses feature set {spec.feature_set}, but "
                    f"features.groups lacks {missing}"
                )

    @property
    def final_spec(self) -> ModelSpec:
        """The final model: trained by `f1 train` and used by `f1 predict`."""
        return self.model.final_spec

    def to_dict(self) -> dict[str, Any]:
        """The same structure as `config.yaml`, so that `parse_config` can read it back."""
        payload: dict[str, Any] = {
            "data": {
                "start_season": self.data.start_season,
                "end_season": self.data.end_season,
            },
            "features": {
                "groups": list(self.features.groups),
                "form_windows": list(self.features.form_windows),
                "rate_window": self.features.rate_window,
                "circuit_shrinkage": self.features.circuit_shrinkage,
                "elo_k_driver": self.features.elo_k_driver,
                "elo_k_team": self.features.elo_k_team,
                "elo_reversion_driver": self.features.elo_reversion_driver,
                "elo_reversion_team": self.features.elo_reversion_team,
            },
            "model": {
                "final": self.model.final,
                "tuned": {
                    family: {"feature_set": spec.feature_set, "params": dict(spec.params)}
                    for family, spec in self.model.tuned.items()
                },
            },
            "backtest": {"min_train_races": self.backtest.min_train_races},
        }
        if self.odds is not None:
            payload["odds"] = {
                "temperature": self.odds.temperature,
                "retirement": self.odds.retirement,
            }
        return payload


def _mapping(value: object, where: str) -> Mapping[str, Any]:
    if not isinstance(value, Mapping):
        raise ConfigError(f"{where} must be a section with keys")
    return value


def _check_keys(section: Mapping[str, Any], allowed: set[str], where: str) -> None:
    unknown = sorted(str(key) for key in section if key not in allowed)
    if unknown:
        raise ConfigError(f"Unknown key(s) in {where}: {unknown}; choose from {sorted(allowed)}")


def _section(raw: object, cls: type, where: str) -> Any:
    """Build a dataclass from a section; a missing section gives the defaults."""
    if raw is None:
        return cls()
    section = _mapping(raw, where)
    _check_keys(section, {item.name for item in fields(cls)}, where)
    try:
        return cls(**section)
    except (TypeError, ValueError) as error:
        raise ConfigError(f"{where}: {error}") from error


def _odds_section(raw: object) -> OddsConfig | None:
    """The optional `odds` section; unlike the others, a missing section gives no odds."""
    if raw is None:
        return None
    section = _mapping(raw, "odds")
    _check_keys(section, {"temperature", "retirement"}, "odds")
    try:
        return OddsConfig(**section)
    except (TypeError, ValueError) as error:
        raise ConfigError(f"odds: {error}") from error


def _model_section(raw: object) -> ModelConfig:
    section = _mapping(raw, "model")
    _check_keys(section, {"final", "tuned"}, "model")
    for key in ("final", "tuned"):
        if key not in section:
            raise ConfigError(f"model lacks required key: {key}")
    tuned: dict[str, ModelSpec] = {}
    for family, raw_spec in _mapping(section["tuned"], "model.tuned").items():
        where = f"model.tuned.{family}"
        if family not in MODEL_FAMILIES:
            raise ConfigError(
                f"Unknown model family in model.tuned: {family}; choose from {list(MODEL_FAMILIES)}"
            )
        spec_section = _mapping(raw_spec, where)
        _check_keys(spec_section, {"feature_set", "params"}, where)
        params = spec_section.get("params") or {}
        try:
            tuned[family] = ModelSpec(
                family,
                spec_section.get("feature_set", "all"),
                _mapping(params, f"{where}.params"),
            )
        except ValueError as error:
            raise ConfigError(f"{where}: {error}") from error
    try:
        return ModelConfig(final=section["final"], tuned=tuned)
    except ValueError as error:
        raise ConfigError(f"model: {error}") from error


def parse_config(raw: object) -> ProjectConfig:
    """Validate the parsed YAML structure and build the configuration."""
    if raw is None:
        raise ConfigError("The configuration is empty; the model section is required")
    root = _mapping(raw, "The configuration")
    _check_keys(root, {"data", "features", "model", "backtest", "odds"}, "the configuration")
    if "model" not in root:
        raise ConfigError("The configuration lacks the required model section")
    model = _model_section(root["model"])
    data = _section(root.get("data"), DataConfig, "data")
    features = _section(root.get("features"), FeatureConfig, "features")
    backtest = _section(root.get("backtest"), BacktestConfig, "backtest")
    if "odds" in root and root["odds"] is None:
        # `odds:` with its lines commented out: refuse instead of silently switching odds off.
        raise ConfigError(
            "odds: the section is empty; give a temperature (and a retirement) or remove it"
        )
    odds = _odds_section(root.get("odds"))
    try:
        return ProjectConfig(
            model=model, data=data, features=features, backtest=backtest, odds=odds
        )
    except ValueError as error:
        raise ConfigError(str(error)) from error


def load_config(path: Path = CONFIG_PATH) -> ProjectConfig:
    """Read and validate a configuration file; errors become a `ConfigError` with the path."""
    if not path.is_file():
        raise ConfigError(f"Configuration file not found: {path}")
    try:
        raw = yaml.safe_load(path.read_text(encoding="utf-8"))
    except yaml.YAMLError as error:
        raise ConfigError(f"{path} is not valid YAML: {error}") from error
    try:
        return parse_config(raw)
    except ConfigError as error:
        raise ConfigError(f"{path}: {error}") from error
