import copy
import json
from datetime import date

import pytest
import yaml
from typer.testing import CliRunner

from f1_predictor import cli
from f1_predictor.config import (
    BacktestConfig,
    ConfigError,
    DataConfig,
    load_config,
    parse_config,
)
from f1_predictor.features.build import FeatureConfig
from f1_predictor.models.odds import OddsConfig

MODEL = {
    "final": "xgb_ranker",
    "tuned": {
        "ridge": {"feature_set": "upto_championship", "params": {"alpha": 10.0}},
        "xgb_ranker": {"feature_set": "all", "params": {"max_depth": 2, "n_estimators": 50}},
    },
}


def _raw(**sections) -> dict:
    return {"model": copy.deepcopy(MODEL), **sections}


def _write(tmp_path, raw) -> str:
    path = tmp_path / "config.yaml"
    path.write_text(yaml.safe_dump(raw), encoding="utf-8")
    return str(path)


# --- Loading and defaults ---


def test_committed_config_loads_with_tuned_choices():
    config = load_config()

    assert config.final_spec.name == "xgb_ranker_d2_n50_classified_all"
    assert list(config.model.tuned) == ["ridge", "xgb_regressor", "xgb_ranker", "xgb_ranker_ndcg"]
    assert config.features == FeatureConfig()
    assert config.backtest.min_train_races == 20
    assert config.data == DataConfig(start_season=2014, end_season=None)


def test_missing_sections_get_defaults_and_lists_become_tuples():
    config = parse_config(_raw(features={"form_windows": [2, 4]}))

    assert config.data == DataConfig()
    assert config.backtest == BacktestConfig()
    assert config.features.form_windows == (2, 4)
    assert config.features.groups == FeatureConfig().groups
    assert config.model.tuned["ridge"].params == {"alpha": 10.0}


def test_to_dict_is_json_and_reads_back_to_the_same_config():
    config = load_config()

    text = json.dumps(config.to_dict())

    assert parse_config(json.loads(text)) == config


def test_an_odds_section_loads_into_odds_config(tmp_path):
    path = tmp_path / "config.yaml"
    path.write_text(
        "model:\n"
        "  final: xgb_ranker\n"
        "  tuned:\n"
        "    xgb_ranker: {params: {max_depth: 2}}\n"
        "odds:\n"
        "  temperature: 0.1384\n"
        "  retirement: none\n",
        encoding="utf-8",
    )

    assert load_config(path).odds == OddsConfig(temperature=0.1384, retirement="none")
    assert parse_config(_raw(odds={"temperature": 0.2})).odds == OddsConfig(0.2, "recent")


def test_a_missing_odds_section_gives_no_odds_not_defaults():
    assert parse_config(_raw()).odds is None


def test_an_odds_key_without_fields_is_rejected_instead_of_switching_odds_off(tmp_path):
    # `odds:` with its lines commented out is read as null; that must not silently drop the odds.
    with pytest.raises(ConfigError, match="odds:.*empty"):
        parse_config(_raw(odds=None))
    path = tmp_path / "config.yaml"
    path.write_text(yaml.safe_dump(_raw()) + "odds:\n  # temperature: 0.15\n", encoding="utf-8")
    with pytest.raises(ConfigError, match="odds:.*empty"):
        load_config(path)


def test_an_empty_odds_section_is_rejected_because_the_temperature_has_no_default():
    with pytest.raises(ConfigError, match="odds:.*temperature"):
        parse_config(_raw(odds={}))


@pytest.mark.parametrize(
    ("odds", "message"),
    [
        ({"temperature": 0.1, "seed": 1}, "Unknown key.*odds"),
        ({"temp": 0.1}, "Unknown key.*odds"),
        ({"temperature": 0}, "odds:.*temperature"),
        ({"temperature": -0.1}, "odds:.*temperature"),
        ({"temperature": True}, "odds:.*temperature"),
        ({"temperature": "0.1"}, "odds:.*temperature"),
        ({"temperature": float("inf")}, "odds:.*temperature"),
        ({"temperature": 0.1, "retirement": "all"}, "odds:.*retirement"),
        ([0.1], "odds must be a section"),
    ],
)
def test_invalid_odds_section_is_rejected(odds, message):
    with pytest.raises(ConfigError, match=message):
        parse_config(_raw(odds=odds))


def test_odds_survive_the_round_trip_and_are_absent_without_odds():
    with_odds = parse_config(_raw(odds={"temperature": 0.1384, "retirement": "none"}))
    without_odds = parse_config(_raw())

    assert with_odds.to_dict()["odds"] == {"temperature": 0.1384, "retirement": "none"}
    assert parse_config(json.loads(json.dumps(with_odds.to_dict()))) == with_odds
    assert "odds" not in without_odds.to_dict()
    assert parse_config(without_odds.to_dict()) == without_odds


def test_end_season_defaults_to_current_year():
    assert DataConfig().resolved_end_season(today=date(2027, 2, 1)) == 2027
    assert DataConfig(end_season=2025).resolved_end_season(today=date(2027, 2, 1)) == 2025


# --- Validation ---


@pytest.mark.parametrize(
    ("raw", "message"),
    [
        (None, "empty"),
        ({"data": {}}, "required model section"),
        (_raw(extra={}), "Unknown key"),
        (_raw(data={"start": 2014}), "Unknown key.*data"),
        (_raw(data=5), "data must be a section"),
        (_raw(data={"start_season": 2020, "end_season": 2019}), "end_season"),
        (_raw(data={"start_season": 1900}), "start_season"),
        (_raw(backtest={"min_train_races": -1}), "min_train_races"),
        (_raw(features={"groups": ["unknown"]}), "Unknown feature groups"),
        (_raw(features={"elo_k_driver": 0}), "features.*elo_k_driver"),
        (_raw(features={"elo_reversion_team": 1.5}), "features.*elo_reversion_team"),
        (_raw(features={"groups": ["starting_position"]}), "features.groups lacks"),
        ({"model": {"tuned": MODEL["tuned"]}}, "required key: final"),
        ({"model": {"final": "lasso", "tuned": MODEL["tuned"]}}, "final .*lasso"),
        ({"model": {"final": "x", "tuned": {"lasso": {}}}}, "Unknown model family.*lasso"),
        (
            {"model": {"final": "xgb_ranker", "tuned": {"xgb_ranker": {"set": "all"}}}},
            "Unknown key.*model.tuned.xgb_ranker",
        ),
    ],
)
def test_invalid_config_is_rejected_with_the_offending_key(raw, message):
    with pytest.raises(ConfigError, match=message):
        parse_config(raw)


@pytest.mark.parametrize(
    ("family", "params", "message"),
    [
        ("xgb_ranker", {"max_dept": 2}, "Unknown XGBoost parameter.*max_dept"),
        ("xgb_ranker", {"subsample": 0.8}, "subsample.*not reproducible"),
        ("xgb_regressor", {"n_jobs": 4}, "n_jobs.*runtime setting"),
        ("xgb_regressor", {"objective": "reg:absoluteerror"}, "objective"),
        ("ridge", {"max_depth": 2}, "ridge: max_depth"),
        ("xgb_ranker", {"max_depth": [2, 3]}, "single number"),
    ],
)
def test_invalid_model_parameters_are_rejected(family, params, message):
    raw = {"model": {"final": family, "tuned": {family: {"feature_set": "all", "params": params}}}}

    with pytest.raises(ConfigError, match=message):
        parse_config(raw)


@pytest.mark.parametrize("family", ["ridge", "xgb_ranker"])
@pytest.mark.parametrize("half_life", [0, -3, True, "24", float("nan")])
def test_invalid_half_life_is_rejected(family, half_life):
    params = {"half_life": half_life}
    raw = {"model": {"final": family, "tuned": {family: {"feature_set": "all", "params": params}}}}

    with pytest.raises(ConfigError, match="half_life"):
        parse_config(raw)


@pytest.mark.parametrize(("family", "params"), [("ridge", {"alpha": 10.0}), ("xgb_ranker", {})])
def test_half_life_is_allowed_for_every_family(family, params):
    raw = {"final": family, "tuned": {family: {"params": {**params, "half_life": 24}}}}

    spec = parse_config({"model": raw}).final_spec

    assert spec.params["half_life"] == 24
    assert spec.name.endswith("_h24_all")


def test_a_config_file_with_the_classified_label_loads_into_a_spec_with_that_name(tmp_path):
    path = tmp_path / "config.yaml"
    path.write_text(
        "model:\n"
        "  final: xgb_ranker\n"
        "  tuned:\n"
        "    xgb_ranker:\n"
        "      feature_set: all\n"
        "      params: {max_depth: 2, n_estimators: 50, label: classified}\n"
        "    ridge:\n"
        "      params: {alpha: 10.0, label: classified, half_life: 24}\n",
        encoding="utf-8",
    )

    config = load_config(path)

    assert config.final_spec.params == {"max_depth": 2, "n_estimators": 50, "label": "classified"}
    assert config.final_spec.name == "xgb_ranker_d2_n50_classified_all"
    assert config.model.tuned["ridge"].name == "ridge_a10_classified_h24_all"


@pytest.mark.parametrize("family", ["ridge", "xgb_ranker"])
@pytest.mark.parametrize("label", ["official", True, 1])
def test_invalid_label_is_rejected(family, label):
    raw = {"model": {"final": family, "tuned": {family: {"params": {"label": label}}}}}

    with pytest.raises(ConfigError, match="label"):
        parse_config(raw)


def test_load_config_reports_missing_file_and_invalid_yaml(tmp_path):
    with pytest.raises(ConfigError, match="not found"):
        load_config(tmp_path / "missing.yaml")

    broken = tmp_path / "broken.yaml"
    broken.write_text("model: [not closed", encoding="utf-8")
    with pytest.raises(ConfigError, match="not valid YAML"):
        load_config(broken)


# --- CLI with --config ---


def test_cli_stops_with_readable_error_for_invalid_config(tmp_path, caplog):
    path = _write(tmp_path, _raw(backtest={"min_train_race": 20}))

    result = CliRunner().invoke(cli.app, ["--config", path, "features"])

    assert result.exit_code == 1
    assert "min_train_race" in caplog.text


def test_cli_stops_when_config_file_is_missing(tmp_path, caplog):
    result = CliRunner().invoke(cli.app, ["--config", str(tmp_path / "x.yaml"), "features"])

    assert result.exit_code == 1
    assert "not found" in caplog.text


def test_cli_fetch_uses_configured_seasons(tmp_path, monkeypatch):
    calls = []
    monkeypatch.setattr(
        cli, "fetch_seasons", lambda start, end, force: calls.append((start, end, force)) or []
    )
    path = _write(tmp_path, _raw(data={"start_season": 2020, "end_season": 2021}))

    default = CliRunner().invoke(cli.app, ["--config", path, "fetch"])
    override = CliRunner().invoke(cli.app, ["--config", path, "fetch", "--end", "2020"])

    assert default.exit_code == override.exit_code == 0
    assert calls == [(2020, 2021, False), (2020, 2020, False)]


def test_cli_fetch_fails_when_a_season_fails(tmp_path, monkeypatch, caplog):
    monkeypatch.setattr(cli, "fetch_seasons", lambda start, end, force: [2021])
    path = _write(tmp_path, _raw(data={"start_season": 2020, "end_season": 2021}))

    result = CliRunner().invoke(cli.app, ["--config", path, "fetch"])

    assert result.exit_code == 1
    assert "2021" in caplog.text


def test_cli_fetch_rejects_start_after_end(monkeypatch):
    monkeypatch.setattr(cli, "fetch_seasons", lambda *args, **kwargs: pytest.fail("no fetch"))

    result = CliRunner().invoke(cli.app, ["fetch", "--start", "2025", "--end", "2024"])

    assert result.exit_code == 2  # invalid parameter, as with a typo in the options


@pytest.mark.parametrize(
    ("args", "function"),
    [
        (["backtest", "--suite", "baselines"], "run_baseline_backtest"),
        (["backtest", "--suite", "features"], "run_feature_backtest"),
        (["backtest"], "run_model_backtest"),
        (["tune"], "run_model_tuning"),
        (["tune", "--half-life-only"], "run_half_life_tuning"),
        (["train"], "train_final_model"),
        (["predict", "--season", "2026", "--round", "1"], "predict_race"),
        (["evaluate"], "evaluate_predictions"),
        (["elo"], "load_all_results"),
    ],
)
def test_cli_points_to_fetch_when_raw_data_is_missing(args, function, monkeypatch, caplog):
    def missing_data(*_args, **_kwargs):
        raise FileNotFoundError("No results_*.parquet files found in data/raw")

    monkeypatch.setattr(cli, function, missing_data)

    result = CliRunner().invoke(cli.app, args)

    assert result.exit_code == 1
    assert cli.MISSING_DATA_HINT in caplog.text
