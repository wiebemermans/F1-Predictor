import dataclasses
import json
import logging
from types import SimpleNamespace

import joblib
import numpy as np
import pandas as pd
import pytest
import yaml
from typer.testing import CliRunner

from f1_predictor import cli
from f1_predictor.config import ProjectConfig, load_config
from f1_predictor.data.load import load_all_results
from f1_predictor.evaluation import model_selection
from f1_predictor.evaluation.backtest import BASELINE_FACTORIES, run_backtest
from f1_predictor.evaluation.model_selection import (
    HALF_LIVES,
    SUMMARY_COLUMNS,
    comparison_payload,
    half_life_candidates,
    run_half_life_tuning,
    run_model_backtest,
    run_model_tuning,
    select_configured_models,
    select_final_model,
    select_tuned_models,
    stage_one_winners,
    summarize_backtest,
    summarize_periods,
    tuning_candidates,
    write_comparison_json,
)
from f1_predictor.evaluation.odds import select_odds
from f1_predictor.features.build import (
    FEATURE_GROUPS,
    FeatureConfig,
    build_features,
    feature_columns,
)
from f1_predictor.models.boosting import DEFAULT_XGB_THREADS
from f1_predictor.models.common import CLASSIFIED
from f1_predictor.models.odds import OddsConfig
from f1_predictor.models.train import FEATURE_SETS, ModelSpec, train_final_model
from f1_predictor.paths import BACKTESTS_DIR, CONFIG_PATH

POINTS = {1: 25.0, 2: 18.0, 3: 15.0, 4: 12.0, 5: 10.0}
SMALL_XGB = {"max_depth": 2, "n_estimators": 5}
SMALL_SPECS = [
    ModelSpec("ridge", "upto_championship", {"alpha": 1.0}),
    ModelSpec("xgb_regressor", "all", SMALL_XGB),
    ModelSpec("xgb_ranker", "all", SMALL_XGB),
]


@pytest.fixture(autouse=True)
def checkpoint_dir(tmp_path, monkeypatch):
    """`f1 tune` clears and removes its checkpoint folder: never the one under data/."""
    path = tmp_path / "checkpoints"
    monkeypatch.setattr(cli, "TUNING_CHECKPOINT_DIR", path)
    return path


def _odds_tuning_summary(
    model: str = "m", best: tuple[float, str] = (0.15, "recent")
) -> pd.DataFrame:
    """Odds tuning rows (the columns the rule reads) in which `best` has the lowest Brier score."""
    rows = [
        {
            "model": model,
            "retirement": retirement,
            "multiplier": multiplier,
            "temperature": temperature,
            "brier_mean": 0.08 if (temperature, retirement) == best else 0.09 + 0.001 * multiplier,
        }
        for multiplier, temperature in ((0.5, 0.1), (0.75, 0.15), (1.0, 0.2))
        for retirement in ("recent", "none")
    ]
    return pd.DataFrame(rows)


def _odds_backtest_frames() -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """The three frames of `run_odds_backtest`, reduced to what `odds_payload` reads."""
    summary = pd.DataFrame(
        {"period": ["all"], "forecast": ["m"], "races": [1], "brier_mean": [float("nan")]}
    )
    reliability = pd.DataFrame({"period": ["all"], "forecast": ["m"], "event": ["win"]})
    return pd.DataFrame(), summary, reliability


@pytest.fixture(autouse=True)
def odds_stages(monkeypatch):
    """The CLI tests never run the odds stages (they read data/): stubs that record their calls."""
    calls = SimpleNamespace(tuning=[], backtest=[])

    def tuning(summary, half_life_summary, **kw):
        calls.tuning.append((summary, half_life_summary, kw))
        return _odds_tuning_summary()

    def backtest(**kw):
        calls.backtest.append(kw)
        return _odds_backtest_frames()

    monkeypatch.setattr(cli, "run_odds_tuning", tuning)
    monkeypatch.setattr(cli, "run_odds_backtest", backtest)
    return calls


def _config_file(tmp_path, odds: dict | None, name: str = "config.yaml"):
    """The real configuration with another `odds` section (or none): never the committed one."""
    raw = yaml.safe_load(CONFIG_PATH.read_text(encoding="utf-8"))
    raw.pop("odds", None)
    if odds is not None:
        raw["odds"] = odds
    path = tmp_path / name
    path.write_text(yaml.safe_dump(raw), encoding="utf-8")
    return path


def _raw_dir(tmp_path, seasons=range(2020, 2024), rounds: int = 3, n_drivers: int = 6):
    """Raw season files: finish = qualifying with two swapped drivers each time."""
    rng = np.random.default_rng(0)
    raw_dir = tmp_path / "raw"
    raw_dir.mkdir()
    for season in seasons:
        frames = []
        for round_ in range(1, rounds + 1):
            quali = rng.permutation(n_drivers) + 1
            finish = quali.copy()
            first, second = rng.choice(n_drivers, 2, replace=False)
            finish[[first, second]] = finish[[second, first]]
            frames.append(
                pd.DataFrame(
                    {
                        "season": season,
                        "round": round_,
                        "race_name": f"Race {season}-{round_}",
                        "circuit_id": f"circuit_{round_}",
                        "driver_id": [f"d{index}" for index in range(n_drivers)],
                        "constructor_id": [f"team_{index // 2}" for index in range(n_drivers)],
                        "grid": quali,
                        "quali_position": pd.array(quali, dtype="Int64"),
                        "q1_seconds": 81.0 + 0.3 * quali,
                        "q2_seconds": 80.5 + 0.2 * quali,
                        "q3_seconds": 80.0 + 0.1 * quali,
                        "finish_position": finish,
                        "position_text": [str(position) for position in finish],
                        "status": "Finished",
                        "points": [POINTS.get(position, 0.0) for position in finish],
                        "laps": 50,
                        "sprint_points": 0.0,
                    }
                )
            )
        pd.concat(frames, ignore_index=True).to_parquet(
            raw_dir / f"results_{season}.parquet", index=False
        )
    return raw_dir


GRID_XGB = {"max_depth": 1, "n_estimators": 50}  # a point of the real tuning grid
GRID_WINNERS = [
    ModelSpec("ridge", "all", {"alpha": 100.0}),
    ModelSpec("xgb_regressor", "all", GRID_XGB),
    ModelSpec("xgb_ranker", "all", GRID_XGB),
    ModelSpec("xgb_ranker_ndcg", "all", GRID_XGB),
]


def _grid_summary(winners: list[ModelSpec]) -> pd.DataFrame:
    """Tuning summary of the whole grid: the `winners` have the lowest MAE, all others 3.5."""
    names = {spec.name for spec in winners}
    models = [*BASELINE_FACTORIES, *(spec.name for spec in tuning_candidates())]
    return pd.DataFrame(
        {
            "model": models,
            "mae_positions": [3.0 if model in names else 3.5 for model in models],
            "podium_overlap": 2.0,
            "winner_hit": 0.5,
        }
    )


def _half_life_summary(grid: pd.DataFrame, half_life_mae_gain: float = -0.1) -> pd.DataFrame:
    """Second-stage rows for the winners of `grid`; a weighted model differs by the given gain."""
    scores = grid.set_index("model")
    rows = [scores.loc[[*BASELINE_FACTORIES]].reset_index()]
    for spec in half_life_candidates(stage_one_winners(grid)):
        plain = {key: value for key, value in spec.params.items() if key != "half_life"}
        row = scores.loc[[ModelSpec(spec.family, spec.feature_set, plain).name]].copy()
        row.index = [spec.name]
        if "half_life" in spec.params:
            row["mae_positions"] += half_life_mae_gain
        rows.append(row.rename_axis("model").reset_index())
    return pd.concat(rows, ignore_index=True)


def _without_half_life(spec: ModelSpec) -> ModelSpec:
    """The grid configuration behind `spec`: the same, without recency weights."""
    plain = {key: value for key, value in spec.params.items() if key != "half_life"}
    return ModelSpec(spec.family, spec.feature_set, plain)


def _configured_half_life_summary(grid: pd.DataFrame) -> pd.DataFrame:
    """A second stage on `grid` in which exactly the models of `config/config.yaml` win.

    Weighted models are worse by default; the configured ones (with or without a half-life) get
    the lowest MAE, so the CLI tests keep working whatever half-life the configuration has.
    """
    configured = {spec.name for spec in load_config().model.tuned.values()}
    summary = _half_life_summary(grid, half_life_mae_gain=0.1)
    summary.loc[summary["model"].isin(configured), "mae_positions"] -= 0.2
    return summary


@pytest.fixture
def recorded_grid(tmp_path, monkeypatch):
    """A recorded tuning grid that is consistent with `config/config.yaml`; `f1 tune` reads it.

    The committed `output/backtests/model_tuning.csv` is not used: the CLI tests are about the
    command, and the file follows the grid at the moment of the last `f1 tune` run. The configured
    models have the lowest MAE, and the final model also the highest podium overlap.
    """
    config = load_config()
    summary = _grid_summary([_without_half_life(spec) for spec in config.model.tuned.values()])
    final = _without_half_life(config.model.tuned[config.model.final]).name
    summary.loc[summary["model"] == final, "podium_overlap"] = 2.5
    folder = tmp_path / "recorded"
    folder.mkdir()
    summary.to_csv(folder / "model_tuning.csv", index=False)
    monkeypatch.setattr(cli, "BACKTESTS_DIR", folder)
    return pd.read_csv(folder / "model_tuning.csv")


def _results(model: str, maes: list[float], winners: list[int]) -> pd.DataFrame:
    return pd.DataFrame(
        {
            "model": model,
            "season": 2022,
            "round": range(1, len(maes) + 1),
            "mae_positions": maes,
            "spearman": [0.5] * len(maes),
            "winner_hit": winners,
            "podium_overlap": 2,
            "top10_overlap": 8,
            "position_score": 50.0,
        }
    )


# --- Summary ---


def test_summarize_backtest_reports_paired_difference_with_reference():
    results = pd.concat(
        [
            _results("qualifying_position", [2.0, 3.0], [1, 0]),
            _results("model", [1.0, 3.5], [1, 1]),
        ],
        ignore_index=True,
    )

    summary = summarize_backtest(results).set_index("model")

    assert summary.columns.tolist() == SUMMARY_COLUMNS[1:]
    model = summary.loc["model"]
    assert model["races"] == 2
    assert model["mae_positions"] == pytest.approx(2.25)
    assert model["winner_hit"] == pytest.approx(1.0)
    # Differences per race: -1.0 and +0.5.
    assert model["delta_mae"] == pytest.approx(-0.25)
    assert model["delta_mae_se"] == pytest.approx(np.std([-1.0, 0.5], ddof=1) / np.sqrt(2))
    assert model["better_share"] == pytest.approx(0.5)
    assert model["worse_share"] == pytest.approx(0.5)
    reference = summary.loc["qualifying_position"]
    assert reference["delta_mae"] == 0
    assert reference["better_share"] == reference["worse_share"] == 0


def test_summarize_backtest_requires_identical_races():
    results = pd.concat(
        [
            _results("qualifying_position", [2.0, 3.0], [1, 0]),
            _results("model", [1.0], [1]),
        ],
        ignore_index=True,
    )

    with pytest.raises(ValueError, match="the same races"):
        summarize_backtest(results)
    with pytest.raises(ValueError, match="Reference model"):
        summarize_backtest(results, reference="championship_points")


def test_summarize_backtest_averages_position_score_only_over_races_with_a_score():
    model = _results("model", [1.0, 3.5], [1, 1]).assign(position_score=[None, 40.0])
    empty = _results("empty", [1.0, 3.5], [1, 1]).assign(position_score=[None, None])
    results = pd.concat(
        [_results("qualifying_position", [2.0, 3.0], [1, 0]), model, empty], ignore_index=True
    )

    summary = summarize_backtest(results).set_index("model")

    assert summary.loc["model", "position_score"] == pytest.approx(40.0)
    assert summary.loc["model", "races"] == 2
    assert np.isnan(summary.loc["empty", "position_score"])


# --- Model specifications and tuning grid ---


def test_model_spec_builds_named_predictor_with_feature_set():
    spec = ModelSpec("xgb_ranker", "upto_championship", {"max_depth": 3, "n_estimators": 300})

    predictor = spec.predictor()

    assert spec.name == "xgb_ranker_d3_n300_upto_championship"
    assert ModelSpec("ridge", "all", {"alpha": 0.1}).name == "ridge_a0.1_all"
    expected = feature_columns(FeatureConfig(groups=FEATURE_SETS["upto_championship"]))
    assert predictor.feature_columns == expected
    assert predictor.params["max_depth"] == 3


def test_feature_sets_use_known_groups_and_all_keeps_its_meaning():
    # `all` stays the six groups of the earlier tuning runs, so model names in the history keep
    # their meaning; every built group is in at least one feature set.
    used = {group for groups in FEATURE_SETS.values() for group in groups}
    assert used == set(FEATURE_GROUPS)
    assert "quali_pace" not in FEATURE_SETS["all"]
    assert FEATURE_SETS["all_quali_pace"] == tuple(FEATURE_GROUPS)
    columns = ModelSpec("ridge", "upto_championship_quali_pace").feature_columns(FeatureConfig())
    assert columns[-1] == "quali_gap_pct"


def test_model_spec_name_puts_half_life_last_in_any_order():
    first = ModelSpec("xgb_ranker", "all", {"half_life": 24, "max_depth": 2, "n_estimators": 50})
    second = ModelSpec("xgb_ranker", "all", {"max_depth": 2, "n_estimators": 50, "half_life": 24})

    assert first.name == second.name == "xgb_ranker_d2_n50_h24_all"
    assert ModelSpec("ridge", "upto_championship", {"half_life": 12, "alpha": 10.0}).name == (
        "ridge_a10_h12_upto_championship"
    )
    # Without a half-life the name is the same as before.
    assert ModelSpec("xgb_ranker", "all", SMALL_XGB).name == "xgb_ranker_d2_n5_all"


def test_model_spec_name_puts_the_label_before_the_half_life_after_the_other_parameters():
    ranker = ModelSpec(
        "xgb_ranker",
        "all",
        {"half_life": 24, "label": CLASSIFIED, "max_depth": 2, "n_estimators": 50},
    )

    assert ranker.name == "xgb_ranker_d2_n50_classified_h24_all"
    assert ModelSpec("xgb_ranker", "all", {**SMALL_XGB, "label": CLASSIFIED}).name == (
        "xgb_ranker_d2_n5_classified_all"
    )
    assert ModelSpec("ridge", "all", {"label": CLASSIFIED, "alpha": 10.0}).name == (
        "ridge_a10_classified_all"
    )
    ridge = ModelSpec("ridge", "all", {"half_life": 12, "label": CLASSIFIED, "alpha": 10.0})
    assert ridge.name == "ridge_a10_classified_h12_all"


@pytest.mark.parametrize("family", ["ridge", "xgb_regressor", "xgb_ranker", "xgb_ranker_ndcg"])
@pytest.mark.parametrize("label", ["official", "", True, 1, ["classified"]])
def test_model_spec_rejects_an_unknown_label(family, label):
    with pytest.raises(ValueError, match="label must be 'classified'"):
        ModelSpec(family, "all", {"label": label})


def test_model_spec_passes_the_label_to_the_predictor_and_records_it_in_the_parameters():
    ridge = ModelSpec("ridge", "all", {"alpha": 10.0, "label": CLASSIFIED}).predictor()
    ranker = ModelSpec("xgb_ranker", "all", {**SMALL_XGB, "label": CLASSIFIED}).predictor()

    assert ridge.label == CLASSIFIED
    assert ranker.params["label"] == CLASSIFIED
    assert "label" not in ModelSpec("xgb_ranker", "all", SMALL_XGB).predictor().params
    assert ModelSpec("ridge", "all").predictor().label is None
    with pytest.raises(ValueError, match="only alpha, half_life and label are allowed"):
        ModelSpec("ridge", "all", {"depth": 2})


def test_model_spec_passes_half_life_to_the_predictor():
    assert ModelSpec("ridge", "all", {"alpha": 10.0, "half_life": 12}).predictor().half_life == 12
    xgb_predictor = ModelSpec("xgb_ranker", "all", {**SMALL_XGB, "half_life": 24}).predictor()
    assert xgb_predictor.params["half_life"] == 24
    assert "half_life" not in ModelSpec("xgb_ranker", "all", SMALL_XGB).predictor().params


def test_model_spec_passes_threads_as_runtime_setting_outside_the_name():
    spec = ModelSpec("xgb_ranker", "all", SMALL_XGB)
    config = FeatureConfig()

    assert spec.predictor(config).threads == DEFAULT_XGB_THREADS
    assert spec.predictor(config, threads=1).threads == 1
    assert spec.factory(config, threads=2)().threads == 2
    assert spec.factory(config, threads=2)().params == spec.predictor(config).params
    assert spec.name == "xgb_ranker_d2_n5_all"
    # Ridge accepts the same call.
    assert ModelSpec("ridge", "all").factory(config, threads=2)().alpha == 1.0
    with pytest.raises(ValueError, match="n_jobs.*runtime setting"):
        ModelSpec("xgb_ranker", "all", {"n_jobs": 4})


def test_model_spec_rejects_unknown_family_and_feature_set():
    with pytest.raises(ValueError, match="model family"):
        ModelSpec("random_forest")
    with pytest.raises(ValueError, match="feature set"):
        ModelSpec("ridge", "everything")


def test_tuning_candidates_cover_the_grid_once():
    candidates = tuning_candidates()
    names = [spec.name for spec in candidates]

    # 4 feature sets × (4 Ridge alphas + 3 XGBoost families × 4 depths × 3 numbers of trees),
    # each once with the official finish position and once with `label="classified"`
    assert len(candidates) == 2 * 4 * (4 + 3 * 4 * 3) == 320
    assert len(set(names)) == len(names)
    assert sum(spec.family == "ridge" for spec in candidates) == 32
    assert sum(spec.params.get("label") == CLASSIFIED for spec in candidates) == 160
    # Per configuration first the official one, then the classified one.
    assert names[:2] == ["ridge_a0.1_all", "ridge_a0.1_classified_all"]
    assert {
        "ridge_a100_upto_championship",
        "xgb_ranker_d4_n300_all",
        "xgb_ranker_ndcg_d1_n50_upto_championship",
        "xgb_ranker_d2_n50_all_quali_pace",
        "ridge_a10_upto_championship_quali_pace",
        "xgb_ranker_d2_n50_classified_all",
        "xgb_regressor_d3_n100_classified_all_quali_pace",
        "ridge_a100_classified_upto_championship",
    }.issubset(names)


def test_select_tuned_models_prefers_lowest_mae_then_simplest():
    specs = [
        ModelSpec("xgb_ranker", "all", {"max_depth": 4, "n_estimators": 300}),
        ModelSpec("xgb_ranker", "all", {"max_depth": 2, "n_estimators": 300}),
        ModelSpec("xgb_ranker", "upto_championship", {"max_depth": 3, "n_estimators": 100}),
        ModelSpec("ridge", "all", {"alpha": 1.0}),
        ModelSpec("ridge", "all", {"alpha": 10.0}),
    ]
    summary = pd.DataFrame(
        {"model": [spec.name for spec in specs], "mae_positions": [3.4, 3.4, 3.5, 3.3, 3.3]}
    )

    chosen = select_tuned_models(summary, specs)

    assert chosen == {"xgb_ranker": "xgb_ranker_d2_n300_all", "ridge": "ridge_a10_all"}


def test_select_tuned_models_prefers_no_half_life_then_the_longer_one_on_equal_mae():
    def chosen(*half_lives):
        specs = [
            ModelSpec("ridge", "all", {"alpha": 10.0, **({"half_life": h} if h else {})})
            for h in half_lives
        ]
        summary = pd.DataFrame({"model": [spec.name for spec in specs], "mae_positions": 3.3})
        return select_tuned_models(summary, specs)["ridge"]

    assert chosen(24, None, 96) == "ridge_a10_all"
    assert chosen(24, 96, 12) == "ridge_a10_h96_all"
    # A lower MAE still wins over the tie-break.
    specs = [ModelSpec("ridge", "all", {"alpha": 10.0, "half_life": 12}), ModelSpec("ridge", "all")]
    summary = pd.DataFrame({"model": [spec.name for spec in specs], "mae_positions": [3.2, 3.3]})
    assert select_tuned_models(summary, specs) == {"ridge": specs[0].name}


def test_select_tuned_models_prefers_the_official_label_on_equal_mae():
    def chosen(*labels):
        specs = [
            ModelSpec("ridge", "all", {"alpha": 10.0, **({"label": label} if label else {})})
            for label in labels
        ]
        summary = pd.DataFrame({"model": [spec.name for spec in specs], "mae_positions": 3.3})
        return select_tuned_models(summary, specs)["ridge"]

    assert chosen(CLASSIFIED, None) == "ridge_a10_all"
    assert chosen(None, CLASSIFIED) == "ridge_a10_all"
    # A lower MAE still wins over the tie-break.
    specs = [ModelSpec("ridge", "all", {"label": CLASSIFIED}), ModelSpec("ridge", "all")]
    summary = pd.DataFrame({"model": [spec.name for spec in specs], "mae_positions": [3.2, 3.3]})
    assert select_tuned_models(summary, specs) == {"ridge": specs[0].name}
    # Stronger regularization still comes before the label.
    specs = [
        ModelSpec("ridge", "all", {"alpha": 10.0}),
        ModelSpec("ridge", "all", {"alpha": 100.0, "label": CLASSIFIED}),
    ]
    summary = pd.DataFrame({"model": [spec.name for spec in specs], "mae_positions": 3.3})
    assert select_tuned_models(summary, specs) == {"ridge": specs[1].name}


def test_select_tuned_models_prefers_the_official_label_before_the_half_life():
    specs = [
        ModelSpec("ridge", "all", {"alpha": 10.0, "label": CLASSIFIED}),
        ModelSpec("ridge", "all", {"alpha": 10.0, "half_life": 12}),
    ]
    summary = pd.DataFrame({"model": [spec.name for spec in specs], "mae_positions": 3.3})

    assert select_tuned_models(summary, specs) == {"ridge": specs[1].name}


def test_select_tuned_models_rejects_a_summary_that_lacks_configurations():
    specs = [ModelSpec("ridge", "all", {"alpha": 10.0}), ModelSpec("ridge", "all", {"alpha": 1.0})]
    summary = pd.DataFrame({"model": [specs[0].name], "mae_positions": [3.3]})

    with pytest.raises(ValueError, match=r"lacks 1 of 2 configurations.*ridge_a1_all.*f1 tune"):
        select_tuned_models(summary, specs)


def test_a_summary_of_the_older_grid_is_rejected_by_the_selection_rules():
    older = _grid_summary(GRID_WINNERS)
    older = older[~older["model"].str.contains(CLASSIFIED)]

    assert len(older) == len(BASELINE_FACTORIES) + 160
    for select in (stage_one_winners, select_configured_models):
        with pytest.raises(ValueError, match=r"lacks 160 of 320 configurations.*f1 tune"):
            select(older)


def test_half_life_candidates_keep_the_label_of_a_classified_winner():
    winners = {
        "ridge": ModelSpec("ridge", "all", {"alpha": 10.0, "label": CLASSIFIED}),
        "xgb_ranker": ModelSpec("xgb_ranker", "all", {**SMALL_XGB, "label": CLASSIFIED}),
    }

    candidates = half_life_candidates(winners)
    names = [spec.name for spec in candidates]

    assert all(spec.params["label"] == CLASSIFIED for spec in candidates)
    assert names[:2] == ["ridge_a10_classified_all", "ridge_a10_classified_h12_all"]
    assert "xgb_ranker_d2_n5_classified_h96_all" in names
    assert len(set(names)) == len(names) == 2 * (1 + len(HALF_LIVES))


def test_a_classified_winner_goes_through_both_selection_stages():
    classified_winners = [
        ModelSpec("ridge", "all", {"alpha": 100.0, "label": CLASSIFIED}),
        *GRID_WINNERS[1:],
    ]
    grid = _grid_summary(classified_winners)

    assert stage_one_winners(grid)["ridge"] == classified_winners[0]
    tuned, _ = select_configured_models(grid, _half_life_summary(grid, 0.0))
    assert tuned["ridge"] == "ridge_a100_classified_all"


def test_half_life_candidates_are_the_winner_and_one_variant_per_half_life():
    winners = {
        "ridge": ModelSpec("ridge", "upto_championship", {"alpha": 10.0}),
        "xgb_regressor": ModelSpec("xgb_regressor", "all", SMALL_XGB),
        "xgb_ranker": ModelSpec("xgb_ranker", "all", SMALL_XGB),
        "xgb_ranker_ndcg": ModelSpec("xgb_ranker_ndcg", "all", SMALL_XGB),
    }

    candidates = half_life_candidates(winners)
    names = [spec.name for spec in candidates]

    assert len(candidates) == 4 * (1 + len(HALF_LIVES)) == 20
    assert len(set(names)) == 20
    ridge = candidates[: 1 + len(HALF_LIVES)]
    assert ridge[0] == winners["ridge"]
    assert [spec.params.get("half_life") for spec in ridge] == [None, *HALF_LIVES]
    assert all(spec.params["alpha"] == 10.0 for spec in ridge)
    assert "xgb_ranker_d2_n5_h24_all" in names


def test_stage_one_winners_maps_the_selected_names_back_to_specs():
    winners = [
        ModelSpec("ridge", "upto_championship", {"alpha": 100.0}),
        ModelSpec("xgb_ranker", "all", {"max_depth": 1, "n_estimators": 50}),
    ]

    result = stage_one_winners(_grid_summary(winners))

    assert result["ridge"] == winners[0]
    assert result["xgb_ranker"] == winners[1]
    assert set(result) == {"ridge", "xgb_regressor", "xgb_ranker", "xgb_ranker_ndcg"}


def test_select_final_model_uses_podium_then_winner_then_mae():
    summary = pd.DataFrame(
        {
            "model": ["ridge_x", "ranker_x", "regressor_x", "ndcg_x"],
            "podium_overlap": [2.1, 2.1, 2.0, 2.1],
            "winner_hit": [0.5, 0.6, 0.9, 0.6],
            "mae_positions": [3.3, 3.5, 3.0, 3.4],
        }
    )
    tuned = {"ridge": "ridge_x", "xgb_ranker": "ranker_x", "xgb_regressor": "regressor_x"}

    # Podium equal between ridge and ranker; the ranker has more correct winners.
    assert select_final_model(summary, tuned) == "xgb_ranker"
    # Podium and winner equal between ranker and ndcg; the lower MAE decides.
    assert select_final_model(summary, {**tuned, "xgb_ranker_ndcg": "ndcg_x"}) == "xgb_ranker_ndcg"
    with pytest.raises(ValueError, match="lacks chosen models"):
        select_final_model(summary, {"ridge": "unknown"})


def test_configured_models_follow_from_the_selection_rules():
    # The choice in config/config.yaml must follow from the rules, applied to the recorded
    # tuning run (output/backtests/model_tuning.csv, validation races 2015-2021) and, once it has
    # been run, the half-life stage on its winners (model_tuning_half_life.csv).
    summary = pd.read_csv(BACKTESTS_DIR / "model_tuning.csv")
    half_life_path = BACKTESTS_DIR / "model_tuning_half_life.csv"
    half_life_summary = pd.read_csv(half_life_path) if half_life_path.exists() else None
    config = load_config()

    tuned, final = select_configured_models(summary, half_life_summary)

    assert tuned == {family: spec.name for family, spec in config.model.tuned.items()}
    assert final == config.model.final


def check_configured_odds(tuning: pd.DataFrame, config: ProjectConfig) -> None:
    """The `odds` section must follow from the rule applied to the final model's odds tuning."""
    assert config.odds is not None, "config/config.yaml has no odds section"
    assert set(tuning["model"]) == {config.final_spec.name}, "odds_tuning.csv is for another model"
    assert select_odds(tuning) == (config.odds.temperature, config.odds.retirement)


def test_configured_odds_follow_from_the_selection_rules():
    # The odds section in config/config.yaml must follow from the rule, applied to the recorded
    # odds tuning of the configured final model (output/backtests/odds_tuning.csv, validation
    # races 2015-2021).
    tuning = pd.read_csv(BACKTESTS_DIR / "odds_tuning.csv")

    check_configured_odds(tuning, load_config())


def test_the_configured_odds_check_accepts_what_follows_from_the_rule_and_rejects_the_rest():
    config = load_config()
    model = config.final_spec.name
    tuning = _odds_tuning_summary(model, best=(0.15, "none"))
    follows = dataclasses.replace(config, odds=OddsConfig(0.15, "none"))

    check_configured_odds(tuning, follows)

    other_temperature = dataclasses.replace(config, odds=OddsConfig(0.2, "none"))
    other_retirement = dataclasses.replace(config, odds=OddsConfig(0.15, "recent"))
    for wrong in (other_temperature, other_retirement):
        with pytest.raises(AssertionError):
            check_configured_odds(tuning, wrong)
    with pytest.raises(AssertionError, match="no odds section"):
        check_configured_odds(tuning, dataclasses.replace(config, odds=None))
    with pytest.raises(AssertionError, match="another model"):
        check_configured_odds(_odds_tuning_summary("another_model", (0.15, "none")), follows)


def test_select_configured_models_without_second_stage_follows_the_grid():
    grid = _grid_summary(GRID_WINNERS)

    tuned, final = select_configured_models(grid)

    assert tuned["ridge"] == "ridge_a100_all"
    assert tuned["xgb_ranker"] == "xgb_ranker_d1_n50_all"
    assert final == select_final_model(grid, tuned)


def test_select_configured_models_with_second_stage_uses_only_its_rows():
    grid = _grid_summary(GRID_WINNERS)
    second = _half_life_summary(grid)
    # The half-life of 12 wins for every family; the longer half-lives are only equally good.
    second.loc[second["model"].str.contains("_h12_"), "mae_positions"] -= 0.5

    tuned, final = select_configured_models(grid, second)

    assert tuned["ridge"] == "ridge_a100_h12_all"
    assert tuned["xgb_ranker"] == "xgb_ranker_d1_n50_h12_all"
    assert final == select_final_model(second, tuned)

    # Without gain the unweighted winners stay.
    unchanged, _ = select_configured_models(grid, _half_life_summary(grid, 0.0))
    assert unchanged["ridge"] == "ridge_a100_all"


def test_select_configured_models_rejects_a_second_stage_of_other_winners():
    grid = _grid_summary(GRID_WINNERS)
    second = _half_life_summary(grid)
    other_grid = _grid_summary([ModelSpec("ridge", "all", {"alpha": 10.0}), *GRID_WINNERS[1:]])

    with pytest.raises(ValueError, match="f1 tune --half-life-only"):
        select_configured_models(other_grid, second)


# --- Tuning, model backtest and final model ---


def test_run_model_tuning_scores_only_validation_seasons(tmp_path):
    raw_dir = _raw_dir(tmp_path)
    output_path = tmp_path / "output" / "model_tuning.csv"

    summary = run_model_tuning(
        raw_dir, output_path, min_train_races=2, candidates=SMALL_SPECS, last_season=2021
    )

    saved = pd.read_csv(output_path)
    assert len(saved) == len(summary) == 2 + len(SMALL_SPECS)
    # Seasons 2020-2021 have 6 races; after 2 training races 4 test races remain.
    assert (saved["races"] == 4).all()
    families = saved.set_index("model")["family"]
    assert families["qualifying_position"] == "baseline"
    assert families["xgb_ranker_d2_n5_all"] == "xgb_ranker"


def test_run_model_tuning_equals_one_sequential_backtest_and_logs_progress(tmp_path, caplog):
    caplog.set_level(logging.INFO)
    raw_dir = _raw_dir(tmp_path)
    output_path = tmp_path / "model_tuning.csv"
    data = build_features(load_all_results(raw_dir))
    validation = data.loc[data["season"] <= 2021]
    factories = {**BASELINE_FACTORIES, **{spec.name: spec.factory() for spec in SMALL_SPECS}}
    expected = summarize_backtest(run_backtest(validation, factories, 2))

    # The configurations run costliest first (not in candidate order), so this also checks that
    # the scores are put back in the order of one sequential backtest.
    summary = run_model_tuning(raw_dir, output_path, 2, candidates=SMALL_SPECS, last_season=2021)

    pd.testing.assert_frame_equal(summary[SUMMARY_COLUMNS], expected)
    assert "Scored 3/3 configurations" in caplog.text
    assert "3 configurations with 1 worker(s) x default XGBoost thread(s)" in caplog.text


def test_parallel_tuning_writes_the_same_file_as_sequential_tuning(tmp_path):
    raw_dir = _raw_dir(tmp_path)
    sequential_path = tmp_path / "sequential.csv"
    parallel_path = tmp_path / "parallel.csv"

    run_model_tuning(raw_dir, sequential_path, 2, candidates=SMALL_SPECS, last_season=2021)
    run_model_tuning(
        raw_dir,
        parallel_path,
        2,
        candidates=SMALL_SPECS,
        last_season=2021,
        workers=2,
        threads=1,
    )

    assert parallel_path.read_bytes() == sequential_path.read_bytes()


REAL_SCORE_SPEC = model_selection._score_spec


def _counting_score_spec(monkeypatch, fail_on: str | None = None) -> list[str]:
    """Record which configurations are scored; optionally stop (like Ctrl+C) at `fail_on`."""
    scored = []

    def score_spec(data, spec, *args):
        if spec.name == fail_on:
            raise KeyboardInterrupt
        scored.append(spec.name)
        return REAL_SCORE_SPEC(data, spec, *args)

    monkeypatch.setattr(model_selection, "_score_spec", score_spec)
    return scored


def test_interrupted_tuning_resumes_from_the_stored_configurations(tmp_path, monkeypatch, caplog):
    caplog.set_level(logging.INFO)
    raw_dir = _raw_dir(tmp_path)
    checkpoints = tmp_path / "checkpoints"
    reference_path, resumed_path = tmp_path / "reference.csv", tmp_path / "resumed.csv"
    run_model_tuning(raw_dir, reference_path, 2, candidates=SMALL_SPECS, last_season=2021)
    settings = {"candidates": SMALL_SPECS, "last_season": 2021, "checkpoint_dir": checkpoints}

    # Costliest first: the two XGBoost models are scored, then the run stops at Ridge.
    ridge = SMALL_SPECS[0].name
    first = _counting_score_spec(monkeypatch, fail_on=ridge)
    with pytest.raises(KeyboardInterrupt):
        run_model_tuning(raw_dir, resumed_path, 2, **settings)
    assert sorted(first) == sorted(spec.name for spec in SMALL_SPECS[1:])
    assert sorted(path.stem for path in checkpoints.glob("*/*.parquet")) == sorted(first)

    second = _counting_score_spec(monkeypatch)
    run_model_tuning(raw_dir, resumed_path, 2, **settings)

    assert second == [ridge]
    assert "Reused 2 of 3 configurations" in caplog.text
    assert resumed_path.read_bytes() == reference_path.read_bytes()


def test_stored_configurations_are_only_reused_for_the_same_data_and_settings(
    tmp_path, monkeypatch
):
    raw_dir = _raw_dir(tmp_path)
    checkpoints = tmp_path / "checkpoints"
    settings = {"candidates": SMALL_SPECS, "last_season": 2021, "checkpoint_dir": checkpoints}
    run_model_tuning(raw_dir, tmp_path / "first.csv", 2, **settings)

    scored = _counting_score_spec(monkeypatch)
    run_model_tuning(raw_dir, tmp_path / "other_folds.csv", 3, **settings)
    assert len(scored) == len(SMALL_SPECS)

    scored.clear()
    run_model_tuning(raw_dir, tmp_path / "other_config.csv", 2, config=FeatureConfig(), **settings)
    assert scored == []
    run_model_tuning(
        raw_dir, tmp_path / "other_window.csv", 2, config=FeatureConfig(rate_window=5), **settings
    )
    assert len(scored) == len(SMALL_SPECS)
    # One folder per combination of data and settings.
    assert len(list(checkpoints.iterdir())) == 3


@pytest.mark.parametrize(
    ("settings", "message"),
    [
        ({"workers": 0}, "workers must be a whole number"),
        ({"workers": True}, "workers must be a whole number"),
        ({"threads": 0}, "threads must be a whole number"),
        ({"candidates": [SMALL_SPECS[0], SMALL_SPECS[0]]}, "unique"),
    ],
)
def test_run_model_tuning_rejects_invalid_settings_before_loading_data(tmp_path, settings, message):
    with pytest.raises(ValueError, match=message):
        run_model_tuning(tmp_path, tmp_path / "tuning.csv", 2, **settings)


def test_run_model_tuning_warns_when_workers_times_threads_exceed_the_cpus(
    tmp_path, monkeypatch, caplog
):
    monkeypatch.setattr("os.cpu_count", lambda: 4)

    # The warning comes before loading the data, so an empty data folder suffices.
    with pytest.raises(FileNotFoundError):
        run_model_tuning(tmp_path, tmp_path / "tuning.csv", 2, workers=3, threads=2)

    assert "3 workers x 2 threads is more than the 4 logical CPUs" in caplog.text


def test_run_half_life_tuning_scores_the_winners_on_validation_seasons(tmp_path):
    raw_dir = _raw_dir(tmp_path)
    output_path = tmp_path / "output" / "model_tuning_half_life.csv"
    grid = _grid_summary(
        [
            ModelSpec("ridge", "upto_championship", {"alpha": 100.0}),
            ModelSpec("xgb_regressor", "all", {"max_depth": 1, "n_estimators": 50}),
            ModelSpec("xgb_ranker", "all", {"max_depth": 1, "n_estimators": 50}),
            ModelSpec("xgb_ranker_ndcg", "all", {"max_depth": 1, "n_estimators": 50}),
        ]
    )

    summary = run_half_life_tuning(grid, raw_dir, output_path, min_train_races=2, last_season=2021)

    saved = pd.read_csv(output_path)
    assert len(saved) == len(summary) == 2 + 4 * 5
    assert (saved["races"] == 4).all()
    rows = saved.set_index("model")
    assert rows.loc["ridge_a100_h24_upto_championship", "family"] == "ridge"
    assert json.loads(rows.loc["xgb_ranker_d1_n50_h96_all", "params"])["half_life"] == 96
    assert "half_life" not in json.loads(rows.loc["xgb_ranker_d1_n50_all", "params"])
    # The second stage is selectable against the grid it was run on.
    tuned, _ = select_configured_models(grid, saved)
    assert set(tuned) == {"ridge", "xgb_regressor", "xgb_ranker", "xgb_ranker_ndcg"}


def test_run_model_backtest_matches_tuning_folds_and_reports_periods(tmp_path):
    raw_dir = _raw_dir(tmp_path)
    models = {spec.family: spec for spec in SMALL_SPECS}
    tuning = run_model_tuning(
        raw_dir, tmp_path / "tuning.csv", 2, candidates=SMALL_SPECS, last_season=2021
    )

    results = run_model_backtest(
        raw_dir, tmp_path / "models.csv", tmp_path / "comparison.csv", 2, models=models
    )

    races_per_model = results.groupby("model")[["season", "round"]].apply(
        lambda frame: tuple(map(tuple, frame.to_numpy()))
    )
    assert races_per_model.nunique() == 1
    comparison = pd.read_csv(tmp_path / "comparison.csv")
    assert comparison.groupby("period")["races"].first().to_dict() == {
        "validation": 4,
        "holdout": 6,
        "all": 10,
    }
    # Validation scores from the full backtest equal those from the tuning.
    validation = comparison[comparison["period"] == "validation"].set_index("model")
    pd.testing.assert_series_equal(
        validation["mae_positions"],
        tuning.set_index("model")["mae_positions"].loc[validation.index],
    )


def test_train_final_model_saves_model_metadata_and_importance(tmp_path):
    raw_dir = _raw_dir(tmp_path)
    model_dir = tmp_path / "models"
    importance_path = tmp_path / "importance.csv"
    spec = ModelSpec("xgb_ranker", "all", SMALL_XGB)

    predictor = train_final_model(raw_dir, model_dir, importance_path, spec=spec)

    loaded = joblib.load(model_dir / f"{spec.name}.joblib")
    race = pd.read_parquet(raw_dir / "results_2023.parquet")
    race_features = build_features(race).query("round == 3")
    pd.testing.assert_series_equal(loaded.predict(race_features), predictor.predict(race_features))

    metadata = json.loads((model_dir / f"{spec.name}.json").read_text(encoding="utf-8"))
    expected_columns = feature_columns(FeatureConfig(groups=FEATURE_SETS["all"]))
    assert metadata["model"] == spec.name
    assert metadata["feature_columns"] == expected_columns
    assert metadata["params"]["n_estimators"] == 5
    # The thread count is a runtime setting: not in the recorded parameters.
    assert {"threads", "n_jobs"}.isdisjoint(metadata["params"])
    assert metadata["training"]["races"] == 12
    assert metadata["training"]["last_race"] == {"season": 2023, "round": 3}

    importance = pd.read_csv(importance_path)
    assert importance["feature"].tolist() == expected_columns
    assert set(importance["model"]) == {spec.name}


@pytest.mark.parametrize(
    "spec",
    [
        ModelSpec("xgb_ranker", "all", {**SMALL_XGB, "label": CLASSIFIED}),
        ModelSpec("ridge", "all", {"alpha": 10.0, "label": CLASSIFIED}),
    ],
    ids=["xgb_ranker", "ridge"],
)
def test_train_final_model_records_the_classified_label_in_the_metadata(tmp_path, spec):
    model_dir = tmp_path / "models"

    train_final_model(_raw_dir(tmp_path), model_dir, tmp_path / "importance.csv", spec=spec)

    metadata = json.loads((model_dir / f"{spec.name}.json").read_text(encoding="utf-8"))
    assert "_classified_" in spec.name
    assert metadata["model"] == spec.name
    assert metadata["params"]["label"] == CLASSIFIED


# --- JSON summary and CLI ---


def test_comparison_payload_groups_models_per_period_with_family():
    results = pd.concat(
        [
            _results("qualifying_position", [3.0, 4.0], [1, 0]).assign(season=[2021, 2022]),
            _results("xgb_ranker_d2_n5_all", [2.0, 4.5], [1, 1]).assign(season=[2021, 2022]),
        ],
        ignore_index=True,
    )
    models = {"xgb_ranker": ModelSpec("xgb_ranker", "all", SMALL_XGB)}

    payload = comparison_payload(
        summarize_periods(results), models, "xgb_ranker_d2_n5_all", {"git_commit": "abc"}
    )

    assert payload["schema_version"] == 1
    assert payload["final_model"] == "xgb_ranker_d2_n5_all"
    assert list(payload["periods"]) == ["validation", "holdout", "all"]
    holdout = {row["model"]: row for row in payload["periods"]["holdout"]}
    assert holdout["qualifying_position"]["family"] == "baseline"
    assert holdout["xgb_ranker_d2_n5_all"]["family"] == "xgb_ranker"
    assert holdout["xgb_ranker_d2_n5_all"]["delta_mae"] == pytest.approx(0.5)
    assert payload["run"] == {"git_commit": "abc"}


def test_comparison_payload_has_an_odds_field_between_the_periods_and_the_run_only_when_given():
    results = _results("qualifying_position", [3.0, 4.0], [1, 0]).assign(season=[2021, 2022])
    summary = summarize_periods(results)
    odds = {"model": "m", "temperature": 0.15}

    without = comparison_payload(summary, {}, "qualifying_position", {"git_commit": "a"})
    with_odds = comparison_payload(
        summary, {}, "qualifying_position", {"git_commit": "a"}, odds=odds
    )

    assert "odds" not in without
    assert list(without) == [
        "schema_version",
        "generated_at",
        "final_model",
        "reference",
        "periods",
        "run",
    ]
    assert list(with_odds) == [*list(without)[:-1], "odds", "run"]
    assert with_odds["odds"] == odds
    assert with_odds["schema_version"] == 1


def test_comparison_json_writes_the_odds_block_and_turns_nan_into_null(tmp_path):
    summary = summarize_periods(
        _results("qualifying_position", [3.0, 4.0], [1, 0]).assign(season=[2021, 2022])
    )
    path = tmp_path / "model_comparison.json"
    odds = {"model": "m", "periods": {"all": {"forecasts": [{"brier_mean": float("nan")}]}}}

    write_comparison_json(summary, {}, "qualifying_position", {"git_commit": "a"}, path, odds=odds)

    saved = json.loads(path.read_text(encoding="utf-8"))  # strict: NaN would be a syntax error
    assert saved["odds"]["periods"]["all"]["forecasts"] == [{"brier_mean": None}]
    # The odds count for "changed": a new odds block is written.
    write_comparison_json(summary, {}, "qualifying_position", {"git_commit": "a"}, path)
    assert "odds" not in json.loads(path.read_text(encoding="utf-8"))


def test_comparison_json_is_only_rewritten_when_the_content_changes(tmp_path):
    results = _results("qualifying_position", [3.0, 4.0], [1, 0]).assign(season=[2021, 2022])
    summary = summarize_periods(results)
    path = tmp_path / "model_comparison.json"

    write_comparison_json(summary, {}, "qualifying_position", {"git_commit": "a"}, path)
    text = path.read_text(encoding="utf-8")
    # Same races, different commit: no new version and so no commit in a scheduled run.
    write_comparison_json(summary, {}, "qualifying_position", {"git_commit": "b"}, path)
    assert path.read_text(encoding="utf-8") == text

    write_comparison_json(summary, {}, "ander_model", {"git_commit": "b"}, path)
    saved = json.loads(path.read_text(encoding="utf-8"))
    assert saved["final_model"] == "ander_model"
    assert saved["run"] == {"git_commit": "b"}


def test_cli_backtest_runs_the_chosen_suite_with_configured_settings(tmp_path, monkeypatch):
    calls = {}
    monkeypatch.setattr(cli, "run_baseline_backtest", lambda **kw: calls.update(baselines=kw))
    monkeypatch.setattr(cli, "run_feature_backtest", lambda **kw: calls.update(features=kw))
    results = pd.concat(
        [_results("qualifying_position", [3.0], [1]), _results("m", [2.0], [1])],
        ignore_index=True,
    )
    monkeypatch.setattr(cli, "run_model_backtest", lambda **kw: calls.update(models=kw) or results)
    monkeypatch.setattr(
        cli,
        "write_comparison_json",
        lambda summary, models, final, run, odds=None: (
            calls.update(json=(len(summary), final)) or tmp_path / "x.json"
        ),
    )
    runner = CliRunner()

    for suite in ("baselines", "features", "models"):
        result = runner.invoke(cli.app, ["backtest", "--suite", suite])
        assert result.exit_code == 0, result.output

    config = load_config()
    min_train_races = config.backtest.min_train_races
    assert calls["baselines"] == {"min_train_races": min_train_races}
    assert calls["features"] == {"min_train_races": min_train_races, "config": config.features}
    assert calls["models"]["models"] == config.model.tuned
    # Two models in two periods (holdout and all).
    assert calls["json"] == (4, config.final_spec.name)


def _stub_models_suite(monkeypatch, tmp_path):
    """`f1 backtest` (models suite) with the model backtest and the JSON writer stubbed."""
    written = {}
    results = pd.concat(
        [_results("qualifying_position", [3.0], [1]), _results("m", [2.0], [1])],
        ignore_index=True,
    )
    monkeypatch.setattr(cli, "run_model_backtest", lambda **kw: results)
    monkeypatch.setattr(
        cli,
        "write_comparison_json",
        lambda summary, models, final, run, odds=None: (
            written.update(final=final, odds=odds) or tmp_path / "x.json"
        ),
    )
    return written


def test_cli_backtest_with_an_odds_section_backtests_the_odds_of_the_final_model(
    tmp_path, monkeypatch, odds_stages
):
    written = _stub_models_suite(monkeypatch, tmp_path)
    path = _config_file(tmp_path, {"temperature": 0.15, "retirement": "none"})

    result = CliRunner().invoke(cli.app, ["--config", str(path), "backtest"])

    assert result.exit_code == 0, result.output
    config = load_config(path)
    assert odds_stages.backtest == [
        {
            "min_train_races": config.backtest.min_train_races,
            "spec": config.final_spec,
            "odds": OddsConfig(0.15, "none"),
            "config": config.features,
        }
    ]
    odds = written["odds"]
    assert odds["model"] == config.final_spec.name == written["final"]
    assert (odds["temperature"], odds["retirement"]) == (0.15, "none")
    assert list(odds["periods"]) == ["all"]
    assert odds["periods"]["all"]["forecasts"] == [
        {"forecast": "m", "races": 1, "brier_mean": pytest.approx(float("nan"), nan_ok=True)}
    ]


def test_cli_backtest_without_an_odds_section_skips_the_odds(
    tmp_path, monkeypatch, odds_stages, caplog
):
    caplog.set_level(logging.INFO)
    written = _stub_models_suite(monkeypatch, tmp_path)
    path = _config_file(tmp_path, None)

    result = CliRunner().invoke(cli.app, ["--config", str(path), "backtest"])

    assert result.exit_code == 0, result.output
    assert odds_stages.backtest == []
    assert written["odds"] is None
    assert "no odds section" in caplog.text


def test_cli_backtest_of_the_other_suites_never_runs_the_odds(monkeypatch, odds_stages):
    monkeypatch.setattr(cli, "run_baseline_backtest", lambda **kw: None)
    monkeypatch.setattr(cli, "run_feature_backtest", lambda **kw: None)

    for suite in ("baselines", "features"):
        result = CliRunner().invoke(cli.app, ["backtest", "--suite", suite])
        assert result.exit_code == 0, result.output

    assert odds_stages.backtest == []


def test_cli_tune_reports_whether_the_config_follows_the_selection_rules(
    tmp_path, monkeypatch, caplog, checkpoint_dir, recorded_grid
):
    caplog.set_level(logging.INFO)
    # A recorded tuning run as outcome; the real grid takes minutes, not a unit test.
    summary = recorded_grid
    half_life_summary = _configured_half_life_summary(summary)
    calls, half_life_calls = [], []
    monkeypatch.setattr(cli, "run_model_tuning", lambda **kw: calls.append(kw) or summary)
    monkeypatch.setattr(
        cli,
        "run_half_life_tuning",
        lambda grid, **kw: half_life_calls.append((grid, kw)) or half_life_summary,
    )
    runner = CliRunner()

    following = runner.invoke(cli.app, ["tune"])

    assert following.exit_code == 0, following.output
    # Without options the low preset: 4 workers x 1 thread, for both stages.
    expected = {
        "min_train_races": load_config().backtest.min_train_races,
        "config": load_config().features,
        "workers": 4,
        "threads": 1,
        "checkpoint_dir": checkpoint_dir,
    }
    assert calls == [expected]
    assert len(half_life_calls) == 1
    assert half_life_calls[0][0] is summary
    assert half_life_calls[0][1] == expected
    assert "The configuration follows the selection rules" in caplog.text

    caplog.clear()
    raw = yaml.safe_load(CONFIG_PATH.read_text(encoding="utf-8"))
    raw["model"]["final"] = "ridge"
    path = tmp_path / "config.yaml"
    path.write_text(yaml.safe_dump(raw), encoding="utf-8")

    differing = runner.invoke(cli.app, ["--config", str(path), "tune"])

    assert differing.exit_code == 0, differing.output
    assert "The selection rules choose different models" in caplog.text
    assert "final model xgb_ranker" in caplog.text


def test_cli_tune_half_life_only_reads_the_recorded_grid_and_skips_it(
    monkeypatch, caplog, recorded_grid
):
    caplog.set_level(logging.INFO)
    grid = recorded_grid
    half_life_calls = []
    monkeypatch.setattr(cli, "run_model_tuning", lambda **kw: pytest.fail("no grid run"))
    monkeypatch.setattr(
        cli,
        "run_half_life_tuning",
        lambda summary, **kw: (
            half_life_calls.append((summary, kw)) or _configured_half_life_summary(summary)
        ),
    )

    result = CliRunner().invoke(cli.app, ["tune", "--half-life-only"])

    assert result.exit_code == 0, result.output
    assert len(half_life_calls) == 1
    pd.testing.assert_frame_equal(half_life_calls[0][0], grid)
    assert "The configuration follows the selection rules" in caplog.text


def _stub_model_stages(monkeypatch, summary, half_life_summary):
    monkeypatch.setattr(cli, "run_model_tuning", lambda **kw: summary)
    monkeypatch.setattr(cli, "run_half_life_tuning", lambda grid, **kw: half_life_summary)


def test_cli_tune_runs_the_odds_stage_on_both_model_stages_after_the_half_life_stage(
    monkeypatch, recorded_grid, odds_stages
):
    half_life_summary = _configured_half_life_summary(recorded_grid)
    _stub_model_stages(monkeypatch, recorded_grid, half_life_summary)

    result = CliRunner().invoke(cli.app, ["tune", "--threads", "2"])

    assert result.exit_code == 0, result.output
    config = load_config()
    [(summary, second_stage, kwargs)] = odds_stages.tuning
    assert summary is recorded_grid
    assert second_stage is half_life_summary
    # The odds simulation is cheap: one process, only the thread count of the models is passed.
    assert kwargs == {
        "min_train_races": config.backtest.min_train_races,
        "config": config.features,
        "threads": 2,
    }


def test_cli_tune_half_life_only_also_runs_the_odds_stage(monkeypatch, recorded_grid, odds_stages):
    half_life_summary = _configured_half_life_summary(recorded_grid)
    monkeypatch.setattr(cli, "run_half_life_tuning", lambda grid, **kw: half_life_summary)

    result = CliRunner().invoke(cli.app, ["tune", "--half-life-only"])

    assert result.exit_code == 0, result.output
    [(summary, second_stage, _)] = odds_stages.tuning
    pd.testing.assert_frame_equal(summary, recorded_grid)
    assert second_stage is half_life_summary


@pytest.mark.parametrize(
    ("odds", "expected"),
    [
        (None, "has no odds section"),
        ({"temperature": 0.2, "retirement": "recent"}, "has 0.2 with recent"),
        ({"temperature": 0.15, "retirement": "none"}, "has 0.15 with none"),
        ({"temperature": 0.15, "retirement": "recent"}, None),
    ],
)
def test_cli_tune_reports_whether_the_odds_follow_the_rule(
    tmp_path, monkeypatch, caplog, recorded_grid, odds, expected
):
    caplog.set_level(logging.INFO)
    _stub_model_stages(monkeypatch, recorded_grid, _configured_half_life_summary(recorded_grid))
    path = _config_file(tmp_path, odds)

    result = CliRunner().invoke(cli.app, ["--config", str(path), "tune"])

    assert result.exit_code == 0, result.output
    # The stub's odds tuning has its lowest Brier score at temperature 0.15 with `recent`.
    if expected is None:
        assert "The odds configuration follows the selection rule" in caplog.text
        assert "odds rule chooses" not in caplog.text
    else:
        assert "The odds rule chooses temperature 0.15 with retirement recent" in caplog.text
        assert expected in caplog.text
        assert "odds:\n  temperature: 0.15\n  retirement: recent" in caplog.text
        assert "The odds configuration follows" not in caplog.text


def _record_half_life(folder, grid):
    _configured_half_life_summary(grid).to_csv(folder / "model_tuning_half_life.csv", index=False)


def test_cli_tune_odds_only_runs_only_the_odds_stage_on_the_recorded_csvs(
    monkeypatch, caplog, checkpoint_dir, recorded_grid, odds_stages
):
    caplog.set_level(logging.INFO)
    _record_half_life(cli.BACKTESTS_DIR, recorded_grid)
    monkeypatch.setattr(cli, "run_model_tuning", lambda **kw: pytest.fail("no grid run"))
    monkeypatch.setattr(cli, "run_half_life_tuning", lambda *a, **kw: pytest.fail("no stage"))
    # The checkpoints of an interrupted tuning run are not this command's business.
    stored = checkpoint_dir / "0123456789abcdef" / "model.parquet"
    stored.parent.mkdir(parents=True)
    stored.write_bytes(b"scores of an interrupted run")

    result = CliRunner().invoke(cli.app, ["tune", "--odds-only", "--threads", "1"])

    assert result.exit_code == 0, result.output
    [(summary, half_life_summary, kwargs)] = odds_stages.tuning
    pd.testing.assert_frame_equal(summary, recorded_grid)
    pd.testing.assert_frame_equal(
        half_life_summary, pd.read_csv(cli.BACKTESTS_DIR / "model_tuning_half_life.csv")
    )
    assert kwargs["threads"] == 1
    assert stored.exists()
    assert "The configuration follows the selection rules" in caplog.text


def test_cli_tune_odds_only_cannot_be_combined_with_half_life_only(monkeypatch, odds_stages):
    result = CliRunner().invoke(cli.app, ["tune", "--odds-only", "--half-life-only"])

    assert result.exit_code == 2
    assert odds_stages.tuning == []


def test_cli_tune_odds_only_fails_without_the_recorded_csvs(
    tmp_path, monkeypatch, caplog, recorded_grid, odds_stages
):
    # The grid is recorded, the half-life stage is not.
    result = CliRunner().invoke(cli.app, ["tune", "--odds-only"])

    assert result.exit_code == 1
    assert "model_tuning_half_life.csv not found" in caplog.text
    assert "f1 tune" in caplog.text

    caplog.clear()
    monkeypatch.setattr(cli, "BACKTESTS_DIR", tmp_path / "empty")

    result = CliRunner().invoke(cli.app, ["tune", "--odds-only"])

    assert result.exit_code == 1
    assert "model_tuning.csv not found" in caplog.text
    assert odds_stages.tuning == []


def test_cli_tune_odds_only_rejects_a_half_life_stage_of_other_winners(
    caplog, recorded_grid, odds_stages
):
    other = _grid_summary(GRID_WINNERS)  # other winners than those of the recorded grid
    _configured_half_life_summary(other).to_csv(
        cli.BACKTESTS_DIR / "model_tuning_half_life.csv", index=False
    )

    result = CliRunner().invoke(cli.app, ["tune", "--odds-only"])

    assert result.exit_code == 1
    assert "model_tuning_half_life.csv" in caplog.text
    assert "was not run on the winners of the tuning grid" in caplog.text
    assert odds_stages.tuning == []


def test_cli_tune_odds_only_rejects_a_grid_recorded_before_the_grid_changed(
    tmp_path, monkeypatch, caplog, odds_stages
):
    grid = _grid_summary([])
    grid[~grid["model"].str.contains("_classified_")].to_csv(
        tmp_path / "model_tuning.csv", index=False
    )
    monkeypatch.setattr(cli, "BACKTESTS_DIR", tmp_path)
    (tmp_path / "model_tuning_half_life.csv").write_text("model\n", encoding="utf-8")

    result = CliRunner().invoke(cli.app, ["tune", "--odds-only"])

    assert result.exit_code == 1
    assert "lacks 160 of 320 configurations" in caplog.text
    assert odds_stages.tuning == []


@pytest.mark.parametrize(
    ("options", "expected"),
    [
        ([], cli.POWER_PRESETS[cli.Power.low]),
        (["--power", "high"], cli.POWER_PRESETS[cli.Power.high]),
        (["--workers", "6"], (6, cli.POWER_PRESETS[cli.Power.low][1])),
        (["--power", "high", "--threads", "2"], (cli.POWER_PRESETS[cli.Power.high][0], 2)),
        (["--workers", "8", "--threads", "1"], (8, 1)),
    ],
)
def test_cli_tune_takes_workers_and_threads_from_the_preset_or_the_options(
    monkeypatch, recorded_grid, options, expected
):
    settings = []
    monkeypatch.setattr(
        cli,
        "run_half_life_tuning",
        lambda summary, **kw: (
            settings.append((kw["workers"], kw["threads"]))
            or _half_life_summary(summary, half_life_mae_gain=0.1)
        ),
    )

    result = CliRunner().invoke(cli.app, ["tune", "--half-life-only", *options])

    assert result.exit_code == 0, result.output
    assert settings == [expected]


@pytest.mark.parametrize("options", [["--workers", "0"], ["--threads", "0"], ["--power", "max"]])
def test_cli_tune_rejects_invalid_parallel_settings(monkeypatch, options):
    monkeypatch.setattr(cli, "run_half_life_tuning", lambda *a, **kw: pytest.fail("no stage"))

    result = CliRunner().invoke(cli.app, ["tune", "--half-life-only", *options])

    assert result.exit_code == 2


@pytest.mark.parametrize(("options", "kept"), [([], False), (["--resume"], True)])
def test_cli_tune_starts_fresh_unless_resume_and_removes_checkpoints_after_success(
    monkeypatch, checkpoint_dir, recorded_grid, options, kept
):
    stored = checkpoint_dir / "0123456789abcdef" / "xgb_ranker_d2_n50_all.parquet"
    stored.parent.mkdir(parents=True)
    stored.write_bytes(b"scores of an interrupted run")
    seen = []

    def half_life_stage(summary, **kw):
        seen.append((kw["checkpoint_dir"], stored.exists()))
        return _half_life_summary(summary, half_life_mae_gain=0.1)

    monkeypatch.setattr(cli, "run_half_life_tuning", half_life_stage)

    result = CliRunner().invoke(cli.app, ["tune", "--half-life-only", *options])

    assert result.exit_code == 0, result.output
    assert seen == [(checkpoint_dir, kept)]
    assert not checkpoint_dir.exists()


def test_cli_tune_keeps_checkpoints_when_a_stage_fails(monkeypatch, checkpoint_dir):
    def interrupted(summary, **kw):
        (checkpoint_dir / "run").mkdir(parents=True)
        raise FileNotFoundError("data/raw is empty")

    monkeypatch.setattr(cli, "run_half_life_tuning", interrupted)

    result = CliRunner().invoke(cli.app, ["tune", "--half-life-only"])

    assert result.exit_code == 1
    assert (checkpoint_dir / "run").exists()


def test_power_presets_cover_every_power_level():
    assert set(cli.POWER_PRESETS) == set(cli.Power)
    assert cli.POWER_PRESETS[cli.Power.low] == (4, 1)


def test_cli_tune_half_life_only_rejects_a_grid_recorded_before_the_grid_changed(
    tmp_path, monkeypatch, caplog
):
    # A grid of only the official configurations, as before `label: classified` joined it.
    grid = _grid_summary([])
    grid = grid[~grid["model"].str.contains("_classified_")]
    grid.to_csv(tmp_path / "model_tuning.csv", index=False)
    monkeypatch.setattr(cli, "BACKTESTS_DIR", tmp_path)
    monkeypatch.setattr(cli, "run_half_life_tuning", lambda *a, **kw: pytest.fail("no stage"))

    result = CliRunner().invoke(cli.app, ["tune", "--half-life-only"])

    assert result.exit_code == 1
    assert "lacks 160 of 320 configurations" in caplog.text
    assert "rerun `f1 tune`" in caplog.text


def test_cli_tune_half_life_only_fails_without_a_recorded_grid(tmp_path, monkeypatch, caplog):
    monkeypatch.setattr(cli, "BACKTESTS_DIR", tmp_path)
    monkeypatch.setattr(cli, "run_half_life_tuning", lambda *a, **kw: pytest.fail("no stage"))

    result = CliRunner().invoke(cli.app, ["tune", "--half-life-only"])

    assert result.exit_code == 1
    assert "model_tuning.csv not found" in caplog.text
    assert "f1 tune" in caplog.text


def test_cli_train_uses_the_configured_final_model(monkeypatch):
    calls = []
    monkeypatch.setattr(cli, "train_final_model", lambda **kw: calls.append(kw))

    result = CliRunner().invoke(cli.app, ["train"])

    assert result.exit_code == 0
    assert calls[0]["spec"] == load_config().final_spec
