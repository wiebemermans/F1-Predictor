"""Winner experiment: can a model of its own pick the winner better than the current odds?

The candidates, the measure and the recommendation rule were fixed before the first run on real
data; they are described in docs/history/winner-experiment.md. Only the validation races (seasons
up to `VALIDATION_LAST_SEASON`) are read. Nothing here changes the configuration or a prediction.

Run with `uv run python -m f1_predictor.evaluation.winner_experiment [output.csv]`.
"""

from __future__ import annotations

import logging
import math
import sys
from functools import partial
from pathlib import Path

import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from f1_predictor.config import ProjectConfig, load_config
from f1_predictor.data.load import load_all_results
from f1_predictor.data.parse import QUALI_TIME_COLUMNS
from f1_predictor.features.build import build_features
from f1_predictor.models.baselines import QualifyingPositionBaseline
from f1_predictor.models.common import feature_matrix
from f1_predictor.models.odds import race_odds
from f1_predictor.paths import BACKTESTS_DIR, RAW_DIR

from .backtest import _write_csv, walk_forward_folds
from .model_selection import VALIDATION_LAST_SEASON
from .odds import LOG_LOSS_FLOOR

log = logging.getLogger(__name__)

_GRID = ["start_position", "start_quali_missing"]
_POLE = [*_GRID, "pole_margin_pct", "quali_gap_pct"]
# The simplest first: it wins a tie in `select_best`.
WINNER_FEATURE_SETS = {
    "grid": _GRID,
    "pole": _POLE,
    "form": [
        *_POLE,
        "driver_finish_mean_5",
        "driver_points_mean_5",
        "team_finish_mean_5",
        "team_points_mean_5",
    ],
}
C_VALUES = (0.01, 0.1, 1.0)
# Lead in win probability that the odds favourite needs to overrule the pole sitter.
MARGINS = (0.10, 0.20, 0.30)

REFERENCE = "current_odds"
POLE_SITTER = "pole_sitter"
RACE_COLUMNS = [
    "candidate",
    "season",
    "round",
    "predicted_driver",
    "predicted_probability",
    "log_loss_win",
    "winner_hit",
]
SUMMARY_COLUMNS = [
    "candidate",
    "kind",
    "feature_set",
    "C",
    "margin",
    "races",
    "log_loss_win",
    "delta_log_loss_win",
    "delta_log_loss_win_se",
    "winners",
    "winner_share",
]


def pole_margin(df: pd.DataFrame) -> pd.Series:
    """Lead of the pole sitter over P2 in percent of the pole time; on the pole sitter's row.

    Read from the qualifying of the race itself, from the last session (Q3, Q2, Q1) in which both
    set a time. Every other row is 0, and so is the whole race if it has not exactly one driver on
    position 1 and one on position 2, or if the two have no session in common.
    """
    latest_first = list(reversed(QUALI_TIME_COLUMNS))
    margin = pd.Series(0.0, index=df.index, name="pole_margin_pct")
    for _, race in df.groupby(["season", "round"], sort=False):
        pole = race.loc[race["quali_position"].eq(1).fillna(False)]
        second = race.loc[race["quali_position"].eq(2).fillna(False)]
        if len(pole) != 1 or len(second) != 1:
            continue
        ratio = (
            second[latest_first].astype("float64").iloc[0]
            / pole[latest_first].astype("float64").iloc[0]
        ).dropna()
        if not ratio.empty:
            margin.loc[pole.index] = 100.0 * (ratio.iloc[0] - 1.0)
    return margin


def win_probabilities(
    train: pd.DataFrame, race: pd.DataFrame, columns: list[str], c: float
) -> pd.Series:
    """Win chances of `race` from a logistic regression on `train`, normalized to add up to 1."""
    model = make_pipeline(
        SimpleImputer(strategy="median", keep_empty_features=True),
        StandardScaler(),
        LogisticRegression(C=c, max_iter=1000),
    )
    model.fit(feature_matrix(train, columns, "Training data"), train["finish_position"].eq(1))
    probability = model.predict_proba(feature_matrix(race, columns, "Race"))[:, 1]
    return pd.Series(probability / probability.sum(), index=race.index)


def model_name(feature_set: str, c: float) -> str:
    return f"logistic_{feature_set}_c{c:g}"


def override_name(margin: float) -> str:
    return f"pole_unless_margin_{margin:g}"


def _favourite(race: pd.DataFrame, probability: pd.Series) -> object:
    """The index of the driver with the highest chance, ties by `driver_id`."""
    order = race.assign(_p=probability).sort_values(["_p", "driver_id"], ascending=[False, True])
    return order.index[0]


def _record(
    records: list[dict[str, object]],
    race: pd.DataFrame,
    winner: object,
    season: int,
    round_number: int,
    candidate: str,
    pick: object,
    probability: pd.Series | None = None,
) -> None:
    """Add the row of one forecast; `pick` and `winner` are index labels of `race`."""
    known = probability is not None
    records.append(
        {
            "candidate": candidate,
            "season": season,
            "round": round_number,
            "predicted_driver": race.at[pick, "driver_id"],
            "predicted_probability": probability[pick] if known else None,
            "log_loss_win": -math.log(max(probability[winner], LOG_LOSS_FLOOR)) if known else None,
            "winner_hit": int(pick == winner),
        }
    )


def score_races(data: pd.DataFrame, config: ProjectConfig) -> pd.DataFrame:
    """Every forecast on every walk-forward test race of `data` (`RACE_COLUMNS`).

    `data` is a raw results table. The reference is the win chance of the odds of the configured
    final model, as in the odds backtest. The pole sitter and the override rules have no chances,
    so only their predicted winner is scored.
    """
    if config.odds is None:
        raise ValueError("The winner experiment needs the odds section of the configuration")
    spec = config.final_spec
    table = build_features(data, config.features)
    table = table.assign(pole_margin_pct=pole_margin(table))

    records: list[dict[str, object]] = []
    folds = walk_forward_folds(table, config.backtest.min_train_races)
    for season, round_number, train, race in folds:
        winners = race.index[race["finish_position"].eq(1)]
        if len(winners) != 1:
            raise ValueError(f"A race needs exactly one winner: {season} round {round_number}")
        record = partial(_record, records, race, winners[0], int(season), int(round_number))

        predictor = spec.predictor(config.features).fit(train.copy())
        odds = race_odds(predictor.score(race.copy()), train, race, config.odds)["win_probability"]
        favourite = _favourite(race, odds)
        record(REFERENCE, favourite, odds)
        pole = QualifyingPositionBaseline().fit(train.copy()).predict(race.copy()).idxmin()
        record(POLE_SITTER, pole)
        for feature_set, columns in WINNER_FEATURE_SETS.items():
            for c in C_VALUES:
                probability = win_probabilities(train, race, columns, c)
                record(model_name(feature_set, c), _favourite(race, probability), probability)
        for margin in MARGINS:
            overrule = odds[favourite] - odds[pole] > margin
            record(override_name(margin), favourite if overrule else pole)
    return pd.DataFrame.from_records(records, columns=RACE_COLUMNS)


def summarize_winner(per_race: pd.DataFrame) -> pd.DataFrame:
    """Means per candidate, with the paired log loss difference against the reference.

    The difference is candidate minus reference per race (negative is better) and its standard
    error `std(ddof=1) / sqrt(races)`, as for the odds.
    """
    settings = {REFERENCE: {"kind": "reference"}, POLE_SITTER: {"kind": "pole_sitter"}}
    for feature_set in WINNER_FEATURE_SETS:
        for c in C_VALUES:
            settings[model_name(feature_set, c)] = {
                "kind": "model",
                "feature_set": feature_set,
                "C": c,
            }
    for margin in MARGINS:
        settings[override_name(margin)] = {"kind": "override", "margin": margin}

    keys = ["season", "round"]
    loss = per_race.set_index(keys).groupby("candidate", sort=False)["log_loss_win"]
    reference = loss.get_group(REFERENCE).astype("float64")
    rows = []
    for candidate, scores in per_race.groupby("candidate", sort=False):
        values = loss.get_group(candidate).astype("float64")
        count = len(scores)
        row = {
            "candidate": candidate,
            **settings[candidate],
            "races": count,
            "winners": int(scores["winner_hit"].sum()),
            "winner_share": float(scores["winner_hit"].mean()),
        }
        if values.notna().all():
            difference = values - reference.reindex(values.index)
            row["log_loss_win"] = float(values.mean())
            row["delta_log_loss_win"] = float(difference.mean())
            row["delta_log_loss_win_se"] = float(difference.std(ddof=1) / math.sqrt(count))
        rows.append(row)
    return pd.DataFrame.from_records(rows, columns=SUMMARY_COLUMNS)


def select_best(summary: pd.DataFrame) -> pd.Series:
    """The model with the lowest mean log loss; on a tie fewer features, then a smaller `C`."""
    order = list(WINNER_FEATURE_SETS)
    models = [row for _, row in summary.loc[summary["kind"] == "model"].iterrows()]
    return min(
        models,
        key=lambda row: (
            round(float(row["log_loss_win"]), 9),
            order.index(row["feature_set"]),
            float(row["C"]),
        ),
    )


def adopt(delta: float, se: float, winners: int, pole_winners: int) -> bool:
    """The rule: better by more than one standard error and no fewer winners than the pole."""
    return delta < -se and winners >= pole_winners


def run_winner_experiment(
    data_dir: Path = RAW_DIR,
    output_path: Path = BACKTESTS_DIR / "winner_experiment.csv",
    *,
    config: ProjectConfig,
) -> pd.DataFrame:
    """Score all candidates on the validation races, write the summary and log the conclusion."""
    data = load_all_results(data_dir, last_season=VALIDATION_LAST_SEASON)
    summary = summarize_winner(score_races(data, config))
    _write_csv(summary, output_path)

    best = select_best(summary)
    pole_winners = int(summary.loc[summary["candidate"] == POLE_SITTER, "winners"].iloc[0])
    verdict = adopt(
        best["delta_log_loss_win"],
        best["delta_log_loss_win_se"],
        int(best["winners"]),
        pole_winners,
    )
    log.info(
        "Best candidate %s on %d races: delta log loss %+.4f (SE %.4f), %d winners against %d "
        "for the pole sitter: %s",
        best["candidate"],
        best["races"],
        best["delta_log_loss_win"],
        best["delta_log_loss_win_se"],
        best["winners"],
        pole_winners,
        "adopt" if verdict else "do not adopt",
    )
    return summary


def main(argv: list[str] | None = None) -> None:
    arguments = sys.argv[1:] if argv is None else argv
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    paths = {"output_path": Path(arguments[0])} if arguments else {}
    run_winner_experiment(config=load_config(), **paths)


if __name__ == "__main__":
    main()
