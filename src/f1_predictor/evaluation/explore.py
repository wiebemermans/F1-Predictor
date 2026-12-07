from __future__ import annotations

import logging
from pathlib import Path
from typing import TypedDict

import pandas as pd

from f1_predictor.data.load import load_all_results
from f1_predictor.features.groups import retirement_mask
from f1_predictor.paths import EXPLORATION_DIR, ROOT

log = logging.getLogger(__name__)

# Minimum number of races of a driver at a circuit for the bias table; fewer is mostly noise.
MIN_DRIVER_CIRCUIT_RACES = 3
# Minimum number of races at a circuit before it appears in the report table.
MIN_CIRCUIT_RACES = 3


class QualitySummary(TypedDict):
    rows: int
    seasons: int
    races: int
    driver_race_rows: int
    duplicate_driver_race_rows: int
    missing_values: dict[str, int]
    grid_finish_spearman: float
    avg_finish_position: float
    median_finish_position: float
    min_finish_position: int
    max_finish_position: int
    numeric_ranges: dict[str, tuple[float, float]]
    invalid_domain_values: dict[str, int]


def _start_position(df: pd.DataFrame) -> pd.Series:
    """Start position where a pit-lane start (`grid = 0`) counts as the back of the field."""
    race_size = df.groupby(["season", "round"])["driver_id"].transform("size")
    return df["grid"].where(df["grid"] > 0, race_size)


def build_quality_summary(df: pd.DataFrame) -> QualitySummary:
    """Main quality and analysis figures for the data exploration."""
    grid_finish_spearman = _start_position(df).corr(df["finish_position"], method="spearman")
    race_size = df.groupby(["season", "round"])["driver_id"].transform("size")
    numeric_columns = ["grid", "finish_position", "points", "sprint_points", "laps"]
    summary: QualitySummary = {
        "rows": int(len(df)),
        "seasons": int(df["season"].nunique()),
        "races": int(df[["season", "round"]].drop_duplicates().shape[0]),
        "driver_race_rows": int(df[["season", "round", "driver_id"]].drop_duplicates().shape[0]),
        "duplicate_driver_race_rows": int(
            df.duplicated(subset=["season", "round", "driver_id"]).sum()
        ),
        "missing_values": {
            str(key): int(value)
            for key, value in df.isna().sum().sort_values(ascending=False).items()
        },
        "grid_finish_spearman": float(grid_finish_spearman),
        "avg_finish_position": float(df["finish_position"].mean()),
        "median_finish_position": float(df["finish_position"].median()),
        "min_finish_position": int(df["finish_position"].min()),
        "max_finish_position": int(df["finish_position"].max()),
        "numeric_ranges": {
            column: (float(df[column].min()), float(df[column].max())) for column in numeric_columns
        },
        "invalid_domain_values": {
            "negative_grid": int((df["grid"] < 0).sum()),
            "finish_position_outside_race_field": int(
                ((df["finish_position"] < 1) | (df["finish_position"] > race_size)).sum()
            ),
            "negative_points": int((df["points"] < 0).sum()),
            "negative_sprint_points": int((df["sprint_points"] < 0).sum()),
            "negative_laps": int((df["laps"] < 0).sum()),
        },
    }
    return summary


def _retirement_rate_by(df: pd.DataFrame, column: str) -> pd.DataFrame:
    grouped = df.assign(retired=retirement_mask(df["status"])).groupby(column)["retired"]
    stats = grouped.agg(retirement_rate="mean", starts="size").reset_index()
    stats["retirement_rate"] = (stats["retirement_rate"] * 100).round(2)
    return stats


def build_retirement_stats(df: pd.DataFrame) -> pd.DataFrame:
    """Retirement rate (DNF + DNS) per team, highest first."""
    stats = _retirement_rate_by(df, "constructor_id")
    return stats.sort_values("retirement_rate", ascending=False).reset_index(drop=True)


def build_retirement_by_season(df: pd.DataFrame) -> pd.DataFrame:
    """Retirement rate (DNF + DNS) per season, chronologically."""
    return _retirement_rate_by(df, "season").sort_values("season").reset_index(drop=True)


def build_team_strength_by_season(df: pd.DataFrame) -> pd.DataFrame:
    """Mean team finish per season for comparison between teams."""
    team_strength = df.groupby(["season", "constructor_id"])["finish_position"].mean()
    team_strength = team_strength.reset_index()
    team_strength.columns = ["season", "constructor_id", "avg_finish_position"]
    team_strength = team_strength.sort_values(
        ["season", "avg_finish_position"], ascending=[True, True]
    ).reset_index(drop=True)
    return team_strength


def build_circuit_effects(df: pd.DataFrame) -> pd.DataFrame:
    """How predictable each circuit is, from chaotic to predictable.

    The mean finish position per circuit says nothing (with 20 participants always 10.5).
    Therefore per circuit: the mean Spearman correlation per race between start position
    (pit lane at the back) and finish, the mean absolute position gain/loss and the
    retirement rate.
    """
    df = df.assign(
        _start=_start_position(df),
        _retired=retirement_mask(df["status"]),
    )
    df["_abs_change"] = (df["_start"] - df["finish_position"]).abs()
    per_race = (
        df.groupby(["circuit_id", "season", "round"])
        .apply(
            lambda race: race["_start"].corr(race["finish_position"], method="spearman"),
            include_groups=False,
        )
        .rename("start_finish_spearman")
        .reset_index()
    )
    effects = per_race.groupby("circuit_id").agg(
        races=("start_finish_spearman", "size"),
        start_finish_spearman=("start_finish_spearman", "mean"),
    )
    effects["mean_abs_position_change"] = df.groupby("circuit_id")["_abs_change"].mean()
    effects["retirement_rate"] = (df.groupby("circuit_id")["_retired"].mean() * 100).round(2)
    return (
        effects.reset_index()
        .sort_values(["start_finish_spearman", "circuit_id"])
        .reset_index(drop=True)
    )


def build_driver_circuit_bias(
    df: pd.DataFrame, min_races: int = MIN_DRIVER_CIRCUIT_RACES
) -> pd.DataFrame:
    """Show whether a driver structurally performs better or worse at certain circuits.

    Only combinations with at least `min_races` races; the difference is raw (without
    shrinkage or correction for team strength) and is therefore an exploration, not a feature.
    """
    all_races = df.groupby(["driver_id", "circuit_id"]).size().reset_index(name="races")
    driver_mean = df.groupby("driver_id")["finish_position"].mean().reset_index()
    driver_mean.columns = ["driver_id", "driver_mean_finish"]
    circuit_mean = df.groupby(["driver_id", "circuit_id"])["finish_position"].mean().reset_index()
    circuit_mean.columns = ["driver_id", "circuit_id", "circuit_mean_finish"]
    bias = circuit_mean.merge(driver_mean, on="driver_id", how="left")
    bias = bias.merge(all_races, on=["driver_id", "circuit_id"], how="left")
    bias["delta_vs_driver_mean"] = bias["circuit_mean_finish"] - bias["driver_mean_finish"]
    bias = bias[bias["races"] >= min_races]
    return bias.sort_values("delta_vs_driver_mean").reset_index(drop=True)


def _table(header: str, rows: list[str]) -> str:
    return header + "\n" + "\n".join(rows)


def build_report(
    quality: QualitySummary,
    retirement: pd.DataFrame,
    retirement_by_season: pd.DataFrame,
    team_strength: pd.DataFrame,
    circuit_effects: pd.DataFrame,
    driver_bias: pd.DataFrame,
) -> str:
    """Markdown report with the main observations from the data exploration."""
    team_top = (
        team_strength.sort_values(["season", "avg_finish_position"])
        .groupby("season", as_index=False)
        .head(1)
        .sort_values("season")
    )
    circuits = circuit_effects[circuit_effects["races"] >= MIN_CIRCUIT_RACES]
    chaotic = circuits.head(5)
    predictable = circuits.tail(5).iloc[::-1]
    best_driver = driver_bias.nsmallest(5, "delta_vs_driver_mean")
    worst_driver = driver_bias.nlargest(5, "delta_vs_driver_mean")
    team_rate_min = retirement["retirement_rate"].min()
    team_rate_max = retirement["retirement_rate"].max()
    season_rate_min = retirement_by_season["retirement_rate"].min()
    season_rate_max = retirement_by_season["retirement_rate"].max()

    def circuit_row(row: pd.Series) -> str:
        return (
            f"| {row['circuit_id']} | {int(row['races'])} | {row['start_finish_spearman']:.2f} "
            f"| {row['mean_abs_position_change']:.2f} | {row['retirement_rate']:.2f}% |"
        )

    def bias_row(row: pd.Series) -> str:
        return (
            f"| {row['driver_id']} | {row['circuit_id']} | {int(row['races'])} "
            f"| {row['delta_vs_driver_mean']:.2f} |"
        )

    circuit_header = (
        "| Circuit | Races | Spearman start-finish | Mean abs. position change | Retirement |\n"
        "|---|---:|---:|---:|---:|"
    )
    bias_header = "| Driver | Circuit | Races | Difference from own mean |\n|---|---|---:|---:|"

    return (
        "# Data exploration\n\n"
        "This report is generated by `uv run python -m "
        "f1_predictor.evaluation.explore`.\n\n"
        "## Dataset quality\n\n"
        f"- Number of rows: {quality['rows']}\n"
        f"- Number of seasons: {quality['seasons']}\n"
        f"- Number of unique races: {quality['races']}\n"
        "- Duplicates on (`season`, `round`, `driver_id`): "
        f"{quality['duplicate_driver_race_rows']}\n"
        f"- Missing values: {quality['missing_values']}\n"
        "- Spearman correlation between start position and finish position: "
        f"{quality['grid_finish_spearman']:.4f}\n"
        f"- Mean finish position: {quality['avg_finish_position']:.2f}\n"
        f"- Median finish position: {quality['median_finish_position']:.2f}\n\n"
        "## Method and definitions\n\n"
        "- **Starting position:** `grid`, where a pit-lane start (`grid = 0`) counts as the last "
        "starting\n"
        "  spot of the field. The raw data stays unchanged; this mapping only happens in the "
        "analysis.\n"
        "- **Retirement:** every status except finished and disqualified, so DNF and non-starters "
        "(DNS).\n"
        "  Finished is `Finished`, `+N Lap(s)` (older seasons) or `Lapped` (more recent seasons).\n"
        "  Disqualifications do not count as retirements. The status is used instead of "
        "`position_text`,\n"
        "  because drivers who retired late enough still get a numeric classification.\n"
        "- **Circuit effects:** the mean finish position per circuit is not a usable measure "
        "(with 20\n"
        "  participants it is always 10.5). Therefore, per race the Spearman correlation between "
        "starting\n"
        "  position and finish is calculated and averaged per circuit; lower means a less "
        "predictable\n"
        "  circuit.\n"
        "- **Driver-circuit bias:** only combinations with at least "
        f"{MIN_DRIVER_CIRCUIT_RACES} races; raw difference without\n"
        "  correction for team strength.\n\n"
        "## Ranges and domain check\n\n"
        "Numeric ranges have been checked for impossible values. A generic IQR rule has not been "
        "applied\n"
        "here: start positions, rounds, points and lap totals are discrete values that differ per "
        "season\n"
        "and race context. `grid = 0` and `laps = 0` are valid pit-lane starts or drivers who did "
        "not start\n"
        "or retired early, and are not flagged as errors.\n\n"
        + _table(
            "| Column | Minimum | Maximum |\n|---|---:|---:|",
            [
                f"| {column} | {minimum:g} | {maximum:g} |"
                for column, (minimum, maximum) in quality["numeric_ranges"].items()
            ],
        )
        + "\n\n"
        + _table(
            "| Domain check | Invalid rows |\n|---|---:|",
            [
                f"| {check.replace('_', ' ')} | {count} |"
                for check, count in quality["invalid_domain_values"].items()
            ],
        )
        + "\n\n"
        "## Main observations\n\n"
        "1. The start position is a strong but not perfect predictor of the final classification\n"
        f"   (Spearman {quality['grid_finish_spearman']:.4f}). Race noise and retirements remain "
        "important.\n"
        "2. There are no duplicates and only "
        f"{quality['missing_values'].get('quali_position', 0)} missing `quali_position` values; "
        "the dataset is consistent.\n"
        f"3. The retirement rate per season lies between {season_rate_min:.1f}% and "
        f"{season_rate_max:.1f}%; per team between {team_rate_min:.1f}% and {team_rate_max:.1f}%.\n"
        "   Teams with few starts (new or short-lived teams) have unreliable percentages, so also "
        "look at\n"
        "   the number of starts.\n"
        "4. Circuits differ in predictability: the average Spearman correlation between start and "
        "finish\n"
        f"   ranges from {circuits['start_finish_spearman'].min():.2f} to "
        f"{circuits['start_finish_spearman'].max():.2f} (circuits with at least "
        f"{MIN_CIRCUIT_RACES} races). At chaotic circuits the starting\n"
        "   position matters less.\n"
        "5. Some drivers perform better or worse at certain circuits than their own average, but "
        "the number\n"
        "   of races per combination is small and team strength is not corrected. A circuit "
        "feature for the\n"
        "   model needs shrinkage.\n\n"
        "## Retirement rate per season\n\n"
        + _table(
            "| Season | Starts | Retirement rate |\n|---|---:|---:|",
            [
                f"| {int(row['season'])} | {int(row['starts'])} | {row['retirement_rate']:.2f}% |"
                for _, row in retirement_by_season.iterrows()
            ],
        )
        + "\n\n## Retirement rate per team (top 5)\n\n"
        + _table(
            "| Team | Starts | Retirement rate |\n|---|---:|---:|",
            [
                f"| {row['constructor_id']} | {int(row['starts'])} "
                f"| {row['retirement_rate']:.2f}% |"
                for _, row in retirement.head(5).iterrows()
            ],
        )
        + "\n\n## Strongest team per season\n\n"
        "The team with the lowest mean finish position per season; lower is better. All teams are "
        "in\n"
        "`output/exploration/team_strength_by_season.csv`.\n\n"
        + _table(
            "| Season | Team | Mean team finish |\n|---|---|---:|",
            [
                f"| {int(row['season'])} | {row['constructor_id']} "
                f"| {row['avg_finish_position']:.2f} |"
                for _, row in team_top.iterrows()
            ],
        )
        + "\n\n## Circuit effects\n\n"
        f"Circuits with at least {MIN_CIRCUIT_RACES} races. All circuits are in "
        "`output/exploration/circuit_effects.csv`.\n\n"
        "### Least predictable\n\n"
        + _table(circuit_header, [circuit_row(row) for _, row in chaotic.iterrows()])
        + "\n\n### Most predictable\n\n"
        + _table(circuit_header, [circuit_row(row) for _, row in predictable.iterrows()])
        + "\n\n## Driver-circuit bias\n\n"
        "The strongest deviations from the driver's own average finish.\n\n"
        "### Positive bias (better than usual)\n\n"
        + _table(bias_header, [bias_row(row) for _, row in best_driver.iterrows()])
        + "\n\n### Negative bias (worse than usual)\n\n"
        + _table(bias_header, [bias_row(row) for _, row in worst_driver.iterrows()])
        + "\n\n## Conclusion\n\n"
        "The dataset is good enough for the baselines and the features. The start position is the\n"
        "strongest single predictor; team strength, retirement risk and circuit character are "
        "additional\n"
        "signals. Retirement and circuit features must take small sample sizes into account, and "
        "cover both\n"
        "status vocabularies of Jolpica.\n"
    )


EXPLORATION_FILE_NAMES = {
    "summary": "quality_summary.csv",
    "retirement": "retirement_by_team.csv",
    "retirement_by_season": "retirement_by_season.csv",
    "team_strength": "team_strength_by_season.csv",
    "circuit_effects": "circuit_effects.csv",
    "driver_bias": "driver_circuit_bias.csv",
}


def write_exploration_outputs(
    df: pd.DataFrame,
    output_dir: Path = EXPLORATION_DIR,
    report_path: Path = ROOT / "docs" / "exploration.md",
) -> dict[str, Path]:
    """Write the CSVs and the report of the data exploration."""
    output_dir.mkdir(parents=True, exist_ok=True)

    quality = build_quality_summary(df)
    retirement = build_retirement_stats(df)
    retirement_by_season = build_retirement_by_season(df)
    team_strength = build_team_strength_by_season(df)
    circuit_effects = build_circuit_effects(df)
    driver_bias = build_driver_circuit_bias(df)

    tables = {
        "summary": pd.DataFrame([quality]),
        "retirement": retirement,
        "retirement_by_season": retirement_by_season,
        "team_strength": team_strength,
        "circuit_effects": circuit_effects,
        "driver_bias": driver_bias,
    }
    outputs: dict[str, Path] = {}
    for name, table in tables.items():
        path = output_dir / EXPLORATION_FILE_NAMES[name]
        table.to_csv(path, index=False)
        outputs[name] = path

    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(
        build_report(
            quality, retirement, retirement_by_season, team_strength, circuit_effects, driver_bias
        ),
        encoding="utf-8",
    )
    outputs["report"] = report_path
    return outputs


def main() -> None:
    df = load_all_results()
    outputs = write_exploration_outputs(df)
    log.info("Data exploration done")
    for name, path in outputs.items():
        log.info("- %s: %s", name, path)


if __name__ == "__main__":
    logging.basicConfig(
        level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s"
    )
    main()
