"""Feature groups for a prediction after qualifying and before the race.

Every group function receives the full race table with `race_index` and returns only its own
feature columns, with the same index as the input. Historical features use
only races before race N: per series first `shift(1)`, only then rolling/expanding.
Of race N itself only data known after qualifying is used
(`quali_position`, the qualifying times, `constructor_id`, `circuit_id` and the entry list).
The meaning of each feature is described in `docs/features.md`.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import pandas as pd

from f1_predictor.data.parse import QUALI_TIME_COLUMNS

if TYPE_CHECKING:
    from .build import FeatureConfig

# Upper limit of `quali_gap_pct`, in percent: the 107% rule of qualifying.
QUALI_GAP_CAP = 7.0

# `constructor_id` -> lineage root (the id the lineage has in the 2014 data; a label). The same
# factory and entry raced on under a new id after a rename; takeovers (Lotus -> Renault,
# Sauber -> Audi) are linked too. At a season start every team's form is last year's car
# anyway. Ids not listed are their own lineage (brand-new teams start without history); a
# future rename needs a new entry. The map covers the renames from 2010 onward; seasons before
# 2010 need the renames of that era, each pointing straight at the root (no chains), e.g.
# `honda` and `brawn` -> `mercedes`, `bmw_sauber` -> `sauber`.
TEAM_LINEAGE: dict[str, str] = {
    "renault": "lotus_f1",
    "alpine": "lotus_f1",
    "manor": "marussia",
    "virgin": "marussia",
    "lotus_racing": "caterham",
    "racing_point": "force_india",
    "aston_martin": "force_india",
    "alphatauri": "toro_rosso",
    "rb": "toro_rosso",
    "alfa": "sauber",
    "audi": "sauber",
}


def retirement_mask(status: pd.Series) -> pd.Series:
    """True for retirements (DNF) and non-starters (DNS).

    Jolpica uses two status vocabularies: older seasons "+1 Lap", "+2 Laps", ...;
    more recent seasons "Lapped". Both count as finished. Disqualifications do not count
    as retirements: the car completed the race and it says nothing about reliability.
    """
    status = status.fillna("").astype(str).str.strip().str.lower()
    finished_like = (
        status.eq("finished")
        | status.eq("lapped")
        | status.str.fullmatch(r"\+\d+\s*laps?", na=False)
    )
    return ~(finished_like | status.eq("disqualified"))


def _chronological(df: pd.DataFrame) -> pd.DataFrame:
    return df.sort_values("race_index", kind="stable")


def _prior_rolling_mean(
    values: pd.Series, keys: pd.Series | list[pd.Series], window: int
) -> pd.Series:
    """Mean of the previous `window` values per key; the current row does not count.

    `values` must be sorted chronologically. Missing values in the window do not count
    towards the mean; without earlier values the result is NaN.
    """
    return values.groupby(keys, sort=False).transform(
        lambda series: series.shift(1).rolling(window, min_periods=1).mean()
    )


def _prior_expanding_mean(values: pd.Series, keys: pd.Series | list[pd.Series]) -> pd.Series:
    """Mean of all previous values per key; the current row does not count."""
    return values.groupby(keys, sort=False).transform(
        lambda series: series.shift(1).expanding().mean()
    )


def _as_float(column: pd.Series) -> pd.Series:
    """Numeric column as float64; missing values (also `pd.NA`) become NaN."""
    return pd.to_numeric(column, errors="raise").astype("float64")


def starting_position(df: pd.DataFrame, config: FeatureConfig) -> pd.DataFrame:
    """Qualifying position of race N; missing counts as last place of the field.

    Deliberately `quali_position` and not `grid`: the prediction moment is after qualifying,
    before any grid penalties (see `docs/evaluation.md`).
    """
    field_size = df.groupby("race_index")["driver_id"].transform("size").astype("float64")
    quali = _as_float(df["quali_position"])
    missing = quali.isna()
    return pd.DataFrame(
        {
            "start_position": quali.where(~missing, field_size),
            "start_quali_missing": missing.astype("int64"),
        },
        index=df.index,
    )


def driver_form(df: pd.DataFrame, config: FeatureConfig) -> pd.DataFrame:
    """Recent form of the driver over the driver's own previous races (across seasons)."""
    ordered = _chronological(df)
    drivers = ordered["driver_id"]
    finish = _as_float(ordered["finish_position"])
    points = _as_float(ordered["points"])
    retired = retirement_mask(ordered["status"]).astype("float64")

    columns: dict[str, pd.Series] = {}
    for window in config.form_windows:
        columns[f"driver_finish_mean_{window}"] = _prior_rolling_mean(finish, drivers, window)
    for window in config.form_windows:
        columns[f"driver_points_mean_{window}"] = _prior_rolling_mean(points, drivers, window)
    columns[f"driver_retirement_rate_{config.rate_window}"] = _prior_rolling_mean(
        retired, drivers, config.rate_window
    )
    return pd.DataFrame(columns, index=ordered.index).reindex(df.index)


def team_lineage(constructor_id: pd.Series, race_index: pd.Series) -> pd.Series:
    """The lineage (`TEAM_LINEAGE` root) of every `constructor_id`, with the same index.

    An id that is not in the map is its own lineage. Two ids of one lineage in the same race
    would silently merge two teams, so that is a `ValueError`: a wrong map entry. `race_index`
    only identifies the race (any number that is equal within a race) and is used in the message.
    """
    lineage = constructor_id.map(TEAM_LINEAGE).fillna(constructor_id)
    ids_per_team_race = constructor_id.groupby([lineage, race_index]).nunique()
    merged = ids_per_team_race[ids_per_team_race > 1]
    if not merged.empty:
        lineage_id, race = merged.index[0]
        raise ValueError(
            f"TEAM_LINEAGE links teams that race in the same race: lineage {lineage_id!r} "
            f"in race_index {race}"
        )
    return lineage


def team_form(df: pd.DataFrame, config: FeatureConfig) -> pd.DataFrame:
    """Recent form of the team, as a measure of the strength of the car.

    First summarize per (team, race) and only then shift: a `shift(1)` on
    driver rows would let the result of the teammate in the same race count.
    The team is its lineage (`TEAM_LINEAGE`): a renamed team continues its history under the new
    `constructor_id`, and an id that returns after a gap continues from the team that raced
    in between instead of from its own stale races. A team without an entry starts
    without history. `constructor_id` itself is left untouched.
    """
    lineage = team_lineage(df["constructor_id"], df["race_index"])
    per_team_race = (
        df.assign(
            _lineage=lineage,
            _finish=_as_float(df["finish_position"]),
            _points=_as_float(df["points"]),
        )
        .groupby(["_lineage", "race_index"], sort=True)
        .agg(_finish=("_finish", "mean"), _points=("_points", "sum"))
        .reset_index()
    )
    teams = per_team_race["_lineage"]
    columns: dict[str, pd.Series] = {}
    for window in config.form_windows:
        columns[f"team_finish_mean_{window}"] = _prior_rolling_mean(
            per_team_race["_finish"], teams, window
        )
    for window in config.form_windows:
        columns[f"team_points_mean_{window}"] = _prior_rolling_mean(
            per_team_race["_points"], teams, window
        )
    team_features = pd.DataFrame(columns).set_index(
        pd.MultiIndex.from_frame(per_team_race[["_lineage", "race_index"]])
    )
    joined = (
        df[["race_index"]]
        .assign(_lineage=lineage)
        .join(team_features, on=["_lineage", "race_index"])
    )
    return joined.drop(columns=["_lineage", "race_index"])


def championship(df: pd.DataFrame, config: FeatureConfig) -> pd.DataFrame:
    """Championship standings before race N within the same season.

    Race plus sprint points of earlier rounds; the sprint of race N does not count, as
    in `ChampionshipPointsBaseline`. The position is the rank among the participants of race N
    (most points = 1, equal points share the best rank).
    """
    ordered = _chronological(df)
    weekend_points = _as_float(ordered["points"]) + _as_float(ordered["sprint_points"])
    points_before = weekend_points.groupby(
        [ordered["season"], ordered["driver_id"]], sort=False
    ).transform(lambda series: series.shift(1, fill_value=0.0).cumsum())
    position_before = points_before.groupby(ordered["race_index"]).rank(
        method="min", ascending=False
    )
    return pd.DataFrame(
        {"champ_points_before": points_before, "champ_position_before": position_before},
        index=ordered.index,
    ).reindex(df.index)


def circuit_history(df: pd.DataFrame, config: FeatureConfig) -> pd.DataFrame:
    """Deviation of the driver at this circuit relative to the driver's own average.

    `circuit_delta_shrunk = n / (n + k) * (mean finish at circuit - mean finish overall)`,
    both over races before race N, with n earlier races at this circuit and k the shrinkage.
    Negative means better than usual; without circuit history the value is 0.
    """
    ordered = _chronological(df)
    finish = _as_float(ordered["finish_position"])
    driver_circuit = [ordered["driver_id"], ordered["circuit_id"]]
    prior_races = ordered.groupby(["driver_id", "circuit_id"], sort=False).cumcount()
    circuit_mean = _prior_expanding_mean(finish, driver_circuit)
    driver_mean = _prior_expanding_mean(finish, ordered["driver_id"])
    weight = prior_races / (prior_races + config.circuit_shrinkage)
    delta = (weight * (circuit_mean - driver_mean)).where(prior_races > 0, 0.0)
    return pd.DataFrame(
        {
            "circuit_prior_races": prior_races.astype("int64"),
            "circuit_delta_shrunk": delta.astype("float64"),
        },
        index=ordered.index,
    ).reindex(df.index)


def teammate(df: pd.DataFrame, config: FeatureConfig) -> pd.DataFrame:
    """Comparison with the teammate(s) in the same team and the same race.

    `teammate_quali_gap`: own qualifying position minus the mean of the teammates
    in race N (negative = faster). `teammate_beat_rate_{n}`: share of teammates beaten
    over the driver's previous n races; races without a teammate do not count.
    """
    team_race = [df["race_index"], df["constructor_id"]]
    team_size = df.groupby(["race_index", "constructor_id"])["driver_id"].transform("size")

    quali = _as_float(df["quali_position"])
    quali_group = quali.groupby(team_race)
    other_quali_count = quali_group.transform("count") - quali.notna().astype("int64")
    other_quali_mean = (quali_group.transform("sum") - quali.fillna(0.0)) / other_quali_count
    quali_gap = (quali - other_quali_mean).where(quali.notna() & (other_quali_count > 0))

    finish = _as_float(df["finish_position"])
    # Number of teammates with a worse finish: team size minus (#drivers with finish <= own).
    beaten = team_size - finish.groupby(team_race).rank(method="max")
    beat_share = (beaten / (team_size - 1)).where(team_size > 1)

    ordered_index = _chronological(df).index
    beat_rate = _prior_rolling_mean(
        beat_share.loc[ordered_index], df.loc[ordered_index, "driver_id"], config.rate_window
    )
    return pd.DataFrame(
        {
            "teammate_quali_gap": quali_gap.astype("float64"),
            f"teammate_beat_rate_{config.rate_window}": beat_rate.reindex(df.index),
        },
        index=df.index,
    )


def quali_pace(df: pd.DataFrame, config: FeatureConfig) -> pd.DataFrame:
    """Qualifying gap to the pole sitter of race N, in percent of the pole sitter's lap time.

    Per driver the last session (Q3, then Q2, then Q1) in which both the driver and the pole
    sitter (`quali_position == 1`) set a time: like-for-like conditions, also when the track
    gets wet or dries up between sessions. The pole sitter gets 0; small negative values are
    possible (faster than the pole sitter in an earlier session). The gap is capped at 7%.
    A driver without a time in common with the pole sitter gets the cap (the slowest value);
    in a race in which the pole sitter has no time at all, the whole race stays empty.
    """
    latest_first = list(reversed(QUALI_TIME_COLUMNS))
    times = df[latest_first].astype("float64")
    is_pole = _as_float(df["quali_position"]).eq(1.0)
    pole_times = times.where(is_pole, axis=0).groupby(df["race_index"]).transform("max")

    # The first session from Q3 to Q1 in which both have a time.
    ratio = (times / pole_times).bfill(axis=1).iloc[:, 0]
    gap = (100.0 * (ratio - 1.0)).clip(upper=QUALI_GAP_CAP)
    race_has_pole_time = pole_times.notna().any(axis=1)
    gap = gap.where(gap.notna() | ~race_has_pole_time, QUALI_GAP_CAP)
    return pd.DataFrame({"quali_gap_pct": gap.astype("float64")}, index=df.index)
