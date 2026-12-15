"""Driver and team Elo ratings after the latest race, as JSON for a website (`f1 elo`).

The rating itself is `features/elo.py`. This module only reports it: the strength of every
driver and team of the latest season after the latest race, how much that race moved them, and
the course of the ratings over the races of that season. The JSON format is described in
`docs/usage.md`.
"""

from __future__ import annotations

import logging
from collections.abc import Mapping
from pathlib import Path
from typing import Any

import pandas as pd

from f1_predictor.features.elo import (
    ELO_INITIAL,
    ELO_REQUIRED_COLUMNS,
    ELO_SCALE,
    EloParams,
    EloState,
    elo_state,
)
from f1_predictor.features.groups import team_lineage
from f1_predictor.models.common import classified_mask
from f1_predictor.output import json_ready, write_json_if_changed
from f1_predictor.paths import ELO_PATH
from f1_predictor.runinfo import utc_now

log = logging.getLogger(__name__)

ELO_SCHEMA_VERSION = 1
# Raw columns that the report needs on top of the ones of the rating itself.
REPORT_COLUMNS = ("race_name", "date", "driver_code")


def _round(value: float) -> float:
    """Round to one decimal; `+ 0.0` turns a negative zero into a plain zero."""
    return round(float(value), 1) + 0.0


def _strength(state: EloState, driver_id: str, lineage: str) -> float:
    """Driver rating plus the rating of the team lineage; unknown ids have `ELO_INITIAL`."""
    return state.drivers.get(driver_id, ELO_INITIAL) + state.teams.get(lineage, ELO_INITIAL)


def _history_entry(state: EloState, race: pd.DataFrame) -> dict[str, Any]:
    """The ratings of the participants of one race, from the state after that race."""
    first = race.iloc[0]
    strengths = {
        driver: _strength(state, driver, lineage)
        for driver, lineage in zip(race["driver_id"], race["_lineage"], strict=True)
    }
    ratings = {lineage: state.teams.get(lineage, ELO_INITIAL) for lineage in race["_lineage"]}
    return {
        "season": int(first["season"]),
        "round": int(first["round"]),
        "race_name": first["race_name"],
        "drivers": [
            {"driver_id": driver, "strength": _round(value)}
            for driver, value in sorted(strengths.items(), key=lambda item: (-item[1], item[0]))
        ],
        "teams": [
            {"team": lineage, "rating": _round(value)}
            for lineage, value in sorted(ratings.items(), key=lambda item: (-item[1], item[0]))
        ],
    }


def elo_ratings_payload(
    results: pd.DataFrame, params: EloParams, *, run: Mapping[str, Any]
) -> dict[str, Any]:
    """The Elo ratings after the latest race in `results` (raw results, one row per driver).

    Reported are the ratings as they stand after the latest race, before the reversion towards
    the mean that the next season will apply at its first race. Only the drivers and teams of
    the latest season are listed, ranked on their strength (driver rating `D` plus the rating
    `T` of the team lineage); ties are broken on the id. A driver has the team of their latest
    race of that season, a team (the root id of its `TEAM_LINEAGE`) the `constructor_id` of its
    latest race. `change` is the effect of the latest race alone, without the reversion of a new
    season; a driver who did not race in it has a change of 0. `races` counts the races in the
    whole data in which the driver was classified (a duel on the finishing order, see
    `features/elo.py`). `history` holds, per race of the latest season, the ratings after that
    race of the participants of that race. Ratings and changes are rounded to one decimal; the
    ranks and the changes come from the unrounded values.
    """
    required = [*ELO_REQUIRED_COLUMNS, *REPORT_COLUMNS]
    missing = [column for column in required if column not in results.columns]
    if missing:
        raise ValueError(f"Results lack columns for the Elo ratings: {missing}")
    if results.empty:
        raise ValueError("No results: the Elo ratings need at least one race")

    table = results.sort_values(["season", "round"], kind="stable").reset_index(drop=True)
    season, latest_round = (int(value) for value in table[["season", "round"]].iloc[-1])
    in_season = table["season"] == season
    is_latest = in_season & (table["round"] == latest_round)
    this_season = table.loc[in_season].copy()
    this_season["_lineage"] = team_lineage(
        this_season["constructor_id"], this_season["round"]
    ).astype(str)

    # The state after every race of the season (a pass over all races takes about 0.1 s).
    history = []
    for number, race in this_season.groupby("round", sort=True):
        upto = table.loc[(table["season"] < season) | (in_season & (table["round"] <= number))]
        history.append(_history_entry(elo_state(upto, params), race))
    after = elo_state(table, params)
    # The state at the start of the latest race, with the reversion of a new season applied: the
    # change then is only the effect of the race itself.
    before = elo_state(table.loc[~is_latest], params)
    before.start_race(season, params)

    latest = this_season.loc[this_season["round"] == latest_round]
    first = latest.iloc[0]
    before_strength = {
        driver: _strength(before, driver, lineage)
        for driver, lineage in zip(latest["driver_id"], latest["_lineage"], strict=True)
    }
    classified_races = classified_mask(table).groupby(table["driver_id"]).sum()

    drivers = []
    for row in this_season.drop_duplicates("driver_id", keep="last").to_dict("records"):
        driver, lineage = row["driver_id"], row["_lineage"]
        strength = _strength(after, driver, lineage)
        drivers.append(
            (
                strength,
                {
                    "driver_id": driver,
                    "driver_code": row["driver_code"],
                    "constructor_id": row["constructor_id"],
                    "driver_rating": _round(after.drivers.get(driver, ELO_INITIAL)),
                    "team_rating": _round(after.teams.get(lineage, ELO_INITIAL)),
                    "strength": _round(strength),
                    "rank": 0,
                    "change": _round(strength - before_strength[driver])
                    if driver in before_strength
                    else 0.0,
                    "races": int(classified_races.get(driver, 0)),
                },
            )
        )
    drivers.sort(key=lambda item: (-item[0], item[1]["driver_id"]))
    for rank, (_, entry) in enumerate(drivers, start=1):
        entry["rank"] = rank

    teams = []
    for row in this_season.drop_duplicates("_lineage", keep="last").to_dict("records"):
        lineage = row["_lineage"]
        rating = after.teams.get(lineage, ELO_INITIAL)
        teams.append(
            (
                rating,
                {
                    "team": lineage,
                    "constructor_id": row["constructor_id"],
                    "rating": _round(rating),
                    "rank": 0,
                    "change": _round(rating - before.teams.get(lineage, ELO_INITIAL)),
                },
            )
        )
    teams.sort(key=lambda item: (-item[0], item[1]["team"]))
    for rank, (_, entry) in enumerate(teams, start=1):
        entry["rank"] = rank

    return json_ready(
        {
            "schema_version": ELO_SCHEMA_VERSION,
            "generated_at": utc_now(),
            "after_race": {
                "season": season,
                "round": latest_round,
                "race_name": first["race_name"],
                "date": pd.Timestamp(first["date"]).date(),
            },
            "params": {
                "k_driver": params.k_driver,
                "k_team": params.k_team,
                "reversion_driver": params.reversion_driver,
                "reversion_team": params.reversion_team,
                "initial": ELO_INITIAL,
                "scale": ELO_SCALE,
            },
            "drivers": [entry for _, entry in drivers],
            "teams": [entry for _, entry in teams],
            "history": history,
            "run": dict(run),
        }
    )


def write_elo_ratings(payload: Mapping[str, Any], output_path: Path = ELO_PATH) -> Path:
    """Write the ratings; only on a substantive change (`generated_at` and `run` do not count)."""
    if write_json_if_changed(output_path, payload):
        log.info("Elo ratings saved: %s", output_path)
    else:
        log.info("Elo ratings unchanged, not rewritten: %s", output_path)
    return output_path


def format_elo_ratings(payload: Mapping[str, Any], top: int = 10) -> str:
    """Readable table of the `top` strongest drivers for the terminal, plus the latest race."""
    race = payload["after_race"]
    drivers = payload["drivers"]
    lines = [
        f"Elo ratings after {race['race_name']} {race['season']} "
        f"(round {race['round']}, {race['date']})",
        f"{'Rank':>4}  {'Driver':<8} {'Team':<16} {'Strength':>8} {'Driver':>8} {'Team':>8} "
        f"{'Change':>7}",
    ]
    for row in drivers[:top]:
        name = row["driver_code"] or row["driver_id"]
        lines.append(
            f"{row['rank']:>4}  {name:<8} {row['constructor_id']:<16} {row['strength']:>8.1f} "
            f"{row['driver_rating']:>8.1f} {row['team_rating']:>8.1f} {row['change']:>+7.1f}"
        )
    if len(drivers) > top:
        lines.append(f"(top {top} of {len(drivers)} drivers; all of them are in the JSON file)")
    return "\n".join(lines)
