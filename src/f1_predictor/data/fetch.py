"""Build one table per season (results + qualifying + sprint) and save it as parquet."""

from __future__ import annotations

import logging
from collections.abc import Callable
from datetime import date
from pathlib import Path
from typing import Any

import pandas as pd
import pyarrow.parquet as pq

from f1_predictor.data.jolpica import JolpicaClient
from f1_predictor.data.parse import (
    QUALI_TIME_COLUMNS,
    flatten_qualifying,
    flatten_race_entry,
    flatten_results,
    flatten_schedule,
    flatten_sprint,
)
from f1_predictor.paths import CACHE_DIR, RAW_DIR

log = logging.getLogger(__name__)

KEYS = ["season", "round", "driver_id"]
SCHEDULE_COLUMNS = [
    "season",
    "round",
    "race_name",
    "circuit_id",
    "date",
    "race_start",
    "qualifying_start",
]


class NoResultsError(ValueError):
    """A season has no race result (yet)."""


class QualifyingNotAvailableError(LookupError):
    """There is no qualifying result (yet) for the requested race."""


def _collect(
    client: JolpicaClient,
    season: int,
    endpoint: str,
    flatten: Callable[[dict[str, Any]], list[dict[str, Any]]],
) -> pd.DataFrame:
    rows: list[dict[str, Any]] = []
    for race in client.races(f"{season}/{endpoint}"):
        rows.extend(flatten(race))
    return pd.DataFrame(rows)


def build_season_table(season: int, client: JolpicaClient) -> pd.DataFrame:
    df = _collect(client, season, "results", flatten_results)
    if df.empty:
        raise NoResultsError(f"No results found for {season}")

    quali = _collect(client, season, "qualifying", flatten_qualifying)
    if quali.empty:
        df["quali_position"] = pd.NA
        df[list(QUALI_TIME_COLUMNS)] = float("nan")
    else:
        df = df.merge(quali, on=KEYS, how="left", validate="one_to_one")

    sprint = _collect(client, season, "sprint", flatten_sprint)
    if sprint.empty:
        df["sprint_points"] = 0.0
    else:
        df = df.merge(sprint, on=KEYS, how="left", validate="one_to_one")
        df["sprint_points"] = df["sprint_points"].fillna(0.0)

    df["date"] = pd.to_datetime(df["date"])
    df["quali_position"] = df["quali_position"].astype("Int64")
    df[list(QUALI_TIME_COLUMNS)] = df[list(QUALI_TIME_COLUMNS)].astype("float64")
    df = df.sort_values(["round", "finish_position"]).reset_index(drop=True)

    if df["round"].nunique() != df["round"].max():
        log.warning("%d: gaps in the round numbers, check the data", season)
    return df


def season_path(season: int) -> Path:
    return RAW_DIR / f"results_{season}.parquet"


def has_quali_times(path: Path) -> bool:
    """Whether a season file has the qualifying-time columns (added after the first fetch)."""
    return set(QUALI_TIME_COLUMNS).issubset(pq.read_schema(path).names)


def save_season(df: pd.DataFrame, season: int) -> Path:
    path = season_path(season)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")  # write to a temporary file first: no half file after a crash
    df.to_parquet(tmp, index=False)
    tmp.replace(path)
    return path


def fetch_seasons(
    start: int,
    end: int,
    force: bool = False,
    client: JolpicaClient | None = None,
) -> list[int]:
    """Fetch seasons; returns the list of failed seasons."""
    client = client or JolpicaClient(CACHE_DIR / "jolpica")
    this_year = date.today().year
    failed: list[int] = []
    for season in range(start, end + 1):
        # Past seasons no longer change; always refresh the current season. A file from before
        # the qualifying times were stored is fetched again, so old data (also in the cache of
        # the automation) repairs itself.
        path = season_path(season)
        if path.exists() and not force and season < this_year:
            if has_quali_times(path):
                log.info("%d: already exists, skipped", season)
                continue
            log.info("%d: file lacks the qualifying times, fetched again", season)
        try:
            df = build_season_table(season, client)
            save_season(df, season)
            log.info(
                "%d: %d rows, %d races saved",
                season,
                len(df),
                df["round"].nunique(),
            )
        except NoResultsError:
            # Before the first race of the year there is nothing to fetch yet; that is not an error.
            if season >= this_year:
                log.warning("%d: no race results yet, season skipped", season)
                continue
            log.exception("%d: failed", season)
            failed.append(season)
        except Exception:
            log.exception("%d: failed", season)
            failed.append(season)
    return failed


def fetch_race_entry(
    season: int, round_number: int, client: JolpicaClient | None = None
) -> pd.DataFrame:
    """Participants, teams, qualifying positions and times of one race, also before the race.

    Without `client` a client without cache is used: an empty response from before
    qualifying must not come back from the cache after qualifying has been run.
    """
    client = client or JolpicaClient()
    rows: list[dict[str, Any]] = []
    for race in client.races(f"{season}/{round_number}/qualifying"):
        rows.extend(flatten_race_entry(race))
    if not rows:
        raise QualifyingNotAvailableError(
            f"No qualifying result yet for {season} round {round_number}; predict after qualifying"
        )
    entry = pd.DataFrame(rows)
    entry["date"] = pd.to_datetime(entry["date"])
    entry["quali_position"] = entry["quali_position"].astype("Int64")
    entry[list(QUALI_TIME_COLUMNS)] = entry[list(QUALI_TIME_COLUMNS)].astype("float64")
    return entry.sort_values(["quali_position", "driver_id"]).reset_index(drop=True)


def fetch_schedule(season: int, client: JolpicaClient | None = None) -> pd.DataFrame:
    """The race calendar of one season, with the start of race and qualifying in UTC.

    Without `client` a client without cache is used: a calendar can change
    (moved or cancelled races) and an outdated response must not stick around.
    A season whose calendar has not been published yet gives an empty table.
    """
    client = client or JolpicaClient()
    rows = [flatten_schedule(race) for race in client.races(str(season))]
    schedule = pd.DataFrame(rows, columns=SCHEDULE_COLUMNS)
    schedule["date"] = pd.to_datetime(schedule["date"])
    for column in ("race_start", "qualifying_start"):
        schedule[column] = pd.to_datetime(schedule[column], utc=True)
    return schedule.sort_values("round").reset_index(drop=True)
