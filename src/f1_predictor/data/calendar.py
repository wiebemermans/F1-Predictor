"""The next race according to the race calendar: which race can be predicted now.

`race_to_predict` uses the calendar of the current year (UTC) to decide which race
`f1 predict --next` and the scheduled workflow should predict now; `next_race` picks the first
race that has not started yet. The considerations are described in `docs/automation.md`.
"""

from __future__ import annotations

import logging
from datetime import UTC, datetime
from typing import Any

import pandas as pd

from f1_predictor.data.fetch import fetch_schedule
from f1_predictor.data.jolpica import JolpicaClient

log = logging.getLogger(__name__)


def next_race(schedule: pd.DataFrame, now: datetime) -> dict[str, Any] | None:
    """The first race in the calendar that has not started at `now`; otherwise `None`."""
    if now.tzinfo is None:
        raise ValueError("now must have a time zone (UTC)")
    upcoming = schedule.loc[schedule["race_start"] > pd.Timestamp(now)]
    if upcoming.empty:
        return None
    return upcoming.sort_values("race_start", kind="stable").iloc[0].to_dict()


def race_to_predict(
    now: datetime | None = None, client: JolpicaClient | None = None
) -> tuple[int, int] | None:
    """Season and round of the next race, or `None` if there is nothing to predict now.

    Uses the calendar of the current year (UTC). Nothing to do: there is no upcoming race
    left (or the calendar has not been published yet), or qualifying of the next race has not
    started yet. Before that qualifying the previous race does not have to be in the data yet,
    so no attempt is made at all. Whether the qualifying result is already available only
    becomes clear in `predict_race`.
    """
    now = now or datetime.now(UTC)
    race = next_race(fetch_schedule(now.year, client), now)
    if race is None:
        log.info("No upcoming race in the %d calendar; nothing to predict", now.year)
        return None
    season, round_number = int(race["season"]), int(race["round"])
    qualifying_start = race["qualifying_start"]
    if not pd.isna(qualifying_start) and pd.Timestamp(now) < qualifying_start:
        log.info(
            "Next race: %s (%d round %d); qualifying only starts at %s, nothing to predict",
            race["race_name"],
            season,
            round_number,
            qualifying_start.isoformat(),
        )
        return None
    log.info("Next race: %s (%d round %d)", race["race_name"], season, round_number)
    return season, round_number
