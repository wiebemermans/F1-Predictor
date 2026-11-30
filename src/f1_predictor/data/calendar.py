"""De volgende race volgens de racekalender: welke race er nu te voorspellen valt.

`race_to_predict` bepaalt met de kalender van het lopende jaar (UTC) welke race
`f1 predict --next` en de geplande workflow nu moeten voorspellen; `next_race` kiest de eerste
race die nog niet gestart is. De afwegingen staan in `docs/automation.md`.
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
    """De eerste race uit de kalender die op `now` nog niet gestart is; anders `None`."""
    if now.tzinfo is None:
        raise ValueError("now moet een tijdzone hebben (UTC)")
    upcoming = schedule.loc[schedule["race_start"] > pd.Timestamp(now)]
    if upcoming.empty:
        return None
    return upcoming.sort_values("race_start", kind="stable").iloc[0].to_dict()


def race_to_predict(
    now: datetime | None = None, client: JolpicaClient | None = None
) -> tuple[int, int] | None:
    """Seizoen en ronde van de volgende race, of `None` als er nu niets te voorspellen is.

    Gebruikt de kalender van het lopende jaar (UTC). Niets te doen: er is geen komende race
    meer (of de kalender is nog niet gepubliceerd), of de kwalificatie van de volgende race
    is nog niet begonnen. Vóór die kwalificatie hoeft de vorige race nog niet in de data te
    staan, dus wordt er zelfs niet geprobeerd. Of de kwalificatie-uitslag er al is, blijkt
    pas bij `predict_race`.
    """
    now = now or datetime.now(UTC)
    race = next_race(fetch_schedule(now.year, client), now)
    if race is None:
        log.info("Geen komende race in de kalender van %d; niets te voorspellen", now.year)
        return None
    season, round_number = int(race["season"]), int(race["round"])
    qualifying_start = race["qualifying_start"]
    if not pd.isna(qualifying_start) and pd.Timestamp(now) < qualifying_start:
        log.info(
            "Volgende race: %s (%d ronde %d); de kwalificatie begint pas op %s, "
            "niets te voorspellen",
            race["race_name"],
            season,
            round_number,
            qualifying_start.isoformat(),
        )
        return None
    log.info("Volgende race: %s (%d ronde %d)", race["race_name"], season, round_number)
    return season, round_number
