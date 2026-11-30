import logging
from datetime import UTC, datetime

import pandas as pd
import pytest

from f1_predictor.data.calendar import next_race, race_to_predict
from f1_predictor.data.jolpica import JolpicaClient


class ScheduleClient(JolpicaClient):
    """Client without network that returns a fixed calendar and remembers the paths."""

    def __init__(self, races: list[dict]) -> None:
        self._races = races
        self.paths: list[str] = []

    def races(self, path: str):
        self.paths.append(path)
        return iter(self._races)


# --- Next race according to the calendar ---


def _schedule() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "season": [2026, 2026],
            "round": [22, 23],
            "race_name": ["Qatar Grand Prix", "Abu Dhabi Grand Prix"],
            "race_start": pd.to_datetime(["2026-11-29 16:00", "2026-12-06 13:00"], utc=True),
            "qualifying_start": pd.to_datetime(["2026-11-28 18:00", "2026-12-05 14:00"], utc=True),
        }
    )


def _utc(text: str) -> datetime:
    return datetime.fromisoformat(text).replace(tzinfo=UTC)


@pytest.mark.parametrize(
    ("now", "expected_round"),
    [
        ("2026-11-25 12:00", 22),  # before qualifying
        ("2026-11-28 20:00", 22),  # between qualifying and race
        ("2026-11-29 16:00", 23),  # exactly at the start time the race counts as started
        ("2026-12-06 13:00", None),  # after the start of the last race
    ],
)
def test_next_race_is_the_first_race_that_has_not_started(now, expected_round):
    race = next_race(_schedule(), _utc(now))

    assert (None if race is None else race["round"]) == expected_round


def test_next_race_needs_a_timezone_and_handles_an_empty_calendar():
    with pytest.raises(ValueError, match="time zone"):
        next_race(_schedule(), datetime(2026, 11, 25))
    assert next_race(_schedule().iloc[0:0], _utc("2026-11-25 12:00")) is None


def _calendar_race(round_: int, race_start: str, qualifying_start: str) -> dict:
    race_day, race_time = race_start.split(" ")
    quali_day, quali_time = qualifying_start.split(" ")
    return {
        "season": "2026",
        "round": str(round_),
        "raceName": f"Race {round_}",
        "Circuit": {"circuitId": f"circuit_{round_}"},
        "date": race_day,
        "time": f"{race_time}:00Z",
        "Qualifying": {"date": quali_day, "time": f"{quali_time}:00Z"},
    }


CALENDAR = [
    _calendar_race(22, "2026-11-29 16:00", "2026-11-28 18:00"),
    _calendar_race(23, "2026-12-06 13:00", "2026-12-05 14:00"),
]


@pytest.mark.parametrize(
    ("now", "expected", "message"),
    [
        ("2026-11-25 12:00", None, "qualifying only starts at 2026-11-28T18:00:00+00:00"),
        ("2026-11-28 18:00", (2026, 22), "Next race: Race 22 (2026 round 22)"),
        ("2026-11-29 20:00", None, "qualifying only starts at 2026-12-05"),
        ("2026-12-07 08:00", None, "No upcoming race in the 2026 calendar"),
    ],
)
def test_race_to_predict_waits_until_qualifying_has_started(now, expected, message, caplog):
    caplog.set_level(logging.INFO)
    client = ScheduleClient(CALENDAR)

    assert race_to_predict(_utc(now), client) == expected
    assert client.paths == ["2026"]
    assert message in caplog.text
