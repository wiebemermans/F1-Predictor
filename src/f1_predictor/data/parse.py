"""Convert race blocks from the API into flat rows."""

from __future__ import annotations

from typing import Any

Race = dict[str, Any]


def _race_info(race: Race) -> dict[str, Any]:
    return {
        "season": int(race["season"]),
        "round": int(race["round"]),
        "race_name": race["raceName"],
        "circuit_id": race["Circuit"]["circuitId"],
        "date": race["date"],
    }


def flatten_results(race: Race) -> list[dict[str, Any]]:
    info = _race_info(race)
    return [
        {
            **info,
            "driver_id": r["Driver"]["driverId"],
            "driver_code": r["Driver"].get("code"),
            "constructor_id": r["Constructor"]["constructorId"],
            "grid": int(r["grid"]),
            "finish_position": int(r["position"]),
            "position_text": r["positionText"],
            "status": r["status"],
            "points": float(r["points"]),
            "laps": int(r["laps"]),
        }
        for r in race.get("Results", [])
    ]


def flatten_qualifying(race: Race) -> list[dict[str, Any]]:
    return [
        {
            "season": int(race["season"]),
            "round": int(race["round"]),
            "driver_id": r["Driver"]["driverId"],
            "quali_position": int(r["position"]),
        }
        for r in race.get("QualifyingResults", [])
    ]


def flatten_sprint(race: Race) -> list[dict[str, Any]]:
    return [
        {
            "season": int(race["season"]),
            "round": int(race["round"]),
            "driver_id": r["Driver"]["driverId"],
            "sprint_points": float(r["points"]),
        }
        for r in race.get("SprintResults", [])
    ]


def _session_start(day: str, time: str | None) -> str:
    """Start of a session as ISO text in UTC; without a time, midnight UTC of that day."""
    clock = (time or "00:00:00Z").removesuffix("Z")
    return f"{day}T{clock}+00:00"


def flatten_schedule(race: Race) -> dict[str, Any]:
    """One row of the race calendar: race info plus the start of race and qualifying (UTC).

    Without a race time, midnight UTC of the race day counts: a race then counts as started
    earlier, so that no prediction is ever made after the start. Without a qualifying block
    `qualifying_start` is empty.
    """
    qualifying = race.get("Qualifying")
    return {
        **_race_info(race),
        "race_start": _session_start(race["date"], race.get("time")),
        "qualifying_start": (
            None
            if qualifying is None
            else _session_start(qualifying["date"], qualifying.get("time"))
        ),
    }


def flatten_race_entry(race: Race) -> list[dict[str, Any]]:
    """Entry list of a race from the qualifying block, with race info and team.

    Usable for a race that has not been run yet: after qualifying the driver, team
    and qualifying position are already fixed, the result is not.
    """
    info = _race_info(race)
    return [
        {
            **info,
            "driver_id": r["Driver"]["driverId"],
            "driver_code": r["Driver"].get("code"),
            "constructor_id": r["Constructor"]["constructorId"],
            "quali_position": int(r["position"]),
        }
        for r in race.get("QualifyingResults", [])
    ]
