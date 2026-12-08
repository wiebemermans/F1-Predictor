import math
from datetime import date
from types import SimpleNamespace

import pandas as pd
import pytest
import requests
import requests_cache

from f1_predictor.data import fetch as fetch_module
from f1_predictor.data import jolpica as jolpica_module
from f1_predictor.data.fetch import build_season_table, fetch_schedule, fetch_seasons
from f1_predictor.data.jolpica import (
    BASE_URL,
    MAX_RETRIES,
    PAGE_LIMIT,
    PAUSE_SECONDS,
    JolpicaClient,
    JolpicaError,
)
from f1_predictor.data.load import load_all_results
from f1_predictor.data.parse import (
    QUALI_TIME_COLUMNS,
    flatten_qualifying,
    flatten_results,
    flatten_schedule,
    lap_seconds,
)


def _race(round_: str, results: list[dict]) -> dict:
    return {
        "season": "2023",
        "round": round_,
        "raceName": "Test Grand Prix",
        "Circuit": {"circuitId": "testring"},
        "date": "2023-03-05",
        "Results": results,
    }


def _result(driver: str, position: str, grid: str, position_text: str, status: str) -> dict:
    return {
        "position": position,
        "positionText": position_text,
        "points": "25" if position == "1" else "0",
        "grid": grid,
        "laps": "57",
        "status": status,
        "Driver": {"driverId": driver, "code": driver[:3].upper()},
        "Constructor": {"constructorId": "team_x"},
    }


RESULTS = [
    _result("driver_a", "1", "1", "1", "Finished"),
    _result("driver_b", "2", "0", "R", "Engine"),  # pit-lane start + retired
]


class FakeClient(JolpicaClient):
    """Client without network: returns predetermined races per endpoint."""

    def __init__(self, data: dict[str, list[dict]], fail_on: str | None = None) -> None:
        self._data = data
        self._fail_on = fail_on

    def races(self, path: str):
        if self._fail_on and path.startswith(self._fail_on):
            raise JolpicaError("boom")
        return iter(self._data.get(path.split("/")[-1], []))


class PagedClient(JolpicaClient):
    """Returns predetermined pages based on the offset."""

    def __init__(self, pages: list[dict]) -> None:
        self.pages = pages

    def get(self, path: str, **params):
        return self.pages[params["offset"] // PAGE_LIMIT]


def test_flatten_results_types_and_special_cases():
    rows = flatten_results(_race("1", RESULTS))
    assert len(rows) == 2
    assert rows[0]["season"] == 2023 and isinstance(rows[0]["points"], float)
    assert rows[1]["grid"] == 0 and rows[1]["position_text"] == "R"


def test_flatten_results_without_results_key():
    race = _race("1", RESULTS)
    del race["Results"]
    assert flatten_results(race) == []


@pytest.mark.parametrize(
    ("text", "expected"),
    [("1:31.295", 91.295), ("59.123", 59.123), ("2:00.000", 120.0), (" 1:05.5 ", 65.5)],
)
def test_lap_seconds_converts_lap_times(text, expected):
    assert lap_seconds(text) == expected


@pytest.mark.parametrize("text", [None, "", "  "])
def test_lap_seconds_without_time_is_nan(text):
    assert math.isnan(lap_seconds(text))


@pytest.mark.parametrize("text", ["DNF", "1:31:295", "1.31.295", "-1:31.295"])
def test_lap_seconds_rejects_unknown_text(text):
    with pytest.raises(ValueError, match="Unknown lap time"):
        lap_seconds(text)


def test_flatten_qualifying_reads_the_times_of_the_sessions_reached():
    race = {
        "season": "2023",
        "round": "1",
        "QualifyingResults": [
            {
                "position": "1",
                "Driver": {"driverId": "pole"},
                "Q1": "1:31.500",
                "Q2": "1:30.900",
                "Q3": "1:30.295",
            },
            # Out in Q1: the API leaves out Q2 and Q3.
            {"position": "16", "Driver": {"driverId": "slow"}, "Q1": "1:32.000"},
            # No time set: an empty string.
            {"position": "20", "Driver": {"driverId": "none"}, "Q1": ""},
        ],
    }

    pole, slow, none = flatten_qualifying(race)

    assert (pole["q1_seconds"], pole["q2_seconds"], pole["q3_seconds"]) == (91.5, 90.9, 90.295)
    assert slow["q1_seconds"] == 92.0
    assert math.isnan(slow["q2_seconds"]) and math.isnan(slow["q3_seconds"])
    assert all(math.isnan(none[column]) for column in QUALI_TIME_COLUMNS)


def test_races_follows_pagination_and_keeps_split_race():
    part1, part2 = _race("1", RESULTS[:1]), _race("1", RESULTS[1:])
    pages = [
        {"total": "150", "RaceTable": {"Races": [part1]}},
        {"total": "150", "RaceTable": {"Races": [part2]}},
    ]
    races = list(PagedClient(pages).races("2023/results"))
    assert len(races) == 2  # the same race, across two pages
    assert sum(len(flatten_results(r)) for r in races) == 2  # no rows lost


# --- Requests, retries and cache of the client ---

MRDATA = {"total": "0", "RaceTable": {"Races": []}}


class FakeResponse:
    def __init__(self, status_code: int, headers: dict | None = None, from_cache: bool = False):
        self.status_code = status_code
        self.headers = headers or {}
        self.from_cache = from_cache

    def json(self) -> dict:
        return {"MRData": MRDATA}

    def raise_for_status(self) -> None:
        raise requests.HTTPError(f"HTTP {self.status_code}")


class ScriptedSession:
    """Session without network: returns the responses in order and remembers the requests."""

    def __init__(self, responses: list[FakeResponse]) -> None:
        self.responses = list(responses)
        self.calls: list[tuple[str, dict]] = []

    def get(self, url: str, params: dict, timeout: float) -> FakeResponse:
        self.calls.append((url, params))
        return self.responses.pop(0)


def _scripted_client(responses: list[FakeResponse]) -> JolpicaClient:
    client = JolpicaClient()
    client.session = ScriptedSession(responses)
    return client


@pytest.fixture
def waits(monkeypatch) -> list[float]:
    """Replace `time.sleep` in the client: the test does not really wait, but sees every pause."""
    recorded: list[float] = []
    monkeypatch.setattr(jolpica_module, "time", SimpleNamespace(sleep=recorded.append))
    return recorded


def test_get_returns_mrdata_and_pauses_only_after_network_calls(waits):
    client = _scripted_client([FakeResponse(200), FakeResponse(200, from_cache=True)])

    assert client.get("/2023/results/", limit=100, offset=0) == MRDATA
    assert client.get("2023/results") == MRDATA

    assert client.session.calls[0] == (f"{BASE_URL}/2023/results/", {"limit": 100, "offset": 0})
    assert waits == [PAUSE_SECONDS]  # no pause after a response from the cache


@pytest.mark.parametrize(
    ("status", "headers", "expected_wait"),
    [
        (429, {"Retry-After": "3"}, 3),
        (429, {"Retry-After": "later"}, 2),  # unreadable header: exponential wait time
        (503, {}, 2),
    ],
)
def test_get_retries_rate_limits_and_server_errors(waits, status, headers, expected_wait):
    client = _scripted_client([FakeResponse(status, headers), FakeResponse(200)])

    assert client.get("2023/results") == MRDATA
    assert waits == [expected_wait, PAUSE_SECONDS]


def test_get_backs_off_exponentially_and_gives_up(waits):
    client = _scripted_client([FakeResponse(500)] * MAX_RETRIES)

    with pytest.raises(JolpicaError, match=f"{MAX_RETRIES} attempts"):
        client.get("2023/results")

    assert waits == [2**attempt for attempt in range(1, MAX_RETRIES + 1)]


def test_get_fails_immediately_on_other_client_errors(waits):
    client = _scripted_client([FakeResponse(404), FakeResponse(200)])

    with pytest.raises(requests.HTTPError, match="404"):
        client.get("2023/unknown")

    assert len(client.session.calls) == 1
    assert waits == []


def test_client_with_cache_path_uses_a_sqlite_cache(tmp_path):
    client = JolpicaClient(tmp_path / "cache" / "jolpica")
    try:
        assert isinstance(client.session, requests_cache.CachedSession)
        assert (tmp_path / "cache").is_dir()
    finally:
        client.session.close()
    assert not isinstance(JolpicaClient().session, requests_cache.CachedSession)


def _fake_data() -> dict[str, list[dict]]:
    quali = {
        "season": "2023",
        "round": "1",
        "QualifyingResults": [
            {"position": "1", "Driver": {"driverId": "driver_a"}, "Q1": "1:31.0", "Q2": "1:30.5"}
        ],
    }
    return {"results": [_race("1", RESULTS)], "qualifying": [quali], "sprint": []}


def test_build_season_table_merges_and_handles_missing():
    df = build_season_table(2023, FakeClient(_fake_data()))
    assert len(df) == 2
    assert df.loc[df.driver_id == "driver_a", "quali_position"].iloc[0] == 1
    assert df.loc[df.driver_id == "driver_b", "quali_position"].isna().all()
    assert (df["sprint_points"] == 0.0).all()
    assert str(df["quali_position"].dtype) == "Int64"
    driver_a = df.loc[df.driver_id == "driver_a"].iloc[0]
    assert (driver_a["q1_seconds"], driver_a["q2_seconds"]) == (91.0, 90.5)
    assert math.isnan(driver_a["q3_seconds"])
    assert df.loc[df.driver_id == "driver_b", list(QUALI_TIME_COLUMNS)].isna().all().all()
    assert (df[list(QUALI_TIME_COLUMNS)].dtypes == "float64").all()


def test_build_season_table_without_qualifying_has_empty_times():
    data = {**_fake_data(), "qualifying": []}

    df = build_season_table(2023, FakeClient(data))

    assert df["quali_position"].isna().all()
    assert df[list(QUALI_TIME_COLUMNS)].isna().all().all()
    assert (df[list(QUALI_TIME_COLUMNS)].dtypes == "float64").all()


def test_fetch_seasons_fetches_old_files_without_times_again(tmp_path, monkeypatch):
    # Season files from before the qualifying times were stored repair themselves with a
    # normal fetch; files that already have the times are left alone.
    monkeypatch.setattr(fetch_module, "RAW_DIR", tmp_path)
    old, current = date.today().year - 2, date.today().year - 1
    old_file = tmp_path / f"results_{old}.parquet"
    pd.DataFrame({"season": [old], "quali_position": [1]}).to_parquet(old_file, index=False)
    up_to_date = pd.DataFrame({"season": [current], **{c: [90.0] for c in QUALI_TIME_COLUMNS}})
    up_to_date.to_parquet(tmp_path / f"results_{current}.parquet", index=False)

    # The client fails for the up-to-date season: a fetch of it would show up as failed.
    failed = fetch_seasons(old, current, client=FakeClient(_fake_data(), fail_on=str(current)))

    assert failed == []
    assert set(QUALI_TIME_COLUMNS).issubset(pd.read_parquet(old_file).columns)
    assert len(pd.read_parquet(tmp_path / f"results_{current}.parquet")) == 1


def test_fetch_seasons_skips_current_season_without_results(tmp_path, monkeypatch):
    # Before the first race of the year the current season has no results yet.
    monkeypatch.setattr(fetch_module, "RAW_DIR", tmp_path)
    this_year = date.today().year
    client = FakeClient({})

    assert fetch_seasons(this_year, this_year, client=client) == []
    # A past season without results remains an error.
    assert fetch_seasons(this_year - 1, this_year - 1, client=client) == [this_year - 1]
    assert not list(tmp_path.iterdir())


def test_fetch_seasons_continues_after_failure(tmp_path, monkeypatch):
    monkeypatch.setattr(fetch_module, "RAW_DIR", tmp_path)
    client = FakeClient(_fake_data(), fail_on="2022")
    failed = fetch_seasons(2022, 2023, client=client)
    assert failed == [2022]
    assert not (tmp_path / "results_2022.parquet").exists()
    saved = pd.read_parquet(tmp_path / "results_2023.parquet")
    assert len(saved) == 2


# --- Loading the season files ---


def test_load_all_results_sorts_on_season_round_and_finish_position(tmp_path):
    for season in (2024, 2023):  # deliberately written in reverse order
        pd.DataFrame(
            {
                "season": season,
                "round": [2, 1, 1, 2],
                "driver_id": ["b", "b", "a", "a"],
                "finish_position": [2, 2, 1, 1],
            }
        ).to_parquet(tmp_path / f"results_{season}.parquet", index=False)
    # Only `results_*.parquet` counts, no other file in the folder.
    pd.DataFrame({"x": [1]}).to_parquet(tmp_path / "features.parquet", index=False)

    loaded = load_all_results(tmp_path)

    order = list(zip(loaded["season"], loaded["round"], loaded["driver_id"], strict=True))
    assert order == [
        (season, round_, driver)
        for season in (2023, 2024)
        for round_ in (1, 2)
        for driver in ("a", "b")
    ]
    assert loaded.index.tolist() == list(range(8))
    assert "x" not in loaded.columns


def test_load_all_results_without_files_names_the_folder(tmp_path):
    with pytest.raises(FileNotFoundError) as error:
        load_all_results(tmp_path)

    assert "No results_*.parquet files found" in str(error.value)
    assert str(tmp_path) in str(error.value)


# --- Race calendar ---


def _calendar_race(round_: str, date_: str, time: str | None, qualifying: dict | None) -> dict:
    race = {
        "season": "2026",
        "round": round_,
        "raceName": f"Race {round_}",
        "Circuit": {"circuitId": f"circuit_{round_}"},
        "date": date_,
    }
    if time is not None:
        race["time"] = time
    if qualifying is not None:
        race["Qualifying"] = qualifying
    return race


def test_flatten_schedule_builds_utc_start_times():
    race = _calendar_race(
        "22", "2026-11-29", "16:00:00Z", {"date": "2026-11-28", "time": "18:00:00Z"}
    )

    assert flatten_schedule(race) == {
        "season": 2026,
        "round": 22,
        "race_name": "Race 22",
        "circuit_id": "circuit_22",
        "date": "2026-11-29",
        "race_start": "2026-11-29T16:00:00+00:00",
        "qualifying_start": "2026-11-28T18:00:00+00:00",
    }


def test_flatten_schedule_without_times_or_qualifying():
    # Without a race time midnight UTC counts: better to count as started too early than
    # to predict after the start.
    without_time = flatten_schedule(_calendar_race("1", "2026-03-08", None, {"date": "2026-03-07"}))
    without_qualifying = flatten_schedule(_calendar_race("2", "2026-03-15", "07:00:00Z", None))

    assert without_time["race_start"] == "2026-03-08T00:00:00+00:00"
    assert without_time["qualifying_start"] == "2026-03-07T00:00:00+00:00"
    assert without_qualifying["qualifying_start"] is None


class CalendarClient(JolpicaClient):
    """Client without network that returns the calendar and remembers the requested paths."""

    def __init__(self, races: list[dict]) -> None:
        self._races = races
        self.paths: list[str] = []

    def races(self, path: str):
        self.paths.append(path)
        return iter(self._races)


def test_fetch_schedule_returns_the_season_calendar_in_utc():
    client = CalendarClient(
        [
            _calendar_race("2", "2026-03-15", "07:00:00Z", None),
            _calendar_race(
                "1", "2026-03-08", "04:00:00Z", {"date": "2026-03-07", "time": "05:00:00Z"}
            ),
        ]
    )

    schedule = fetch_schedule(2026, client)

    assert client.paths == ["2026"]
    assert schedule["round"].tolist() == [1, 2]
    assert schedule.loc[0, "race_start"] == pd.Timestamp("2026-03-08 04:00", tz="UTC")
    assert schedule.loc[0, "qualifying_start"] == pd.Timestamp("2026-03-07 05:00", tz="UTC")
    assert pd.isna(schedule.loc[1, "qualifying_start"])


def test_fetch_schedule_of_an_unpublished_season_is_empty_and_uncached(monkeypatch):
    created = []

    class RecordingClient(CalendarClient):
        def __init__(self, *args) -> None:
            created.append(args)
            super().__init__([])

    monkeypatch.setattr(fetch_module, "JolpicaClient", RecordingClient)

    schedule = fetch_schedule(2027)

    # Without a cache path: an outdated calendar must not come back from the cache.
    assert created == [()]
    assert schedule.empty
    assert str(schedule["race_start"].dt.tz) == "UTC"
