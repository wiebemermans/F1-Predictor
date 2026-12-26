# Data schema: `data/raw/results_{season}.parquet`

One row per driver per race. Key: (`season`, `round`, `driver_id`).

| Column | Type | Source | Meaning |
|---|---|---|---|
| season | int | results | Season |
| round | int | results | Round number in the season |
| race_name | str | results | Name of the GP |
| circuit_id | str | results | Circuit ID (for circuit history) |
| date | datetime | results | Race date |
| driver_id | str | results | Stable driver ID |
| driver_code | str | results | Three-letter driver code (may be missing) |
| constructor_id | str | results | Team ID |
| grid | int | results | Actual starting position; 0 = pit-lane start |
| quali_position | Int64 (nullable) | qualifying | Position in qualifying; empty if the driver has no qualifying result |
| q1_seconds | float | qualifying | Best lap in Q1 in seconds; empty if the driver set no time or did not take part |
| q2_seconds | float | qualifying | Best lap in Q2 in seconds; empty if the driver did not reach Q2 or set no time |
| q3_seconds | float | qualifying | Best lap in Q3 in seconds; empty if the driver did not reach Q3 or set no time |
| finish_position | int | results | Final classification, also for retirements |
| position_text | str | results | Number = classified; letter = R/D/E/W/F/N (retired, disqualified, ...) |
| status | str | results | Reason for finish/retirement ("Finished", "+1 Lap", "Engine", ...) |
| points | float | results | Points from the race |
| laps | int | results | Laps completed |
| sprint_points | float | sprint | Sprint points (0.0 if there was no sprint) |

## Pre-race columns versus outcomes

Known before the race (may be used as features): `grid`, `quali_position`, `q1_seconds`,
`q2_seconds`, `q3_seconds`, `circuit_id`, `date`, `constructor_id`. Outcomes (labels only):
`finish_position`, `position_text`, `status`, `points`, `laps`, `sprint_points`. `grid` can include
penalties that become known only after qualifying, so the features do not use it. The rule behind
this is in [features.md](features.md#golden-rule).

Raw data is kept unchanged, including pit-lane starts (grid = 0), disqualifications and
non-starters; feature engineering handles them ([features.md](features.md)). The derived table is
`data/processed/features.parquet` (`uv run f1 features`).

## From API response to table

Jolpica returns each request as a `MRData` block with `limit`, `offset` and `total`, and inside it
`RaceTable.Races`: one block per race with `season`, `round`, `raceName`, `Circuit`, `date` and
`time`, plus the rows in `Results`, `QualifyingResults` or `SprintResults`, depending on the path. A
result row has, among others, `position`, `positionText`, `points`, `grid`, `laps`, `status`, `Driver`
and `Constructor`. A qualifying row has `position`, `Driver`, `Constructor` and the times `Q1`, `Q2`
and `Q3`.

- **Everything is text.** Numbers also arrive as strings (`"position": "1"`, `"points": "25"`,
  `"grid": "0"`, and even `limit`, `offset` and `total`). `parse.py` converts them to `int` and
  `float`; `position_text` and `status` remain text.
- **Qualifying times.** The API delivers `Q1`, `Q2` and `Q3` as text (for example `"1:31.295"`).
  `parse.py` converts them to seconds (`91.295`) in `q1_seconds`, `q2_seconds` and `q3_seconds`. A
  session the driver did not reach is missing from the API row, and a session without a time has
  an empty string; both become empty (NaN). Any other text stops the fetch with an error.
  - In 2014–2026, 81 rows have no time at all in a race where others do (`quali_position` is then
    the back of the field, or empty).
  - One race has no times for anyone: 2025 round 6. Times can also arrive late: those of 2026
    round 22 were missing at first, but were there on 25 December 2026.
  - In 2015 round 16 Q3 was not run, so nobody has a Q3 time there.
- **Pagination.** `limit` counts rows, not races (see Fetching).

## Fetching

Race data comes from the Ergast-compatible Jolpica-F1 API (`data/jolpica.py`, `data/fetch.py`):
results, qualifying and sprint results per season, merged on (`season`, `round`, `driver_id`). With
no qualifying data `quali_position` stays empty; missing sprint points become `0.0`. A season
table is written to a temporary file and atomically renamed to `data/raw/results_{season}.parquet`.

- **Client.** Requests are paginated (at most 100 rows per page), cached in `data/cache/` (expires
  after one hour), with a timeout of 30 seconds and a pause of 0.3 s after live requests. HTTP 429
  and 5xx get at most five attempts. A full fetch takes about 140 requests and can take minutes
  because of the rate limit.
- **Pagination counts rows.** `limit=100` is 100 result rows, so 5 races of 20 drivers, and a race
  can be split across two pages. The client returns the race blocks per page and the parsing reads
  per block, so no rows are lost.
- **Range.** `uv run f1 fetch [--start Y] [--end Y] [--force]`; without options the range is
  `data.start_season` (2014) to `data.end_season` (`null` = the current calendar year). A file of
  a closed season is skipped, the running season is fetched again, `--force` also refetches
  closed seasons.
- **Missing qualifying times.** A file of a closed season without `q1_seconds`/`q2_seconds`/
  `q3_seconds` (stored since 2026-12-08) is fetched again, so older data (also in the automation
  cache) repairs itself with a plain `f1 fetch`.
- **Errors.** An error in one season is logged and the other seasons still run; if any season
  fails, the CLI exits with code 1. A running year without a race result yet is skipped with a
  warning (not an error); a closed season without results is an error.
- **Upcoming race.** `f1 predict` fetches the qualifying of that one race (and `--next` the
  calendar) without cache, so an empty response from before qualifying does not stay for an hour
  ([usage.md](usage.md#how-f1-predict-works), [automation.md](automation.md#how-f1-predict---next-decides)).
