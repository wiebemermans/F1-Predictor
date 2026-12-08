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
| quali_position | Int64 (nullable) | qualifying | Position in qualifying; empty if there is no qualifying time |
| q1_seconds | float | qualifying | Best lap in Q1 in seconds; empty if the driver set no time or did not take part |
| q2_seconds | float | qualifying | Best lap in Q2 in seconds; empty if the driver did not reach Q2 or set no time |
| q3_seconds | float | qualifying | Best lap in Q3 in seconds; empty if the driver did not reach Q3 or set no time |
| finish_position | int | results | Final classification, also for retirements |
| position_text | str | results | Number = classified; letter = R/D/E/W/F/N (retired, disqualified, ...) |
| status | str | results | Reason for finish/retirement ("Finished", "+1 Lap", "Engine", ...) |
| points | float | results | Points from the race |
| laps | int | results | Laps completed |
| sprint_points | float | sprint | Sprint points (0.0 if there was no sprint) |

## Known before the race (may be used as features)
`grid`, `quali_position`, `q1_seconds`, `q2_seconds`, `q3_seconds`, `circuit_id`, `date`,
`constructor_id`

## Outcomes (never a feature for the same race)
`finish_position`, `position_text`, `status`, `points`, `laps`, `sprint_points`

## Deliberately not resolved in the raw data
Pit-lane starts (grid = 0), disqualifications, non-starters: we keep them unchanged.
They are handled in feature engineering; see [features.md](./features.md). The derived feature table
is in `data/processed/features.parquet` (`uv run f1 features`).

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
  - About one driver per race has no time at all (`quali_position` is then the back of the
    field).
  - Two races have no times for anyone: 2025 round 6 and 2026 round 22.
  - In 2015 round 16 Q3 was not run, so nobody has a Q3 time there.
- **Pagination.** `limit` counts rows, not races; see [data_pipeline.md](./data_pipeline.md).
