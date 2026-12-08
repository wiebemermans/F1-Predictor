# Data pipeline

## Source and fetching

Race data comes from the Ergast-compatible Jolpica-F1 API. The client fetches results, qualifying
and sprint results per season. Requests are paginated (at most 100 rows per page), cached in
`data/cache/` and run with a timeout of 30 seconds. Successful live requests get a pause; HTTP 429
and 5xx responses get at most five attempts. By default the cache expires after one hour.

Pagination counts rows, not races: `limit=100` gives 100 result rows, so with 20 drivers that is 5
races (without `limit` the API returns 30 rows). A season with 440 rows therefore takes five pages,
and a race can be split across two pages. The client returns the race blocks per page and the
parsing reads per block, so no rows are lost. What a response looks like is described in
[data_schema.md](./data_schema.md#from-api-response-to-table).

Fetch data with:

```powershell
uv run f1 fetch
uv run f1 fetch --start 2014 --end 2026   # explicit range
```

Without options, `--start` and `--end` come from `data.start_season` (2014) and `data.end_season` in
`config/config.yaml`; `end_season: null` means the current calendar year. An existing file of a
closed season is skipped. The running season is fetched again; `--force` also fetches closed seasons
again.

A file of a closed season without the qualifying times (`q1_seconds`, `q2_seconds`, `q3_seconds`,
stored since 2026-12-08) is fetched again as well. Older data, also in the cache of the automation,
therefore repairs itself with a plain `uv run f1 fetch`. Fetching all seasons takes about 140
requests; Jolpica's rate limit then makes the client wait now and then (HTTP 429 with
`Retry-After`), so a full fetch can take several minutes. An error in one season is logged, after which the other seasons are still processed. If one
or more seasons fail, the CLI ends with exit code 1. If the running year has no race result yet
(before the first race), that season is skipped with a warning; that does not count as an error. A
closed season without results does remain an error.

## Participants of an upcoming race

The season files only contain races with a result. For a race that has yet to take place,
`f1 predict` fetches the qualifying result of that one race after qualifying
(`/{season}/{round}/qualifying`). From that come the participants, their team, `driver_code`,
`quali_position` and the qualifying times, plus the race name, circuit and date. This request deliberately bypasses the
cache: an empty response from before qualifying would otherwise remain for up to an hour. The season
files in `data/raw/` are not changed by this. See [usage.md](usage.md).

## Race calendar

`f1 predict --next` fetches the calendar of the running year (`/{season}/`, also without cache: a
rescheduled or cancelled race must count immediately). For each race this gives the season, round,
race name, circuit, race date, and the start of the race and qualifying in UTC (`date`/`time` of the
race and of the `Qualifying` block). If the race time is missing, midnight UTC of the race day
counts; that way a race counts as started sooner and a prediction is never made after the start.
Without a `Qualifying` block the qualifying start is empty. Sprint sessions are not used. A season
whose calendar is not yet published gives an empty calendar. The calendar is not stored. How the
next race is chosen is described in [automation.md](automation.md#how-f1-predict---next-decides).

## Structure and storage

For each season, the results, qualifying and sprint data are merged on (`season`, `round`,
`driver_id`). If there is no qualifying data, `quali_position` stays empty; missing sprint points
become `0.0`. A season table is first written to a temporary file and then atomically renamed to
`data/raw/results_{season}.parquet`.

The columns and their meaning are described in [data_schema.md](./data_schema.md). Raw data is
deliberately not adjusted to hide, for example, pit-lane starts, non-starters or disqualifications.
For all derived interpretations, use the source table and the documented rules of the analysis in
question.

## Feature table

From the season files, `f1 features` builds one feature table for all races:

```powershell
uv run f1 features
```

The table is written atomically to `data/processed/features.parquet` and contains the raw columns
unchanged, plus `race_index` and the feature columns. Without files in `data/raw/` the command ends
with exit code 1. Feature definitions, configuration and leakage tests are described in
[features.md](./features.md).
