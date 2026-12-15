# Automation with GitHub Actions

Two scheduled workflows let the project run itself: after qualifying `predict.yml` predicts the race
and puts the top 3 in the README; after the race weekend `post-race.yml` fetches the result, updates
the backtests and the Elo ratings, scores the pre-race prediction and adds the position score and
the result of the top 3 to the README. All computation happens in GitHub Actions; the result is
JSON and CSV files in `output/` on `main` that a website or your own server only needs to read
([usage.md](usage.md#json-format-contract-for-a-website)).

## Overview

| Workflow | When | What | Commits to `main` |
|---|---|---|---|
| [`predict.yml`](../.github/workflows/predict.yml) | every 90 minutes Friday to Sunday (:17 and :47 UTC); manually; on a PR that changes it | `f1 fetch`, `f1 predict --next`, `f1 readme` | prediction JSONs and `latest.json`, the README top 3 |
| [`post-race.yml`](../.github/workflows/post-race.yml) | Monday and Tuesday every 3 hours (:41 UTC); manually; on a PR that changes it | `f1 fetch`, the three backtest suites, `f1 elo`, `f1 evaluate`, `f1 readme` | backtest, odds and model-comparison files, `elo_ratings.json`, `prediction_history.json`, the README blocks |
| [`tune.yml`](../.github/workflows/tune.yml) | only manually, on a branch you choose | `f1 fetch`, `f1 tune` ([below](#tuning-on-linux-tuneyml)) | never; the four tuning CSVs go to the branch it ran on |
| [`ci.yml`](../.github/workflows/ci.yml) | every push to `main` and every PR | lint and tests ([testing.md](testing.md#ci)) | never |

The files and their formats are in [usage.md](usage.md#output-files). If nothing new arrives, no
file changes and no commit follows: many runs, few commits (normally one per race weekend for each
workflow).

## Schedule

The prediction can only be made after qualifying and must be ready before the race starts. That
window shifts per circuit (qualifying ends from Saturday 04:00 UTC to 21:00 UTC; some races start on
Sunday around 05:00 UTC), so a single fixed cron would miss races. `predict.yml` therefore runs every
90 minutes from Friday through Sunday (:17 every three hours and :47 in between; cron has no
90-minute interval) and the calendar decides whether there is anything to do. Each window gets
about twelve attempts, deliberately many because GitHub delays or drops scheduled runs
([Points of attention](#points-of-attention)). A run without work takes about half a minute. If the
result is not yet in Jolpica, the next run tries again.

`post-race.yml` runs on Monday and Tuesday every 3 hours (:41 UTC). The first run after the result
has been processed in Jolpica commits the update; the later runs change nothing.

## How `f1 predict --next` decides

1. Fetch the race calendar of the current year (UTC) from Jolpica (`/{season}/`, without cache: a
   rescheduled race must count immediately).
2. The next race is the first race whose start has not yet passed. If there is none (the season is
   over, or the new calendar is not yet published): nothing to do.
3. If qualifying for that race has not started yet: nothing to do. A run on Sunday evening thus does
   not fail if the result of that afternoon's race is not yet in Jolpica.
4. If the qualifying result is not yet in Jolpica: nothing to do; a next run tries again.
5. Otherwise: predict the race with `f1 predict` ([usage.md](usage.md#how-f1-predict-works)).

"Nothing to do" ends with exit code 0 and a line in the log; the run is green. A prediction is never
made after the start of a race. Real errors stay errors (exit code 1, a red run): Jolpica
unreachable, or an earlier round missing from the data.

## What the workflows do

Both workflows start the same way: checkout of the latest state of the branch (`ref: github.ref`,
full history for `git pull --rebase`); `uv sync --locked` with `UV_NO_DEV=1` (no dev tools); restore
`data/raw/` from the cache and `uv run f1 fetch` (normally only the running season is fetched; changed
data goes back into the cache immediately, even if a later step fails).

Then `predict.yml` runs `f1 predict --next` (or `f1 predict --season S --round R` for a manual run
with those inputs) and `f1 readme`, which always follows, even without a prediction.
`post-race.yml` runs `f1 backtest --suite baselines`, `--suite features`, `f1 backtest` (which also
scores the odds), `f1 elo` (the ratings in `output/elo_ratings.json`), `f1 evaluate` and
`f1 readme`. `f1 readme` always updates both README blocks; a block only changes when its source
has changed ([usage.md](usage.md#readme-blocks-f1-readme)).

Finally the commit, only on `main`: `git add output/ README.md`; no change, no commit. Otherwise a
commit by `github-actions[bot]`, a `git pull --rebase` and a push. On another branch or a PR nothing
is committed and the output comes out as a run artifact, so a workflow change can be tested on its
PR. Both workflows share the concurrency group `output-commit`: one commit at a time; a waiting run
is replaced by a newer one, which loses nothing because runs redo each other's work.

## When a commit happens

- **Only on a substantive change.** JSON files are only rewritten when their content changes
  (`generated_at` and the `run` block do not count), so `generated_at` is when this content first
  came into being. The backtest CSVs are deterministic and change only with new or corrected races.
- **The odds add no commits of their own.** They are deterministic
  ([model.md](model.md#odds-monte-carlo)); they change only with new or corrected races, or when
  `model.final` or the `odds` section changes.
- **The pre-race prediction stays.** A prediction with `result_known: false` is never replaced by a
  retrospective one (`result_known: true`), not even by a manual run after the race, so
  `f1 evaluate` scores exactly the prediction that was fixed beforehand. A corrected qualifying
  before the race does produce a new version.
- **The README changes only on a new top 3, a new result or a new score.** The prediction block
  changes with the prediction for a new GP (without `Result` again), or when a corrected qualifying
  changes the top 3. After the race it gets the `Result` column once, in the `post-race.yml` run that
  scores the race (`f1 evaluate` writes the history right before `f1 readme`); the score block
  changes in that same run.
- **Linux and Windows differ for XGBoost.** The workflows, the committed backtests and the tuning
  run on Linux; a local Windows run may deviate slightly ([model.md](model.md#reproducing)).

## Permissions and secrets

No secrets are needed: Jolpica is an open API. The workflows ask only for `contents: write` for the
automatic `GITHUB_TOKEN`. The bot pushes directly to `main` and touches only `output/` and the two
automatic blocks in `README.md`; that is a deliberate choice, and the rule "never push to `main`" from
the LLM instructions applies to agents, not to this bot. A push with `GITHUB_TOKEN` starts no new
workflows (no CI either; the bot changes no code). `tune.yml` has the same permission but refuses
to run on `main`.

`main` has no branch protection; if it gets one, the bot needs an exception.

## Caching

- **Packages.** `setup-uv` stores the uv cache (own key, `cache-suffix: automation`).
- **Raw data.** `data/raw/*.parquet` (about 200 kB) is in the Actions cache with the key
  `jolpica-raw-{year}-{hash of the files}`, saved only if the data has changed. The year is in the
  key because `f1 fetch` does not re-fetch a closed season while its file exists; in January each
  cache starts empty and one full fetch follows, as after GitHub deletes a cache unused for 7 days
  ([data_schema.md](data_schema.md#fetching)). The HTTP cache (`data/cache/`) is not cached.

## Generated files

Formats and the full list are in [usage.md](usage.md#output-files). The bot commits only `output/`
and the two blocks in `README.md` (see the Overview table for what each workflow writes). The
experiment log in [features.md](features.md) and the figures in [model.md](model.md) are snapshots;
the current comparison with the baselines is in `output/model_comparison.json`.

## Running manually

Via the Actions tab → workflow → "Run workflow", or with the GitHub CLI:

```powershell
gh workflow run predict.yml                                # next race, as the schedule does
gh workflow run predict.yml -f season=2026 -f round=22     # one specific race
gh workflow run post-race.yml                              # result, backtests, history, score
gh run rerun <run-id>                                      # rerun a failed run
```

With `season` and `round` the workflow predicts that race; for a race already run it is a
retrospective prediction, which does not replace a pre-race prediction. Before running the same
commands locally, `git pull`: the bot commits to `output/` and `README.md`.

## Tuning on Linux (`tune.yml`)

The manual workflow `tune.yml` ("Tuning") runs `f1 tune` on Linux, so tuning, backtests and
automation share one platform ([model.md](model.md#reproducing)). There is no schedule and no PR
trigger; run it after a change to the features or the tuning grid.

- **Starting it.** Actions tab → "Tuning" → "Run workflow", choosing the branch in "Use workflow
  from"; or with the GitHub CLI. GitHub only offers a workflow that exists on the default branch,
  so `tune.yml` must be on `main` before it can be started on a feature branch.

  ```powershell
  gh workflow run tune.yml --ref <branch>                          # grid, half-life stage, odds stage
  gh workflow run tune.yml --ref <branch> -f half_life_only=true   # half-life stage and odds stage
  gh workflow run tune.yml --ref <branch> -f odds_only=true        # only the odds stage
  gh workflow run tune.yml --ref <branch> -f elo_only=true         # only the Elo stage
  ```

  `half_life_only` and `odds_only` run `f1 tune --half-life-only` / `--odds-only` on the CSVs that
  are already on that branch ([usage.md](usage.md#commands)). `elo_only` runs `f1 tune --elo-only`
  alone and is not part of the full run.
- **What it does.** The usual start (checkout, `uv sync --locked`, data from the cache, `f1 fetch`),
  then `f1 tune --workers "$(nproc)" --threads 1`. The outcome does not depend on those settings
  ([usage.md](usage.md#parallel-tuning-f1-tune)); durations are in
  [model.md](model.md#reproducing). The data cache is only restored, never saved. The job times out
  after 180 minutes; a failed run starts again from zero (no `--resume` checkpoints).
- **What it commits.** Only `output/backtests/model_tuning.csv`, `model_tuning_half_life.csv`,
  `odds_tuning.csv` and `elo_tuning.csv`, as `github-actions[bot]`, to the branch the run was
  started on (after a `git pull --rebase`); nothing if they did not change. The same files are the
  artifact `tuning`, the fallback if the push fails. Run `git pull` on the branch afterwards.
- **Never `main`.** The first step fails on `main` or a tag, and the commit step only runs on a
  feature branch. The concurrency group is `tune-<ref>`, not `output-commit`, so a long run does
  not block the predictions.
- **After the run.** Copying the new choice into `config/config.yaml` stays a human step; the two
  guard tests check it against the CSVs ([model.md](model.md#tuning-result),
  [model.md](model.md#odds-monte-carlo)). The odds stage always tunes the final model of the
  selection rules, so after a re-tune that changes the final model, copy its temperature together
  with the model choice. The Elo stage feeds the feature table of the grid, so after `elo_only`
  copy its four numbers into `features` in the config by hand, before a full run.

## Points of attention

- **Delayed or skipped runs.** GitHub guarantees no start time for scheduled workflows; runs slip or
  are dropped without a trace (3 of about 13 scheduled runs ran on 25 to 28 November 2026). If you
  want the prediction soon after qualifying, start `predict.yml` by hand as soon as the result is
  in Jolpica (`https://api.jolpi.ca/ergast/f1/{season}/{round}/qualifying.json`).
- **Disabled after 60 days.** GitHub disables scheduled workflows in a public repository after 60
  days without a commit; the winter break after the last race (6 December 2026) is longer. Re-enable
  with `gh workflow enable predict.yml` and `gh workflow enable post-race.yml`
  (`gh workflow list --all` shows the status).
- **Silent miss.** If Jolpica processes qualifying only after the race has started, there is no
  prediction and no error: every run ends with "nothing to predict".
- **`git_dirty` in bot output.** `model_comparison.json` from `post-race.yml` reports
  `git_dirty: true`: the backtests write their CSVs first.

## Troubleshooting

| What you see | Cause and solution |
|---|---|
| Red run at "Fetch data" or "Predict" with `Jolpica API not reachable` | Jolpica is unreachable or rate-limiting (the client retries HTTP 429/5xx up to five times, waiting as long as `Retry-After` asks, so a failing run can take about 10 minutes). Nothing is committed. Start the run again (`gh run rerun`) or let the next scheduled run pick it up. |
| `Round(s) [21] of 2026 are missing from the local data` | The result of the previous race is not yet in Jolpica, or the fetch failed. Start the run again later. |
| No prediction after qualifying | Check the log of the last run ("qualifying only starts at": the calendar differs; "is not in Jolpica yet": not yet processed). If no run after qualifying appears, GitHub dropped them: start `predict.yml` by hand. |
| Red run at "Update README (top 3 and score)" or "Score in the README" | The markers of a README block are missing, duplicated or overlapping (for example after a manual edit); the commit step was skipped. Restore the markers and start the workflow again. |
| The score block stays "No scored race yet." after a race | `post-race.yml` has not run since the result appeared in Jolpica, or there was no pre-race prediction for that race. Check its log or start it by hand. |
| The commit step fails at `git pull --rebase` | Someone changed the same files in `output/` at the same time. Start the workflow again. |
| The push fails with 403 | `GITHUB_TOKEN` may not write. Check Settings → Actions → General → Workflow permissions and any branch protection on `main`. |
| No scheduled runs any more | The workflow is disabled (60 days without activity) or is not yet on `main`. Enable it with `gh workflow enable`. |
| CSV changes without a new race | Jolpica corrected an earlier result of the running season (penalty, disqualification). |
