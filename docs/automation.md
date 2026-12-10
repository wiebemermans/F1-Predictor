# Automation with GitHub Actions

Two scheduled workflows let the project run itself. After each qualifying session, `predict.yml`
predicts the race and puts the predicted top 3 at the top of the README. After the race weekend,
`post-race.yml` fetches the result, updates the backtests, places the pre-race prediction next to
the actual outcome and adds the position score of that race and the result of the predicted top 3
to the README. All computation happens in GitHub Actions; the result is JSON and CSV files in
`output/` on `main`. A website or your own server only needs to read those files.

## Overview

| Workflow | When | What | Commits to `main` |
|---|---|---|---|
| [`predict.yml`](../.github/workflows/predict.yml) ("Prediction") | every 90 minutes from Friday through Sunday (UTC, at :17 and :47); manually; on a PR that changes this workflow | `f1 fetch`, `f1 predict --next`, then `f1 readme` | `output/predictions/{season}-{round}.json`, `latest.json` (with the odds) and the top 3 (with the win chance) in `README.md` |
| [`post-race.yml`](../.github/workflows/post-race.yml) ("After the race") | Monday and Tuesday every 3 hours (:41 UTC); manually; on a PR that changes this workflow | `f1 fetch`, the three backtest suites, `f1 evaluate`, then `f1 readme` | `output/backtests/backtest_*.csv` (including `backtest_odds.csv`), `model_comparison.csv`, `odds_comparison.csv` and `odds_reliability.csv`, `output/model_comparison.json` (with the `odds` block), `output/prediction_history.json` and in `README.md` the position score and the result of the predicted top 3 |
| [`tune.yml`](../.github/workflows/tune.yml) ("Tuning") | only manually, on a branch you choose | `f1 fetch`, then `f1 tune` ([below](#tuning-on-linux-tuneyml)) | never; `output/backtests/model_tuning.csv`, `model_tuning_half_life.csv` and `odds_tuning.csv` go to the branch it ran on |
| [`ci.yml`](../.github/workflows/ci.yml) | every push to `main` and every PR | lint and tests ([testing.md](testing.md#ci)) | never |

If nothing new arrives, no file changes and no commit follows. So there are many runs, but few
commits: normally one per race weekend for each workflow.

## Schedule

The prediction can only be made after qualifying and must be ready before the race starts. That
window shifts per circuit: from Saturday 04:00 UTC (Las Vegas) to Saturday 21:00 UTC (Austin,
Mexico). Some weekends have the race on Saturday and qualifying on Friday (Bahrain and Saudi Arabia
in 2024). A single fixed cron on "Saturday evening and Sunday morning" would therefore miss races:
in Australia and Japan the race already starts on Sunday around 05:00 UTC.

That is why `predict.yml` runs often, and the calendar decides whether there is anything to do (see
below). It runs every 90 minutes from Friday through Sunday: at :17 every three hours (00:17, 03:17,
...) and at :47 in between (01:47, 04:47, ...). Cron has no 90-minute interval, hence two lines.
Between the end of qualifying and the start of the race there is at least about twenty hours, so
each window gets about twelve scheduled attempts. There are deliberately many: GitHub delays
scheduled runs or drops them (see [Points of attention](#points-of-attention)). The runs do not fall
on the full hour, because GitHub is busiest then. A run without work takes about half a minute:
installing, fetching the running season and checking the calendar (a public repository has
unlimited Actions minutes).

| Race (2026) | Qualifying (UTC) | Race (UTC) | First scheduled run after qualifying |
|---|---|---|---|
| Las Vegas | Sat 04:00 | Sun 04:00 | Sat 06:17 (the 04:47 run falls during qualifying) |
| Qatar | Sat 18:00 | Sun 16:00 | Sat 19:47 (the 18:17 run falls during qualifying) |
| United States | Sat 21:00 | Sun 20:00 | Sat 22:47 (the 21:17 run falls during qualifying) |

If the result is not yet in Jolpica, the next run tries again.

`post-race.yml` runs on Monday and Tuesday every 3 hours (00:41, 03:41, ... 21:41 UTC), because
GitHub does not guarantee scheduled runs. The first run after the result has been processed in
Jolpica commits the update; the later runs change nothing and commit nothing.

## How `f1 predict --next` decides

1. Fetch the race calendar of the current year (UTC) from Jolpica (`/{season}/`, without cache: a
   rescheduled race must count immediately).
2. The next race is the first race whose start has not yet passed. If there is none (the season is
   over, or the calendar of the new year is not yet published): nothing to do.
3. If qualifying for that race has not started yet: nothing to do. As a result, a run on Sunday
   evening does not fail if the result of that afternoon's race is not yet in Jolpica.
4. If the qualifying result is not yet in Jolpica (the session is still running, or not yet
   processed): nothing to do; a next run tries again.
5. Otherwise: predict the race with `f1 predict`, as described in [usage.md](usage.md).

"Nothing to do" ends with exit code 0 and a line in the log; the run is green. A prediction is never
made after the start of a race. Real errors remain errors (exit code 1, a red run and an email from
GitHub): Jolpica unreachable, or an earlier round missing from the data.

## What the workflows do

Both workflows start the same way:

1. Checkout of the latest state of the branch at the start of the job (`ref: github.ref`), with the
   full history (`fetch-depth: 0`), so that `git pull --rebase` works. Without that `ref`, GitHub
   takes the commit from the moment the run was created. A run that was queued then redid the work
   of the run before it and collided on its commit (this happened on the first run after the merge).
2. Install uv and `uv sync --locked`, with `UV_NO_DEV=1`: without the dev tools (pytest, ruff), also
   not with `uv run`.
3. Restore `data/raw/` from the cache and run `uv run f1 fetch`. Closed seasons are already in the
   cache, so normally only the running season is fetched. If the data has changed, it goes back into
   the cache immediately, even if a later step fails.

Then `predict.yml` runs `f1 predict --next`, or `f1 predict --season S --round R` if those inputs
were filled in for a manual run. After that `f1 readme` always follows, even if there was nothing to
predict: it puts the top 3 of the latest pre-race prediction between the markers
`<!-- prediction:start -->` and `<!-- prediction:end -->` in `README.md`
([usage.md](usage.md#readme-blocks-f1-readme)). `post-race.yml` runs
`f1 backtest --suite baselines`, `--suite features` and `f1 backtest` (together a few minutes),
then `f1 evaluate` and `f1 readme`. The default `f1 backtest` also scores the odds of the final
model (no extra step; the whole run took 2 min 22 s when it was tested on a branch). The last step sets the position score of the last scored race
and the average over all scored races between `<!-- score:start -->` and `<!-- score:end -->`, and
adds the column `Result` (the official result of each of the three drivers) to the top 3 of the race
that has just been scored. In both workflows `f1 readme` always updates both blocks; a block only
changes when its source has changed.

Finally the commit, only on `main`: `git add output/ README.md`; if nothing has changed, the step
stops. Otherwise a commit by `github-actions[bot]`, a `git pull --rebase` and a push follow. On
another branch or a PR nothing is ever committed: the output then comes out as an artifact of the
run. That way a change to a workflow can be tested on the PR itself.

Both workflows share the concurrency group `output-commit`: only one commit runs at a time. If a run
is already waiting, a new scheduled run replaces that waiting run; because the runs redo each
other's work, nothing is lost.

## When a commit happens

- **Only on a substantive change.** JSON files are only rewritten when their content changes.
  `generated_at` and the `run` block do not count, because they change on every run.
  `generated_at` is therefore the moment this content first came into being: for a prediction the
  run after qualifying, not the last run of the weekend. The backtest CSVs are deterministic and
  change only with new or corrected races.
- **The odds add no commits of their own.** They are deterministic: the number of simulations and
  the seed are fixed in code and the random stream of a race comes from its season and round, so a
  repeated `f1 predict --next` produces a prediction with identical content (probabilities
  included) and the JSON is not rewritten. The odds CSVs and the `odds` block of
  `model_comparison.json` change only with new or corrected races, like the other backtest files.
  They do change when `model.final` or the `odds` section changes; after a new final model the odds
  stage must be rerun first ([Tuning on Linux](#tuning-on-linux-tuneyml)).
- **The pre-race prediction stays.** A prediction with `result_known: false` is never replaced by a
  retrospective prediction (`result_known: true`), not even by a manual run after the race. A
  corrected qualifying result before the race does produce a new version. This way `f1 evaluate`
  after the race scores exactly the prediction that was fixed beforehand.
- **The README only changes on a new top 3, a new result or a new score.** (The `Win chance` column
  of the top 3 comes from the same prediction, so it changes with it.) The prediction block in
  `README.md` changes with the prediction for a new GP (shown without the `Result` column again), or
  when a corrected qualifying before the race changes the top 3 of the same GP. After the race the
  top 3 stays until the next qualifying, but it gets the `Result` column once: in the first
  `f1 readme` run that finds the race in `output/prediction_history.json`. In practice that is the
  `post-race.yml` run that scores the race (`f1 evaluate` writes the history right before
  `f1 readme`), and the score block changes in that same run. No timestamp is stored in the blocks,
  so a run without news changes nothing.
- **The first run after the position score rewrites everything.** The run of `post-race.yml` that
  first runs the code with the position score rewrites all backtest CSVs,
  `model_comparison.csv/.json` and `prediction_history.json` (new column `position_score` and new
  fields, even without a new race) and fills the score block. In `model_comparison.csv` the new
  column comes before `delta_mae`. `model_tuning.csv` gets the column only at the next `f1 tune`;
  the selection rules do not use it.
- **Linux and Windows differ for XGBoost.** The committed CSVs were made on Windows then, the
  workflows run on Linux. A test on the PR (November 2026, same data and library versions) gave byte-identical
  CSVs for the baselines, Ridge and the feature backtest. The three XGBoost models rank differently
  in part of the races: the MAE differed in 446 of the 1518 rows and the predicted winner in 20
  races. On the holdout the averages shift little: the final model reached a MAE of 3.306 on Windows
  and 3.291 on Linux, and a podium overlap of 2.018 and 2.053. On the same machine the results stay
  reproducible. Therefore the first commit of `post-race.yml` replaces the model rows with the Linux
  figures. From then on the backtest and the predictions run on the same runner. The figures in
  [model.md](model.md) are the Linux figures; a local run on Windows may deviate slightly. Since
  2026-12-09 the tuning (`model_tuning.csv`) comes from the [Tuning workflow](#tuning-on-linux-tuneyml)
  on Linux too.

## Permissions and secrets

No secrets are needed: Jolpica is an open API. The workflows ask for only `contents: write` for the
automatic `GITHUB_TOKEN`, so they can push. The bot pushes directly to `main` and touches only
`output/` and the two automatic blocks in `README.md`. That is a deliberate choice. The rule "never
push to `main`" from the LLM instructions applies to agents that change code, not to this bot. A
push with `GITHUB_TOKEN` starts no new workflows, so no CI either. That is no loss here: the bot
changes no code. `tune.yml` has the same permission, but it refuses to run on `main` and only
commits the two tuning CSVs to the branch it ran on.

`main` has no branch protection. If it gets one, the bot must receive an exception, or the workflows
must commit to a separate branch.

## Caching

- **Packages.** `setup-uv` stores the uv cache (its own key with `cache-suffix: automation`, because
  these workflows install other packages than `ci.yml`).
- **Raw data.** `data/raw/*.parquet` (about 200 kB) is in the Actions cache with the key
  `jolpica-raw-{year}-{hash of the files}`. A run fetches the newest version for that year and saves
  a new version only if the data has changed. The year is in the key because `f1 fetch` does not
  re-fetch a closed season as long as the file exists. In January each cache therefore starts empty:
  one full fetch (about 140 requests, 1 to 2 minutes) then also captures the last races of the
  previous year. GitHub deletes a cache that has not been used for 7 days; even then a full fetch
  simply follows. A cached file of a closed season without the qualifying times (from before
  2026-12-08) is fetched again by `f1 fetch`. The first run after that change therefore does one
  full fetch; with Jolpica's rate limit that took about 7 minutes locally, within the 20 and 30
  minute timeouts of the workflows.
- **Not cached.** The HTTP cache of the Jolpica client (`data/cache/`, expires after an hour) and
  FastF1. FastF1 is not used (yet); the roadmap mentioned it as a possible extension.

## Generated files

| File | Workflow | Content |
|---|---|---|
| `output/predictions/{season}-{round}.json` | `predict.yml` | the pre-race prediction, with the odds ([contract](usage.md#prediction-outputpredictionsseason-roundjson)) |
| `output/predictions/latest.json` | `predict.yml` | copy of the chronologically latest prediction |
| `README.md` (the prediction block) | `predict.yml`, `post-race.yml` | the predicted top 3 of the latest race, with the win chance if the prediction has odds and a link to the JSON (`predict.yml`); after the race with the column `Result`, the official result of each of the three drivers (`post-race.yml`) |
| `README.md` (the score block) | `post-race.yml` | the position score of the previous race and the average, for prediction and qualifying order |
| `output/backtests/backtest_baselines.csv`, `backtest_features.csv`, `backtest_models.csv`, `model_comparison.csv` | `post-race.yml` | scores per race and summaries, now including the latest race |
| `output/backtests/backtest_odds.csv`, `odds_comparison.csv`, `odds_reliability.csv` | `post-race.yml` | the odds backtest: scores per race, the summary per period against the `qualifying_lookup` reference and the reliability table ([evaluation.md](evaluation.md#odds-metrics)) |
| `output/model_comparison.json` | `post-race.yml` | summary for a website, including the `odds` block ([contract](usage.md#model-comparison-outputmodel_comparisonjson)) |
| `output/prediction_history.json` | `post-race.yml` | every pre-race prediction next to the result ([contract](usage.md#history-outputprediction_historyjson)) |

The experiment log in [features.md](features.md) is a snapshot of the run of 2026-11-24.
[model.md](model.md) shows the final state of the 2026 season (run of 2026-12-07, after round 23).
The files in `output/` keep pace with every race, so after the next race they are ahead of that
page again; the current comparison with the baselines is in `output/model_comparison.json`
([model.md](model.md#comparison-with-the-baselines)).

## Running manually

Via the Actions tab → workflow → "Run workflow", or with the GitHub CLI:

```powershell
gh workflow run predict.yml                                # next race, as the schedule does
gh workflow run predict.yml -f season=2026 -f round=22     # one specific race
gh workflow run post-race.yml                              # result, backtests, history, score
gh run list --workflow predict.yml                         # recent runs
gh run view --log                                          # log of a run (pick one)
gh run rerun <run-id>                                      # rerun a failed run
```

With `season` and `round` the workflow predicts that race, like `f1 predict --season --round`. If
the race has already been run, it is a retrospective prediction. That does not replace an existing
pre-race prediction and does not count in the history.

The same commands work locally ([usage.md](usage.md)). First do a `git pull`: the bot commits to
`output/` and `README.md`, and a local prediction of a race that the bot already predicted gives a
conflict otherwise.

## Tuning on Linux (`tune.yml`)

`f1 tune` used to run on the Windows laptop, while the automation and all reported backtests run on
Linux, and XGBoost scores differ slightly between the platforms
([When a commit happens](#when-a-commit-happens)). The manual workflow `tune.yml` ("Tuning") runs
the tuning on Linux, so tuning, backtests and automation share one platform. Background and
alternatives are in [remote_compute.md](remote_compute.md).

- **When.** After a change to the features or the tuning grid, the same moments you would run
  `f1 tune` locally ([usage.md](usage.md#parallel-tuning-f1-tune)). There is no schedule and no PR
  trigger.
- **Starting it.** Actions tab → "Tuning" → "Run workflow", and choose the branch in "Use workflow
  from"; or with the GitHub CLI. GitHub only offers a workflow that exists on the default branch, so
  `tune.yml` must be on `main` before it can be started on a feature branch.

  ```powershell
  gh workflow run tune.yml --ref <branch>                       # grid, half-life stage, then the odds stage
  gh workflow run tune.yml --ref <branch> -f half_life_only=true   # the half-life stage and the odds stage
  gh workflow run tune.yml --ref <branch> -f odds_only=true        # only the odds stage
  ```

  `half_life_only` runs `f1 tune --half-life-only` on the `model_tuning.csv` that is already on that
  branch, like locally (it also runs the odds stage). `odds_only` runs `f1 tune --odds-only` on the
  `model_tuning.csv` and `model_tuning_half_life.csv` that are already on that branch. The odds stage was
  run this way, on a feature branch, with the workflow file of that branch.
- **What it does.** The usual start (checkout of the branch, `uv sync --locked`, data from the cache,
  `f1 fetch`), then `f1 tune --workers "$(nproc)" --threads 1`: one worker per vCPU (4 on the runner
  of a public repository). The `--power` presets were measured on the laptop. The outcome does not
  depend on those settings. The data cache is only restored, never saved: a cache saved on a feature
  branch is invisible to `main` and would only take up the cache quota. Measured on the runner
  (4 workers × 1 thread): the grid of 160 configurations plus the half-life stage took 14 min 43 s
  in the tune step (15 min 16 s for the whole run), and the grid of 320 configurations plus the
  half-life stage 29 min 9 s (29 min 47 s in total, [model.md](model.md#reproducing)), both before
  the odds stage existed; the odds stage alone (`odds_only`) took 3 min 35 s for the job (2 min
  29 s locally on Windows). The odds stage runs in the main process after the model stages, with one
  thread. The job times out after 180 minutes. A failed or timed-out run
  starts again from zero: the checkpoints of `--resume` are not kept between runs.
- **What it commits.** Only `output/backtests/model_tuning.csv`, `model_tuning_half_life.csv` and
  `odds_tuning.csv`, as `github-actions[bot]`, to the branch the run was started on (with a
  `git pull --rebase` before the push). If the CSVs did not change, nothing is committed. The three
  files are also uploaded as the
  artifact `tuning`, which is the fallback when the push fails (for example because the branch got its
  own change to these CSVs during the run). Run `git pull` on that branch afterwards.
- **Never `main`.** The first step of the run fails when it was started on `main` or on a tag, and the
  commit step only runs on a feature branch. The workflow has its own concurrency group per branch
  (`tune-<ref>`), not `output-commit`, so a long run does not block the predictions.
- **After the run.** Copying the new choice into `config/config.yaml` stays a human step.
  `test_configured_models_follow_from_the_selection_rules` and
  `test_configured_odds_follow_from_the_selection_rules` check the configuration against the
  committed CSVs ([model.md](model.md#tuning-result),
  [model.md](model.md#choosing-the-temperature-and-the-retirement-chance)); record in
  [model.md](model.md) that Linux made the tuning.
- **The odds stage follows the final model of the selection rules.** The temperature of the odds
  belongs to the scale of the final model's scores (`odds_tuning.csv` names the model it was made
  for, and the test above fails for another one). The stage always tunes the final model that the
  rules give for the recorded tuning CSVs, which is the model `model.final` must name. A full run
  includes the stage, so after a re-tune that changes the final model, copy its temperature
  together with the model choice. With `odds_only` the workflow reruns only this stage on the
  recorded CSVs. A final model chosen by hand against the rules has no odds stage of its own.

## Points of attention

- **Delayed or skipped runs.** GitHub guarantees no exact start time for scheduled workflows; under
  load they slip or are dropped, without a trace in the list of runs. Since late August 2026 many
  users report runs that start hours late or largely fail to run. For this project, from 25 to 28
  November 2026 only 3 of the roughly 13 scheduled runs ran (the cron was still every 3 hours then),
  one of them more than two hours late. That is why the workflow runs every 90 minutes. It is no
  guarantee: if you want the prediction soon after qualifying, start the workflow by hand as soon as
  the result is in Jolpica
  (`https://api.jolpi.ca/ergast/f1/{season}/{round}/qualifying.json`). A reliable solution is an
  external timer (for example your own server) that calls `gh workflow run predict.yml`.
- **Disabled after 60 days.** In a public repository GitHub disables scheduled workflows when there
  have been 60 days without activity (commits), and it emails in advance. The winter break is
  longer: after the last race (6 December 2026) and the accompanying commit, that falls around early
  February 2027, unless there is a commit in between. Re-enable the workflows before the new season
  with `gh workflow enable predict.yml` and `gh workflow enable post-race.yml` (or via the Actions
  tab); `gh workflow list --all` shows the status. A commit that changes the cron of a workflow also
  re-enables that workflow.
- **Silent miss.** If Jolpica processes the qualifying only after the race has started, there is no
  prediction and also no error message: every run ends with "nothing to predict". If in doubt, check
  the log of the last run on Sunday, or start the workflow by hand.
- **`git_dirty` in bot output.** In `post-race.yml` the backtests write their CSVs before the JSON
  file, so the `run` block of a new `model_comparison.json` reports `git_dirty: true`. Those are the
  CSVs that were just written, not manual changes.
- **Sprint weekends.** The model predicts the main race after the regular qualifying. The sprint
  qualifying on Friday and the sprint itself do not change that; the sprint points of that weekend
  are a label.

## Later: a server of your own

Keep the computation in GitHub Actions; a server of your own (at home) then does not need to run
Python or machine learning. There are two ways to get the output there:

- **Read the JSON directly.** For example
  `https://raw.githubusercontent.com/wiebemermans/F1-Predictor/main/output/predictions/latest.json`
  (likewise for `model_comparison.json` and `prediction_history.json`). The format is a fixed
  contract ([usage.md](usage.md#json-format-contract-for-a-website)).
- **Keep a copy.** A cron job with `git pull` in a clone of the repository.

If the server must compute the output itself, the same CLI suffices in a cron job:
`uv run f1 fetch && uv run f1 predict --next` during the race weekend, and after the race
`uv run f1 backtest && uv run f1 evaluate && uv run f1 readme`.

`f1 tune` already has its manual workflow on GitHub Actions
([Tuning on Linux](#tuning-on-linux-tuneyml)); running it, or other heavy commands, on such a server
is an idea on the backlog: [remote_compute.md](remote_compute.md).

## Troubleshooting

| What you see | Cause and solution |
|---|---|
| Red run at "Fetch data" or "Predict" with `Jolpica API not reachable` | Jolpica is temporarily unreachable or limits the number of requests (the client retries HTTP 429/5xx up to five times). Such a run can take about 10 minutes before it fails, because the client waits as long as the `Retry-After` header asks: during a Jolpica outage in December 2026 that was 120 s per attempt on HTTP 530. Nothing is committed then. Wait and start the run again (`gh run rerun`), or let the next scheduled run pick it up. |
| `Round(s) [21] of 2026 are missing from the local data` | The result of the previous race is not yet in Jolpica, or the fetch failed. Start the run again later. |
| No prediction after qualifying | Check the log of the last run: "qualifying only starts at" (the calendar differs), "is not in Jolpica yet" (not yet processed). If no run after qualifying appears in the list, GitHub has dropped the scheduled runs. Start `predict.yml` by hand as soon as the result is in. |
| Red run at "Update README (top 3 and score)" or "Score in the README" | `README.md` does not have exactly one block between `<!-- prediction:start -->` and `<!-- prediction:end -->`, and one between `<!-- score:start -->` and `<!-- score:end -->`, or the blocks overlap, for example after a manual edit. The commit step was then skipped, so a new prediction or history is not yet on `main` either. Restore the markers and start the workflow again. |
| The score block stays "No scored race yet." after a race | `post-race.yml` has not run since the result appeared in Jolpica, or there was no pre-race prediction for that race (`result_known: false`). Check the log of "Pre-race predictions against the result", or start `post-race.yml` by hand. |
| The commit step fails at `git pull --rebase` | Someone changed the same files in `output/` at the same time. Start the workflow again: it then begins from the latest state and commits only what is still missing. |
| The push fails with 403 | `GITHUB_TOKEN` may not write. Check Settings → Actions → General → Workflow permissions and any branch protection on `main`. |
| No scheduled runs any more | The workflow is disabled (60 days without activity) or is not yet on `main`. Enable it with `gh workflow enable`. |
| CSV changes without a new race | Jolpica corrected an earlier result of the running season (penalty, disqualification), or it is the first run on Linux (see above). |
