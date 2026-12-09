# Running the heavy commands on another machine

**Status:** option 2 is built as the manual workflow `.github/workflows/tune.yml`
([automation.md](automation.md#tuning-on-linux-tuneyml)); options 1 and 3 are ideas on the
[backlog](../F1-prediction-model-roadmap.md#backlog-optional-no-fixed-order) (written 2026-12-09,
after the parallel tuning).

The goal is to keep the laptop free while `f1 tune` or a backtest runs, by running them on another
machine. The automatic predictions and the post-race backtest already run on GitHub Actions
([automation.md](automation.md)). This page is only about the commands you start yourself.

## What is heavy

| Command | Duration on the laptop | Where it runs now |
|---|---|---|
| `f1 tune` | the grid of 160 configurations took about 7 min at `--power high` on the laptop (about 9 min at `low`, an estimate, which uses 4 of the 20 threads); the grid of 320 configurations is expected to take about twice as long (not measured on the laptop); in the Tuning workflow on GitHub (4 vCPUs) the 160-configuration run took 14 min 43 s and the 320-configuration run 29 min 9 s | laptop, by hand; or on Linux with the Tuning workflow (option 2) |
| `f1 tune --half-life-only` | about 1 min | laptop, by hand; or the Tuning workflow with `half_life_only` |
| `f1 backtest` | about 1–2 min | laptop, and GitHub Actions after every race (`post-race.yml`) |
| `uv run pytest` | about 2 min | laptop, and CI on every push |

Since the [parallel tuning](usage.md#parallel-tuning-f1-tune) the load is much smaller than the
roughly 2 hours of before ([model.md](model.md#reproducing)). The tests stay on the laptop: they
belong to the coding loop. Another machine therefore mainly matters for `f1 tune`, which runs after
a change to the features or the grid, and for the backtests that follow it.

Nothing in the code is tied to Windows. Paths go through `paths.py`, the worker pool (loky) also
works on Linux, and CI runs the full test suite on Linux. Option 2 only needed a new file: a
workflow.

## Option 1: low priority on the laptop

```powershell
cmd /c start "" /low /b /wait uv run f1 tune --power high
```

Windows passes a low priority class on to child processes, so the worker processes should run at
low priority too. Check this in Task Manager: Details tab, column "Base priority". Windows then lets
your own programs go first and tends to schedule low-priority work on the efficiency cores. The CPU
still does the work, so the laptop still gets warm, but you notice the run much less. It needs no
setup.

## Option 2: a manual tuning workflow on GitHub Actions (built)

`.github/workflows/tune.yml` ("Tuning") runs `f1 tune --workers "$(nproc)" --threads 1` on an
`ubuntu-latest` runner (4 vCPUs and 16 GB of memory for public repositories, free for a public
repository), one worker per vCPU, and commits the two tuning CSVs to the branch it was started on.
It is started by hand, refuses `main` and tags, and copying the choice into `config/config.yaml` stays a
human step. How to start it, what it commits and the expected duration are in
[automation.md](automation.md#tuning-on-linux-tuneyml). The laptop can be closed meanwhile. The
measured durations of the two first runs are in the table above and in
[model.md](model.md#reproducing).
`tests/test_workflows.py` checks that the workflow only calls existing commands and options and
only commits to a feature branch. Because this runs on Linux, read
[The platform question](#the-platform-question).

## Option 3: a home server

With a home server, the same CLI works there without code changes:

```bash
git clone https://github.com/wiebemermans/F1-Predictor.git
cd F1-Predictor
uv sync --locked
uv run f1 fetch
tmux new -s tune   # keeps the run alive after you close the SSH session
uv run f1 tune --workers <physical cores> --threads 1 --resume
```

- **Workers and threads.** `--power low|high` were measured on the laptop (i9-13900H). On another
  CPU, set `--workers` to its number of physical cores and keep one thread per worker. A short
  timing run like the one in [model.md](model.md#reproducing) shows the best value.
- **Interruptions.** `--resume` continues after a reboot or a broken SSH session; the checkpoints
  are in `data/cache/tuning/` ([usage.md](usage.md#parallel-tuning-f1-tune)).
- **Results back to the laptop.** Commit the two tuning CSVs on a branch and `git push`. On the
  laptop, `git pull` the branch or open a pull request.
- **Self-hosted runner (optional).** The server can register as a self-hosted GitHub runner, so
  option 2 runs on your own hardware and you can start it from GitHub, even from your phone.
  Caution: this repository is public, and GitHub advises against self-hosted runners for public
  repositories, because a pull request from a fork could run code on the server. If you do it,
  only trigger that runner with `workflow_dispatch`, and require approval for workflows from
  outside contributors.

This does not change the decision of phase 10 for the automation: the predictions and the
post-race backtest stay on GitHub Actions, and a server of your own at most reads the JSON for a
website ([automation.md](automation.md#later-a-server-of-your-own)).

## The platform question

XGBoost gives slightly different scores on Windows and on Linux
([automation.md](automation.md#when-a-commit-happens)). The committed tuning CSVs were made on the
Windows laptop, while the automation runs on Linux. The decision is Linux: from now on `f1 tune`
runs in the Tuning workflow (option 2; option 3 with a Linux server would give the same). The
committed tuning CSVs have come from Linux since 2026-12-09.

- **Advantage.** Tuning and the automatic backtests run on the same platform, so the
  validation scores in `model_tuning.csv` and in `backtest_models.csv` match.
- **Cost.** One re-tune on Linux. Its XGBoost rows differ slightly from the Windows run (all 144
  XGBoost rows of the grid differ, by at most 0.072 MAE) and the selection rules chose another
  configuration in two families ([model.md](model.md#the-platform-windows--linux)). Copy the new
  choice into `config/config.yaml`; the test
  `test_configured_models_follow_from_the_selection_rules` checks it against the new CSVs. The
  platform that made the tuning is recorded in [model.md](model.md).

A byte-for-byte check of a code change against the committed CSVs only works on the platform that
made them. The tuning CSVs now come from Linux, so for the XGBoost rows such a check has to run on
Linux (the Tuning workflow or CI); on the laptop Ridge and the baselines still match.

## Suggested order

1. **Tuning for the committed results.** Option 2, the Tuning workflow.
2. **Quick local experiments.** `--power low` (the default) or option 1 is enough to keep working on
   the laptop; the result is not what gets committed.
3. **With a home server.** Option 3, with the same commands. It is only needed for jobs longer than
   GitHub's 6 hours, or to run everything on your own hardware.
