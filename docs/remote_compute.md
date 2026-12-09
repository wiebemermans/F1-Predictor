# Running the heavy commands on another machine

**Status:** an idea on the
[backlog](../F1-prediction-model-roadmap.md#backlog-optional-no-fixed-order), not built yet
(written 2026-12-09, after the parallel tuning).

The goal is to keep the laptop free while `f1 tune` or a backtest runs, by running them on another
machine. The automatic predictions and the post-race backtest already run on GitHub Actions
([automation.md](automation.md)). This page is only about the commands you start yourself.

## What is heavy

| Command | Duration on the laptop | Where it runs now |
|---|---|---|
| `f1 tune` | about 7 min at `--power high`; about 9 min at `low` (estimate), which uses 4 of the 20 threads | laptop, by hand |
| `f1 tune --half-life-only` | about 1 min | laptop, by hand |
| `f1 backtest` | about 1–2 min | laptop, and GitHub Actions after every race (`post-race.yml`) |
| `uv run pytest` | about 2 min | laptop, and CI on every push |

Since the [parallel tuning](usage.md#parallel-tuning-f1-tune) the load is much smaller than the
roughly 2 hours of before ([model.md](model.md#reproducing)). The tests stay on the laptop: they
belong to the coding loop. Another machine therefore mainly matters for `f1 tune`, which runs after
a change to the features or the grid, and for the backtests that follow it.

Nothing in the code is tied to Windows. Paths go through `paths.py`, the worker pool (loky) also
works on Linux, and CI runs the full test suite on Linux. Only option 2 needs a new file: a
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

## Option 2: a manual tuning workflow on GitHub Actions

This is possible today and free for a public repository. Add a new workflow, for example
`.github/workflows/tune.yml`, with only `workflow_dispatch` as trigger (a button in the Actions
tab):

1. `runs-on: ubuntu-latest`. For public repositories this runner has 4 vCPUs and 16 GB of memory.
   Set a generous `timeout-minutes`; GitHub's limit is 6 hours per job.
2. Checkout, `setup-uv`, `uv sync --locked`, `uv run f1 fetch`. Reuse the `data/raw/` cache of the
   other workflows ([automation.md](automation.md#caching)).
3. Run `uv run f1 tune --workers 4 --threads 1`: one worker per vCPU. The `--power` presets were
   measured on the laptop and do not fit a 4-core runner.
4. Commit `output/backtests/model_tuning.csv` and `model_tuning_half_life.csv` to a new branch and
   open a pull request. That needs `contents: write`, `pull-requests: write` and the repository
   setting that allows GitHub Actions to create pull requests. Uploading the CSVs as an artifact is
   the simpler alternative. Never push to `main` directly: copying the choice into
   `config/config.yaml` stays a human step.

Expected duration: roughly 10–25 minutes on the slower runner cores (not measured). The laptop can
be closed meanwhile. `tests/test_workflows.py` checks automatically that the workflow only calls
existing commands and options. Because this runs on Linux, read
[The platform question](#the-platform-question) first.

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
Windows laptop, while the automation runs on Linux. Deciding which platform `f1 tune` runs on is a
separate open item on the backlog.

Options 2 and 3 (with a Linux server) answer that item with Linux:

- **Advantage.** Tuning and the automatic backtests then run on the same platform, so the
  validation scores in `model_tuning.csv` and in `backtest_models.csv` match.
- **Cost.** One re-tune on Linux. Its XGBoost rows will differ slightly from the Windows run, and
  the selection rules may choose another configuration in a family. For the regression the two best
  configurations already swap places between the platforms
  ([model.md](model.md#tuning-result)). Copy the new choice into `config/config.yaml`; the test
  `test_configured_models_follow_from_the_selection_rules` checks it against the new CSVs. Record
  in [model.md](model.md) which platform made the tuning.

A byte-for-byte check of a code change against the committed CSVs only works on the platform that
made them. As long as they come from Windows, such a check runs on the laptop.

## Suggested order

1. **Now.** `--power low` (the default) or option 1 is enough to keep working on the laptop.
2. **If the laptop should do nothing.** Option 2. It is small (one workflow file plus docs) and
   settles the platform question at the same time.
3. **With a home server.** Option 3, with the same commands. It is only needed for jobs longer than
   GitHub's 6 hours, or to run everything on your own hardware.
