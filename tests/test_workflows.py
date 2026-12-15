"""The GitHub Actions workflows match the CLI and only commit from main.

A scheduled workflow only fails at the moment it runs (e.g. a Saturday evening); a
renamed command or a removed option must therefore already show up here.
"""

import re

import pytest
import typer
import yaml

from f1_predictor import cli
from f1_predictor.paths import ROOT

WORKFLOWS = ROOT / ".github" / "workflows"
AUTOMATION = ["predict.yml", "post-race.yml"]
# `uv run [uv-options] f1 [global options] <command> <arguments>`
F1_CALL = re.compile(r"uv run (?:-\S+ )*f1 (?:-\S+ )*(?P<command>\w[\w-]*)(?P<args>[^\n;&|]*)")


def _workflow(name: str) -> dict:
    return yaml.safe_load((WORKFLOWS / name).read_text(encoding="utf-8"))


def _triggers(workflow: dict) -> dict:
    # PyYAML follows YAML 1.1 and reads the key `on` as the boolean True.
    return workflow.get("on", workflow.get(True))


def _steps(workflow: dict) -> list[dict]:
    return [step for job in workflow["jobs"].values() for step in job["steps"]]


def test_workflows_only_call_existing_cli_commands_and_options():
    commands = typer.main.get_command(cli.app).commands
    calls = []
    for path in sorted(WORKFLOWS.glob("*.yml")):
        for step in _steps(_workflow(path.name)):
            for match in F1_CALL.finditer(step.get("run", "")):
                calls.append(match["command"])
                command = commands.get(match["command"])
                assert command is not None, f"{path.name}: unknown command f1 {match[0]}"
                options = {option for param in command.params for option in param.opts}
                for flag in re.findall(r"(?<!\S)(--?[\w-]+)", match["args"]):
                    assert flag in options, f"{path.name}: unknown option {flag} in {match[0]}"

    assert {"fetch", "predict", "backtest", "elo", "evaluate", "readme", "tune"} <= set(calls)


@pytest.mark.parametrize("name", AUTOMATION)
def test_automation_workflows_are_scheduled_and_commit_only_from_main(name):
    workflow = _workflow(name)
    triggers = _triggers(workflow)

    assert {"schedule", "workflow_dispatch"} <= set(triggers)
    assert workflow["permissions"] == {"contents": "write"}
    assert "output-commit" in workflow["concurrency"]["group"]
    pushes = [step for step in _steps(workflow) if "git push" in step.get("run", "")]
    assert len(pushes) == 1
    assert pushes[0]["if"] == "github.ref == 'refs/heads/main'"
    assert "git add output/" in pushes[0]["run"]
    # A run from the queue must see the commit of the previous run (the latest state of
    # the branch), otherwise it redoes the same work and its commit clashes.
    checkout = next(
        step for step in _steps(workflow) if step.get("uses", "").startswith("actions/checkout")
    )
    assert checkout["with"]["ref"] == "${{ github.ref }}"


def test_tune_workflow_is_manual_and_only_commits_to_a_feature_branch():
    workflow = _workflow("tune.yml")
    steps = _steps(workflow)
    runs = [step.get("run", "") for step in steps]

    assert set(_triggers(workflow)) == {"workflow_dispatch"}
    assert workflow["permissions"] == {"contents": "write"}
    # A long tuning run must not block the automation, so not its concurrency group.
    assert "output-commit" not in workflow["concurrency"]["group"]
    # The run commits to the ref it ran on, so it must refuse main and tags before tuning.
    feature_branch = "github.ref != 'refs/heads/main' && startsWith(github.ref, 'refs/heads/')"
    guard = next((i for i, step in enumerate(steps) if "exit 1" in step.get("run", "")), None)
    assert guard is not None, "tune.yml lacks a guard step that fails outside a feature branch"
    assert steps[guard]["if"] == (
        "github.ref == 'refs/heads/main' || !startsWith(github.ref, 'refs/heads/')"
    )
    first_tune = next(i for i, run in enumerate(runs) if "f1 tune" in run)
    assert guard < first_tune
    pushes = [step for step in steps if "git push" in step.get("run", "")]
    assert len(pushes) == 1
    assert pushes[0]["if"] == feature_branch
    added = re.search(r"git add ([^\n]+)", pushes[0]["run"])[1].split()
    tuning_csvs = [
        "output/backtests/model_tuning.csv",
        "output/backtests/model_tuning_half_life.csv",
        "output/backtests/odds_tuning.csv",
        "output/backtests/elo_tuning.csv",
    ]
    assert added == tuning_csvs
    artifact = next(step for step in steps if step.get("uses", "").startswith("actions/upload"))
    assert artifact["with"]["path"].split() == tuning_csvs
    # Only restored: a cache saved on a feature branch is invisible to main.
    assert not any(step.get("uses", "").startswith("actions/cache/save") for step in steps)
    checkout = next(
        (step for step in steps if step.get("uses", "").startswith("actions/checkout")), None
    )
    assert checkout is not None, "tune.yml lacks a checkout step"
    assert checkout["with"]["ref"] == "${{ github.ref }}"


def test_tune_workflow_runs_exactly_one_tuning_step_per_input_combination():
    workflow = _workflow("tune.yml")
    inputs = _triggers(workflow)["workflow_dispatch"]["inputs"]
    assert set(inputs) == {"half_life_only", "odds_only", "elo_only"}
    assert all(item["type"] == "boolean" and item["default"] is False for item in inputs.values())
    tune_steps = {
        step["run"]: step["if"] for step in _steps(workflow) if "f1 tune" in step.get("run", "")
    }
    # Exactly one step runs for every combination of the inputs; with several set, the Elo stage
    # wins over the odds stage, which wins over the half-life stage (`f1 tune` refuses to combine
    # `--elo-only`, `--odds-only` and `--half-life-only`). A plain run has no Elo stage.
    assert tune_steps == {
        'uv run f1 tune --workers "$(nproc)" --threads 1': (
            "${{ !inputs.half_life_only && !inputs.odds_only && !inputs.elo_only }}"
        ),
        'uv run f1 tune --half-life-only --workers "$(nproc)" --threads 1': (
            "${{ inputs.half_life_only && !inputs.odds_only && !inputs.elo_only }}"
        ),
        "uv run f1 tune --odds-only --threads 1": "${{ inputs.odds_only && !inputs.elo_only }}",
        "uv run f1 tune --elo-only": "${{ inputs.elo_only }}",
    }


def test_post_race_workflow_updates_the_elo_ratings_after_the_backtests_and_before_the_commit():
    runs = [step.get("run", "") for step in _steps(_workflow("post-race.yml"))]
    backtests = max(i for i, run in enumerate(runs) if "f1 backtest" in run)
    elo = next(i for i, run in enumerate(runs) if "f1 elo" in run)
    commit = next(i for i, run in enumerate(runs) if "git push" in run)

    assert backtests < elo < commit
    assert "git add output/" in runs[commit]


@pytest.mark.parametrize(
    ("name", "source"),
    [
        ("predict.yml", "f1 predict"),  # the top 3 after a new prediction
        ("post-race.yml", "f1 evaluate"),  # the position score after a new result
    ],
)
def test_automation_workflows_update_and_commit_the_readme(name, source):
    runs = [step.get("run", "") for step in _steps(_workflow(name))]
    produce = next(i for i, run in enumerate(runs) if source in run)
    readme = next(i for i, run in enumerate(runs) if "f1 readme" in run)
    commit = next(i for i, run in enumerate(runs) if "git push" in run)

    assert produce < readme < commit
    assert "git add output/ README.md" in runs[commit]
