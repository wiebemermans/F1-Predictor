"""Provenance of a run: time, git commit, package versions and the configuration used."""

from __future__ import annotations

import logging
import platform
import subprocess
from datetime import UTC, datetime
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path
from typing import TYPE_CHECKING, Any

from f1_predictor.paths import ROOT

if TYPE_CHECKING:
    from f1_predictor.config import ProjectConfig

log = logging.getLogger(__name__)

LIBRARIES = ("xgboost", "scikit-learn", "pandas")


def utc_now() -> str:
    """Current time in UTC as ISO text, to the second."""
    return datetime.now(UTC).isoformat(timespec="seconds")


def git_revision(cwd: Path = ROOT) -> dict[str, Any] | None:
    """Current commit and whether there are uncommitted changes; `None` without git or a repo.

    `dirty` also counts untracked files: a new, uncommitted file can influence the outcome
    just as well as a modified file.
    """
    try:
        commit = _git(["rev-parse", "HEAD"], cwd).strip()
        status = _git(["status", "--porcelain"], cwd)
    except (OSError, subprocess.SubprocessError) as error:
        log.warning("Git commit unknown, stored as null: %s", error)
        return None
    return {"commit": commit, "dirty": bool(status.strip())}


def _git(arguments: list[str], cwd: Path) -> str:
    completed = subprocess.run(
        ["git", *arguments], cwd=cwd, capture_output=True, text=True, check=True, timeout=30
    )
    return completed.stdout


def library_versions() -> dict[str, str]:
    """Versions of Python and the libraries that determine the outcome."""
    return {"python": platform.python_version(), **{name: version(name) for name in LIBRARIES}}


def package_version() -> str | None:
    try:
        return version("f1-predictor")
    except PackageNotFoundError:
        return None


def run_metadata(config: ProjectConfig) -> dict[str, Any]:
    """Provenance block for JSON output: commit, versions and the full configuration."""
    git = git_revision()
    return {
        "git_commit": git["commit"] if git else None,
        "git_dirty": git["dirty"] if git else None,
        "package_version": package_version(),
        "versions": library_versions(),
        "config": config.to_dict(),
    }
