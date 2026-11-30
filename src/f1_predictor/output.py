"""Atomic writing of output files, including JSON that a website can read."""

from __future__ import annotations

import json
import logging
import math
from collections.abc import Callable, Mapping
from datetime import date
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

log = logging.getLogger(__name__)

# Time and provenance of a run: they change on every run, even if the content stays the same.
VOLATILE_KEYS = ("generated_at", "run")


def write_atomic(path: Path, write: Callable[[Path], object]) -> None:
    """Write to a temporary file first and then rename: never a half-written file."""
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary_path = path.with_suffix(path.suffix + ".tmp")
    write(temporary_path)
    temporary_path.replace(path)


def json_ready(value: Any) -> Any:
    """Convert a value to plain JSON types; missing values (NaN, NA, NaT) become `None`.

    Browsers cannot parse `NaN`, so missing and infinite numbers become `null`.
    Dates become ISO text, numpy numbers plain Python numbers.
    """
    if isinstance(value, Mapping):
        return {str(key): json_ready(item) for key, item in value.items()}
    if isinstance(value, list | tuple):
        return [json_ready(item) for item in value]
    if isinstance(value, np.generic):
        value = value.item()
    # Before the date check: `pd.NaT` is technically also a `datetime`.
    if value is None or value is pd.NA or value is pd.NaT:
        return None
    if isinstance(value, float):
        return value if math.isfinite(value) else None
    if isinstance(value, bool | int | str):
        return value
    if isinstance(value, date):
        return value.isoformat()
    if isinstance(value, Path):
        return str(value)
    raise TypeError(f"Value of type {type(value).__name__} cannot be converted to JSON")


def write_json(path: Path, payload: Mapping[str, Any]) -> None:
    """Write `payload` as indented UTF-8 JSON; `allow_nan=False` guards valid JSON."""
    text = json.dumps(json_ready(payload), indent=2, ensure_ascii=False, allow_nan=False)
    write_atomic(path, lambda temporary: temporary.write_text(text + "\n", encoding="utf-8"))


def read_json(path: Path) -> dict[str, Any] | None:
    """A previously written JSON object, or `None` if the file is missing or unreadable."""
    if not path.exists():
        return None
    try:
        content = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError) as error:
        log.warning("%s is not valid JSON: %s", path, error)
        return None
    if not isinstance(content, dict):
        log.warning("%s does not contain a JSON object", path)
        return None
    return content


def _content(payload: Mapping[str, Any], ignore: tuple[str, ...]) -> dict[str, Any]:
    return {key: value for key, value in payload.items() if key not in ignore}


def write_json_if_changed(
    path: Path, payload: Mapping[str, Any], ignore: tuple[str, ...] = VOLATILE_KEYS
) -> bool:
    """Write `payload` only if the content differs from the existing file.

    The keys in `ignore` (by default time and provenance) do not count. A scheduled run
    without new data therefore leaves the file alone and makes no empty commit; `generated_at`
    then stays the moment this content first came into existence. The comparison is done
    on the parsed JSON, not on the text (line endings differ between Windows and Linux).
    An unreadable file counts as changed. Returns `True` if the file was written.
    """
    new = json.loads(json.dumps(json_ready(payload), allow_nan=False))
    existing = read_json(path)
    if existing is not None and _content(existing, ignore) == _content(new, ignore):
        return False
    write_json(path, payload)
    return True
