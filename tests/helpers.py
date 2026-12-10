"""Helpers shared by several test modules, imported as `from helpers import ...`."""

import json
from pathlib import Path

import numpy as np
import pandas as pd

from f1_predictor.output import write_json

POINTS = {1: 25.0, 2: 18.0, 3: 15.0, 4: 12.0, 5: 10.0}


def write_raw_dir(
    tmp_path,
    seasons,
    rounds: int,
    n_drivers: int = 6,
    name: str = "raw",
    retirements: bool = False,
) -> Path:
    """Synthetic raw season files as `f1 fetch` writes them, from a generator seeded with 0.

    Per race the finish is the qualifying order with two swapped drivers. With `retirements`,
    about every other race also has a retirement (the last finisher).
    """
    rng = np.random.default_rng(0)
    raw_dir = tmp_path / name
    raw_dir.mkdir()
    for season in seasons:
        frames = []
        for round_ in range(1, rounds + 1):
            quali = rng.permutation(n_drivers) + 1
            finish = quali.copy()
            first, second = rng.choice(n_drivers, 2, replace=False)
            finish[[first, second]] = finish[[second, first]]
            retired = np.zeros(n_drivers, bool)
            if retirements and rng.random() < 0.5:
                retired = finish == n_drivers
            frames.append(
                pd.DataFrame(
                    {
                        "season": season,
                        "round": round_,
                        "race_name": f"Race {season}-{round_}",
                        "circuit_id": f"circuit_{round_}",
                        "date": pd.Timestamp(f"{season}-0{round_}-15"),
                        "driver_id": [f"d{index}" for index in range(n_drivers)],
                        "driver_code": [f"D{index}" for index in range(n_drivers)],
                        "constructor_id": [f"team_{index // 2}" for index in range(n_drivers)],
                        "grid": quali,
                        "quali_position": pd.array(quali, dtype="Int64"),
                        "q1_seconds": 81.0 + 0.3 * quali,
                        "q2_seconds": 80.5 + 0.2 * quali,
                        "q3_seconds": 80.0 + 0.1 * quali,
                        "finish_position": finish,
                        "position_text": np.where(retired, "R", finish.astype(str)),
                        "status": np.where(retired, "Retired", "Finished"),
                        "points": [POINTS.get(position, 0.0) for position in finish],
                        "laps": 50,
                        "sprint_points": 0.0,
                    }
                )
            )
        pd.concat(frames, ignore_index=True).to_parquet(
            raw_dir / f"results_{season}.parquet", index=False
        )
    return raw_dir


def save_prediction(predictions_dir, payload: dict) -> None:
    """Store a prediction payload as `{season}-{round:02d}.json`, like `f1 predict`."""
    race = payload["race"]
    write_json(predictions_dir / f"{race['season']}-{race['round']:02d}.json", payload)


def strict_json(path: Path) -> dict:
    """Read a JSON file and fail on NaN and Infinity, which are not valid JSON."""

    def reject(constant: str) -> None:
        raise AssertionError(f"Invalid JSON constant in {path.name}: {constant}")

    return json.loads(path.read_text(encoding="utf-8"), parse_constant=reject)
