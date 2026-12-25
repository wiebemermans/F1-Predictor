"""Load the raw season files from `data/raw/` into one table."""

from __future__ import annotations

from pathlib import Path

import pandas as pd

from f1_predictor.paths import RAW_DIR


def load_all_results(raw_dir: Path = RAW_DIR, last_season: int | None = None) -> pd.DataFrame:
    """Load all `results_*.parquet` files into one DataFrame.

    The rows are sorted by season, round and finish position; the raw columns stay
    unchanged. With `last_season` the files of later seasons are not read at all. Without files a
    `FileNotFoundError` follows.
    """
    files = sorted(raw_dir.glob("results_*.parquet"))
    if last_season is not None:
        files = [path for path in files if int(path.stem.removeprefix("results_")) <= last_season]
    if not files:
        raise FileNotFoundError(f"No results_*.parquet files found in {raw_dir}")

    frames = [pd.read_parquet(path) for path in files]
    df = pd.concat(frames, ignore_index=True)
    return df.sort_values(["season", "round", "finish_position"]).reset_index(drop=True)
