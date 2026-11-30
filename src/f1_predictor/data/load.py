"""Laad de ruwe seizoensbestanden uit `data/raw/` in één tabel."""

from __future__ import annotations

from pathlib import Path

import pandas as pd

from f1_predictor.paths import RAW_DIR


def load_all_results(raw_dir: Path = RAW_DIR) -> pd.DataFrame:
    """Laad alle `results_*.parquet`-bestanden in één DataFrame.

    De rijen staan op seizoen, ronde en finishpositie gesorteerd; de ruwe kolommen blijven
    ongewijzigd. Zonder bestanden volgt een `FileNotFoundError`.
    """
    files = sorted(raw_dir.glob("results_*.parquet"))
    if not files:
        raise FileNotFoundError(f"Geen results_*.parquet-bestanden gevonden in {raw_dir}")

    frames = [pd.read_parquet(path) for path in files]
    df = pd.concat(frames, ignore_index=True)
    return df.sort_values(["season", "round", "finish_position"]).reset_index(drop=True)
