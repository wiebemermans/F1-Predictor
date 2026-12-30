"""Central path constants."""

from pathlib import Path

# src/f1_predictor/paths.py -> repo root (works with the editable install of uv)
ROOT = Path(__file__).resolve().parents[2]
CONFIG_PATH = ROOT / "config" / "config.yaml"
README_PATH = ROOT / "README.md"
RAW_DIR = ROOT / "data" / "raw"
CACHE_DIR = ROOT / "data" / "cache"
# Scores per configuration of an `f1 tune` run in progress, for `f1 tune --resume`.
TUNING_CHECKPOINT_DIR = CACHE_DIR / "tuning"
PROCESSED_DIR = ROOT / "data" / "processed"
OUTPUT_DIR = ROOT / "output"
BACKTESTS_DIR = OUTPUT_DIR / "backtests"
EXPLORATION_DIR = OUTPUT_DIR / "exploration"
PREDICTIONS_DIR = OUTPUT_DIR / "predictions"
HISTORY_PATH = OUTPUT_DIR / "prediction_history.json"
ELO_PATH = OUTPUT_DIR / "elo_ratings.json"
# Wet and dry validation races, read by hand; only for the rain experiment, never a feature.
RAIN_LABELS_PATH = ROOT / "docs" / "history" / "rain-labels.csv"
