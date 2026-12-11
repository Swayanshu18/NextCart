"""Paths and global settings."""
from __future__ import annotations

from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
RAW_DIR = ROOT / "data" / "raw"
PROCESSED_DIR = ROOT / "data" / "processed"
ARTIFACT_DIR = ROOT / "artifacts"
REPORT_DIR = ROOT / "reports"
FIGURE_DIR = REPORT_DIR / "figures"

CATEGORY = "Video_Games"
RATINGS_FILE = RAW_DIR / f"{CATEGORY}.csv.gz"
META_FILE = RAW_DIR / f"meta_{CATEGORY}.jsonl.gz"

# Global temporal split. Cut-offs are quantiles of the interaction timestamps, so every
# interaction used for training happened before every interaction used for evaluation.
VAL_QUANTILE = 0.90
TEST_QUANTILE = 0.95

MAX_SEQ_LEN = 50          # history length fed to sequence models
TEXT_MODEL = "sentence-transformers/all-MiniLM-L6-v2"
SEED = 42
KS = (10, 20, 50)


def ensure_dirs() -> None:
    for d in (PROCESSED_DIR, ARTIFACT_DIR, REPORT_DIR, FIGURE_DIR):
        d.mkdir(parents=True, exist_ok=True)
