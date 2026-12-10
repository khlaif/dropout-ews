"""Shared settings for the whole project. Every script imports from here."""
from pathlib import Path

SEED = 42                     # one fixed seed everywhere -> reproducible results
TEST_SIZE = 0.20              # 20% held-out test set, created once and never touched

ROOT = Path(__file__).resolve().parents[1]
RAW_DIR = ROOT / "data" / "raw"
PROCESSED_DIR = ROOT / "data" / "processed"
FIG_DIR = ROOT / "reports" / "figures"

RAW_CSV = RAW_DIR / "students_dropout_raw.csv"
UCI_ID = 697                  # Predict Students' Dropout and Academic Success
TARGET = "Target"             # original 3-class column
BINARY_TARGET = "dropout"     # 1 = Dropout, 0 = Graduate/Enrolled
