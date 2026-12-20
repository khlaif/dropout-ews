"""Tiny helper: every experiment appends its results to ONE csv file.
This file IS the 'experiment log' deliverable (including bad results).

Long format: one row per metric, always the same 5 columns
    timestamp, experiment, setting, metric, value
A free-text note (e.g. "CRASH: ValueError") is stored as its own row with
metric = "note", so the 'value' column mixes numbers and text. To get numbers:
    df = pd.read_csv(LOG_CSV)
    df["value"] = pd.to_numeric(df["value"], errors="coerce")   # notes -> NaN
The old wide file (one row per call, wrong headers) is kept as
reports/experiment_log_legacy.csv; see src/migrate_experiment_log.py.
"""
from datetime import datetime
import pandas as pd
from config import ROOT

LOG_CSV = ROOT / "reports" / "experiment_log.csv"
COLUMNS = ["timestamp", "experiment", "setting", "metric", "value"]


def log(experiment, setting, metrics: dict, note=""):
    ts = datetime.now().strftime("%Y-%m-%d %H:%M")
    rows = [[ts, experiment, setting, k, round(float(v), 4)] for k, v in metrics.items()]
    if note:
        rows.append([ts, experiment, setting, "note", note])
    LOG_CSV.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows, columns=COLUMNS).to_csv(
        LOG_CSV, mode="a", header=not LOG_CSV.exists(), index=False)
