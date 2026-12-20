"""Tiny helper: every experiment appends its results to ONE csv file.
This file IS the 'experiment log' deliverable (including bad results)."""
from datetime import datetime
import pandas as pd
from config import ROOT

LOG_CSV = ROOT / "reports" / "experiment_log.csv"


def log(experiment, setting, metrics: dict, note=""):
    row = {"time": datetime.now().strftime("%Y-%m-%d %H:%M"),
           "experiment": experiment, "setting": setting,
           **{k: round(float(v), 4) for k, v in metrics.items()}, "note": note}
    LOG_CSV.parent.mkdir(parents=True, exist_ok=True)
    df = pd.DataFrame([row])
    df.to_csv(LOG_CSV, mode="a", header=not LOG_CSV.exists(), index=False)