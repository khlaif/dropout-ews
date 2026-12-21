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
