"""95% bootstrap intervals for the final test metrics.

Uses ONLY the saved predictions (reports/test_predictions.csv); test.csv is
not read and no model is trained. Resamples the 885 test students with
replacement (2000 times, SEED) to show how much the test numbers could move
by chance - this is what we compare the CV result against.

Run from the project root:   python src/bootstrap_ci.py
"""
import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, roc_auc_score

from config import ROOT, SEED, TABLE_DIR
from experiment_log import log
from final_model import load_decision

N_BOOT = 2000


def metrics(y, s, thr, c_fn, c_fp):
    yhat = s >= thr
    fn = int(((y == 1) & ~yhat).sum())
    fp = int(((y == 0) & yhat).sum())
    return {"roc_auc": roc_auc_score(y, s), "pr_auc": average_precision_score(y, s),
            "recall": yhat[y == 1].mean(), "cost_per_student": (c_fn * fn + c_fp * fp) / len(y)}


if __name__ == "__main__":
    d = load_decision()
    p = pd.read_csv(ROOT / "reports" / "test_predictions.csv")
    y, s = p["y_true"].to_numpy(), p["score"].to_numpy()
    args = (d["threshold"], d["cost_fn"], d["cost_fp"])

    rng = np.random.default_rng(SEED)
    boot = pd.DataFrame([metrics(y[i], s[i], *args)
                         for i in (rng.integers(0, len(y), len(y)) for _ in range(N_BOOT))])
    point = metrics(y, s, *args)
    t = pd.DataFrame({"metric": list(point), "test": list(point.values()),
                      "ci_low": boot.quantile(0.025).to_numpy(),
                      "ci_high": boot.quantile(0.975).to_numpy(),
                      "boot_se": boot.std().to_numpy()})
    t.round(4).to_csv(TABLE_DIR / "final_bootstrap_ci.csv", index=False)
    print(f"95% bootstrap intervals ({N_BOOT} resamples of {len(y)} test students):")
    print(t.round(4).to_string(index=False))
    for _, r in t.iterrows():
        log("FINAL bootstrap CI", r["metric"],
            {"test": r["test"], "ci_low": r["ci_low"], "ci_high": r["ci_high"]})
