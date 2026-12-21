import csv
import shutil
import sys

from config import ROOT
from experiment_log import COLUMNS, LOG_CSV

LEGACY_CSV = ROOT / "reports" / "experiment_log_legacy.csv"

METRICS = {
    "E1 scaling": [(None, ["roc_auc", "f1", "recall"])],
    "E2 features": [(None, ["val_auc", "val_auc_std"])],
    "E3 validation curve": [(None, ["train_auc", "val_auc"])],
    "E3 grid search": [(None, ["train_auc", "val_auc"])],
    "E4 metrics @ default threshold": [(None, ["precision", "recall", "f1", "roc_auc",
                                               "pr_auc", "cost"])],
    "E4 threshold": [(None, ["precision", "recall", "f1", "cost"])],
    "E5 robustness": [(None, ["auc", "recall", "precision", "alert_rate"]),
                      (None, [])],
    "E6 feature sets": [(None, ["roc_auc", "pr_auc", "recall@0.5", "precision@0.5"])],
    "FINAL test": [("calibration", ["brier", "brier_no_skill"]),
                   (None, ["precision", "recall", "f1", "roc_auc", "pr_auc",
                           "TP", "FP", "FN", "TN", "cost", "alert_rate"])],
    "FINAL model check": [(None, ["identical", "max_coef_diff", "max_score_diff"])],
    "FINAL bootstrap CI": [(None, ["test", "ci_low", "ci_high"])],
    "E7 error analysis (test)": [
        ("profile", ["n", "mean_score", "mean_age", "pct_scholarship",
                     "pct_fees_up_to_date", "pct_debtor", "pct_male"]),
        ("LR coef", ["coef"]),
        ("example", ["score"]),
        ("sub-group", ["n", "true_rate", "alert_rate", "recall", "precision", "auc"]),
        ("sub-group", ["n", "true_rate", "alert_rate", "fpr", "recall", "precision", "auc"]),
    ],
    "E8 no gender (CV)": [
        ("paired", ["mean", "std"]),
        (None, ["roc_auc", "pr_auc", "cost", "recall", "fpr", "female_fpr",
                "male_fpr", "female_recall", "male_recall"]),
    ],
}


def metric_names(experiment, setting, n_values):
    found = [names for rule, names in METRICS[experiment]
             if (rule is None or rule in setting) and len(names) == n_values]
    if len(found) != 1:
        sys.exit(f"STOP: no unique metric names for {experiment!r} / {setting!r} "
                 f"with {n_values} values ({len(found)} matches)")
    return found[0]


if __name__ == "__main__":
    with open(LOG_CSV, encoding="utf-8", newline="") as f:
        header = next(csv.reader(f))
    if header == COLUMNS:
        sys.exit("STOP: the log is already in the long format.")
    if not LEGACY_CSV.exists():
        shutil.copyfile(LOG_CSV, LEGACY_CSV)

    with open(LEGACY_CSV, encoding="utf-8", newline="") as f:
        old = list(csv.reader(f))[1:]
    out, n_values, n_notes = [], 0, 0
    for r in old:
        ts, experiment, setting, values, note = r[0], r[1], r[2], r[3:-1], r[-1]
        for name, v in zip(metric_names(experiment, setting, len(values)), values):
            out.append([ts, experiment, setting, name, v])
        if note:
            out.append([ts, experiment, setting, "note", note])
        n_values += len(values)
        n_notes += bool(note)

    with open(LOG_CSV, "w", encoding="utf-8", newline="") as f:
        w = csv.writer(f)
        w.writerow(COLUMNS)
        w.writerows(out)
    print(f"Old rows: {len(old)} | values: {n_values} | notes: {n_notes}")
    print(f"New rows: {len(out)} (= {n_values} values + {n_notes} notes)")
    print(f"Legacy copy kept at {LEGACY_CSV.relative_to(ROOT)}")
