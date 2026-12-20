"""Experiment 5: robustness to missing values, noise and distribution shift.

The selected model (decision.json) is trained on 80% of the TRAINING set and
evaluated on COPIES of the remaining 20% (internal validation part) that we
deliberately damage. The test set is still untouched.
Run from the project root:   python src/exp5_robustness.py
"""
import json
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.metrics import precision_score, recall_score, roc_auc_score
from sklearn.model_selection import train_test_split

import models  # noqa: F401
from config import (SEED, ENROLLMENT_FEATURES, NUMERIC, FIG_DIR, TABLE_DIR)
from models import tuned_models, make_pipeline
from preprocessing import load_train
from experiment_log import log

rng = np.random.default_rng(SEED)


def evaluate(pipe, X, y, thr):
    p = pipe.predict_proba(X)[:, 1]
    yhat = (p >= thr).astype(int)
    return {"auc": roc_auc_score(y, p) if y.nunique() > 1 else np.nan,
            "recall": recall_score(y, yhat, zero_division=0),
            "precision": precision_score(y, yhat, zero_division=0),
            "alert_rate": yhat.mean(), "mean_prob": p.mean(),
            "true_rate": y.mean(), "n": len(y)}


def add_missing(X, frac):
    X = X.copy().astype(float)
    mask = rng.random(X.shape) < frac
    X[mask] = np.nan
    return X


def add_noise(X, level):
    X = X.copy().astype(float)
    for c in NUMERIC:
        X[c] = X[c] + rng.normal(0, level * X[c].std(), len(X))
    return X


if __name__ == "__main__":
    with open(TABLE_DIR / "decision.json") as f:
        decision = json.load(f)
    name, thr = decision["model"], decision["threshold"]
    model = tuned_models()[name]
    print(f"Model: {name} | threshold: {thr}")

    X, y = load_train(ENROLLMENT_FEATURES)
    X_tr, X_ev, y_tr, y_ev = train_test_split(X, y, test_size=0.2, stratify=y,
                                              random_state=SEED)
    pipe = make_pipeline(clone(model)).fit(X_tr, y_tr)
    rows = []

    def record(test, level, res):
        rows.append({"test": test, "level": level, **res})
        log("E5 robustness", f"{test} | {level}",
            {k: res[k] for k in ["auc", "recall", "precision", "alert_rate"]})

    record("clean", "-", evaluate(pipe, X_ev, y_ev, thr))

    # --- 1) Missing values --------------------------------------------------
    fragile = make_pipeline(clone(model), impute=False).fit(X_tr, y_tr)
    try:
        evaluate(fragile, add_missing(X_ev, 0.05), y_ev, thr)
        print("\nWithout imputation: no error")
    except ValueError as e:
        print(f"\nFAILURE CASE - pipeline WITHOUT imputation on 5% missing cells:\n"
              f"   {type(e).__name__}: {str(e).splitlines()[0][:110]}")
        log("E5 robustness", "missing 5% | no imputer", {}, note="CRASH: " + type(e).__name__)
    for frac in [0.05, 0.10, 0.20, 0.30, 0.50]:
        record("missing values", f"{int(frac * 100)}%",
               evaluate(pipe, add_missing(X_ev, frac), y_ev, thr))

    # --- 2) Noise on numeric features ----------------------------------------
    for level in [0.1, 0.25, 0.5, 1.0, 2.0]:
        record("noise (numeric)", f"{level} x std",
               evaluate(pipe, add_noise(X_ev, level), y_ev, thr))

    # --- 3) Distribution shift ------------------------------------------------
    shifted = X_ev.copy()
    shifted["Admission grade"] -= 15
    shifted["Previous qualification (grade)"] -= 15
    record("shift", "grades -15 points", evaluate(pipe, shifted, y_ev, thr))
    shifted = X_ev.copy()
    shifted["Unemployment rate"] += 5
    record("shift", "unemployment +5", evaluate(pipe, shifted, y_ev, thr))
    shifted = X_ev.copy()
    shifted["Tuition fees up to date"] = 1
    shifted["Debtor"] = 0
    record("shift", "everyone pays fees", evaluate(pipe, shifted, y_ev, thr))

    # --- 4) Sub-groups (natural shift inside the data) -------------------------
    groups = {
        "age < 25": X_ev["Age at enrollment"] < 25,
        "age >= 25": X_ev["Age at enrollment"] >= 25,
        "gender = 0": X_ev["Gender"] == 0,
        "gender = 1": X_ev["Gender"] == 1,
        "scholarship": X_ev["Scholarship holder"] == 1,
        "evening classes": X_ev["Daytime/evening attendance"] == 0,
    }
    for g, m in groups.items():
        if m.sum() < 20:          # too few students to say anything
            continue
        record("sub-group", g, evaluate(pipe, X_ev[m], y_ev[m], thr))

    t = pd.DataFrame(rows)
    t.round(4).to_csv(TABLE_DIR / "exp5_robustness.csv", index=False)
    cols = ["test", "level", "n", "auc", "recall", "precision", "alert_rate",
            "mean_prob", "true_rate"]
    print("\n" + t[cols].round(3).to_string(index=False))

    fig, axes = plt.subplots(1, 2, figsize=(13, 4.5))
    clean_auc = t.loc[0, "auc"]
    for ax, test, xl in [(axes[0], "missing values", "share of missing cells"),
                         (axes[1], "noise (numeric)", "noise level")]:
        d = t[t["test"] == test]
        ax.plot(d["level"], d["auc"], "o-", color="crimson", label="ROC-AUC")
        ax.plot(d["level"], d["recall"], "s-", color="steelblue", label="recall @ threshold")
        ax.axhline(clean_auc, ls="--", color="black", label=f"clean AUC ({clean_auc:.3f})")
        ax.set_xlabel(xl)
        ax.set_ylim(0.4, 1.0)
        ax.set_title(f"Robustness: {test}")
        ax.legend()
    plt.tight_layout()
    plt.savefig(FIG_DIR / "exp5_robustness.png", dpi=150)
    plt.close()
    print("\nSaved: reports/tables/exp5_robustness.csv, reports/figures/exp5_robustness.png")
