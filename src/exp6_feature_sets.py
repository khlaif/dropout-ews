"""Experiment 6 (extra): which information is the model allowed to use?

A  enrollment features (main model, decision at enrollment)
B  A without the timing-suspect columns (Tuition fees up to date, Debtor)
C  A + 1st-semester results  (decision after the 1st semester)
D  A + 1st + 2nd semester     (LEAKY: not available at decision time)
Run from the project root:   python src/exp6_feature_sets.py
"""
import pandas as pd
from sklearn.metrics import (average_precision_score, recall_score,
                             precision_score, roc_auc_score)
from sklearn.model_selection import StratifiedKFold, cross_val_predict

import models  # noqa: F401
from config import (SEED, CATEGORICAL, BINARY, NUMERIC, SEM1, SEM2, SUSPECT,
                    TABLE_DIR, TRAIN_CSV, BINARY_TARGET)
from models import tuned_models, make_pipeline
from experiment_log import log

CV = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)
SETS = {
    "A enrollment (main)": (NUMERIC, BINARY),
    "B no fees/debtor": (NUMERIC, [b for b in BINARY if b not in SUSPECT]),
    "C + 1st semester": (NUMERIC + SEM1, BINARY),
    "D + both semesters (leaky)": (NUMERIC + SEM1 + SEM2, BINARY),
}

if __name__ == "__main__":
    df = pd.read_csv(TRAIN_CSV)
    y = df[BINARY_TARGET]
    rows = []
    for model_name in ["Logistic Regression", "Random Forest"]:
        model = tuned_models()[model_name]
        for set_name, (num, binr) in SETS.items():
            X = df[CATEGORICAL + binr + num]
            pipe = make_pipeline(model, numeric=num, binary=binr)
            p = cross_val_predict(pipe, X, y, cv=CV, method="predict_proba",
                                  n_jobs=-1)[:, 1]
            yhat = (p >= 0.5).astype(int)
            r = {"model": model_name, "feature_set": set_name,
                 "n_features": X.shape[1], "roc_auc": roc_auc_score(y, p),
                 "pr_auc": average_precision_score(y, p),
                 "recall@0.5": recall_score(y, yhat),
                 "precision@0.5": precision_score(y, yhat)}
            rows.append(r)
            log("E6 feature sets", f"{model_name} | {set_name}",
                {k: r[k] for k in ["roc_auc", "pr_auc", "recall@0.5", "precision@0.5"]})
        print(f"  done: {model_name}")
    t = pd.DataFrame(rows)
    t.round(4).to_csv(TABLE_DIR / "exp6_feature_sets.csv", index=False)
    print("\n" + t.round(3).to_string(index=False))
    print("\nSaved: reports/tables/exp6_feature_sets.csv")
