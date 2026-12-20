"""Experiment 8 (extra, for the fairness discussion): what if the model is
NOT allowed to use Gender?

Same Logistic Regression (settings from best_params.json), same 5-fold CV
as Experiment 4, TRAINING set only. The test set is NOT used, and the final
model does NOT change - this is evidence for the report.

Compared, from out-of-fold predictions:
  ROC-AUC / PR-AUC (overall, and paired per fold), cost 5*FN + 1*FP at the
  chosen threshold (decision.json), and per gender: false-alarm rate (FPR),
  recall, alert rate. Gender: 1 = male, 0 = female.
Run from the project root:   python src/exp8_no_gender.py
"""
import numpy as np
import pandas as pd
from sklearn.metrics import (average_precision_score, confusion_matrix,
                             roc_auc_score)
from sklearn.model_selection import StratifiedKFold, cross_val_predict

import models  # noqa: F401  (also silences the FutureWarning)
from config import BINARY, ENROLLMENT_FEATURES, SEED, TABLE_DIR
from experiment_log import log
from final_model import load_decision
from models import make_pipeline, tuned_models
from preprocessing import load_train

CV = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)   # as in Exp. 4
EXP = "E8 no gender (CV)"


def rates(y, yhat):
    tn, fp, fn, tp = confusion_matrix(y, yhat, labels=[0, 1]).ravel()
    return {"recall": tp / (tp + fn), "fpr": fp / (fp + tn),
            "alert_rate": yhat.mean(), "FN": int(fn), "FP": int(fp)}


if __name__ == "__main__":
    d = load_decision()
    THR, C_FN, C_FP = d["threshold"], d["cost_fn"], d["cost_fp"]
    X, y = load_train(ENROLLMENT_FEATURES)        # Gender stays in X for the group split
    y = y.to_numpy()
    male = X["Gender"].to_numpy() == 1

    variants = {
        "with Gender (final model)": {},
        "without Gender": {"binary": [b for b in BINARY if b != "Gender"]},
    }
    scores, rows = {}, []
    for name, prep in variants.items():
        # columns not listed in the preprocessor are dropped -> Gender unseen
        pipe = make_pipeline(tuned_models()[d["model"]], **prep)
        s = cross_val_predict(pipe, X, y, cv=CV, method="predict_proba", n_jobs=-1)[:, 1]
        scores[name] = s
        yhat = (s >= THR).astype(int)
        all_ = rates(y, yhat)
        row = {"variant": name, "roc_auc": roc_auc_score(y, s),
               "pr_auc": average_precision_score(y, s),
               "cost": C_FN * all_["FN"] + C_FP * all_["FP"], **all_}
        for g, m in [("female", ~male), ("male", male)]:
            r = rates(y[m], yhat[m])
            row.update({f"{g}_{k}": r[k] for k in ["fpr", "recall", "alert_rate"]})
        row["fpr_gap_male_minus_female"] = row["male_fpr"] - row["female_fpr"]
        rows.append(row)
        log(EXP, f"{name} | t={THR}",
            {k: row[k] for k in ["roc_auc", "pr_auc", "cost", "recall", "fpr",
                                 "female_fpr", "male_fpr", "female_recall",
                                 "male_recall"]})

    t = pd.DataFrame(rows)
    t.round(4).to_csv(TABLE_DIR / "exp8_no_gender.csv", index=False)

    # Paired comparison per fold (same students in both variants)
    diffs = []
    for _, idx in CV.split(X, y):
        a = roc_auc_score(y[idx], scores["with Gender (final model)"][idx])
        b = roc_auc_score(y[idx], scores["without Gender"][idx])
        diffs.append(b - a)
    diffs = np.array(diffs)
    log(EXP, "paired AUC difference (without - with)",
        {"mean": diffs.mean(), "std": diffs.std()})

    pd.set_option("display.width", 200)
    print(f"Experiment 8: Logistic Regression with vs without Gender "
          f"(5-fold OOF on train, threshold {THR}, cost {C_FN}*FN + {C_FP}*FP)\n")
    print(t[["variant", "roc_auc", "pr_auc", "cost", "FN", "FP", "recall", "fpr",
             "alert_rate"]].round(3).to_string(index=False))
    print("\nPer gender (1 = male, 0 = female):")
    print(t[["variant", "female_fpr", "male_fpr", "fpr_gap_male_minus_female",
             "female_recall", "male_recall", "female_alert_rate",
             "male_alert_rate"]].round(3).to_string(index=False))
    print(f"\nPaired AUC difference per fold (without - with): "
          f"{diffs.mean():+.4f} +/- {diffs.std():.4f}  ({np.round(diffs, 4)})")
    print(f"Actual dropout rate: female {y[~male].mean():.3f}, male {y[male].mean():.3f}")
    print("\nSaved: reports/tables/exp8_no_gender.csv  (final model unchanged)")
