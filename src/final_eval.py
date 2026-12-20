"""Step 12: FINAL evaluation on the held-out TEST set. Run this ONCE.

1. Train the chosen pipeline (Logistic Regression, settings from
   best_params.json) on the WHOLE training set (23 enrollment features).
2. Read the decision threshold from decision.json (chosen in Experiment 4).
3. Score test.csv once: precision, recall, F1, ROC-AUC, PR-AUC, confusion
   matrix, cost = 5*FN + 1*FP. Same for the baseline(s).
4. Compare with the cross-validation (out-of-fold) results of Experiment 4.
5. Calibration curve + Brier score: is a score of 0.30 really a 30% risk?
6. Save test predictions (so later steps never reopen test.csv) and the model.

Nothing here is tuned on the test set: every choice was fixed before.
Run from the project root:   python src/final_eval.py
"""
import json
import sys

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.calibration import CalibrationDisplay, calibration_curve
from sklearn.metrics import (average_precision_score, brier_score_loss,
                             confusion_matrix, f1_score, precision_score,
                             recall_score, roc_auc_score)

import models  # noqa: F401  (also silences the FutureWarning)
from config import (BINARY_TARGET, ENROLLMENT_FEATURES, FIG_DIR, ROOT,
                    TABLE_DIR, TEST_CSV)
from experiment_log import log
from models import make_pipeline, tuned_models
from preprocessing import load_train

MODEL_DIR = ROOT / "models"
MODEL_PATH = MODEL_DIR / "final_model.joblib"
PRED_CSV = ROOT / "reports" / "test_predictions.csv"
METRICS_CSV = TABLE_DIR / "final_test_metrics.csv"
COMPARE_CSV = TABLE_DIR / "final_test_vs_cv.csv"
CALIB_CSV = TABLE_DIR / "final_calibration_bins.csv"
CALIB_PNG = FIG_DIR / "final_calibration.png"


def metrics_at(y, s, t, cost_fn, cost_fp):
    yhat = (s >= t).astype(int)
    tn, fp, fn, tp = confusion_matrix(y, yhat, labels=[0, 1]).ravel()
    return {"precision": precision_score(y, yhat, zero_division=0),
            "recall": recall_score(y, yhat, zero_division=0),
            "f1": f1_score(y, yhat, zero_division=0),
            # a constant score has no ranking -> AUC 0.5, PR-AUC = base rate
            "roc_auc": roc_auc_score(y, s), "pr_auc": average_precision_score(y, s),
            "TP": int(tp), "FP": int(fp), "FN": int(fn), "TN": int(tn),
            "cost": int(cost_fn * fn + cost_fp * fp),
            "alert_rate": float(yhat.mean())}


if __name__ == "__main__":
    # --- Guard: the test set may be used ONCE. -----------------------------
    if PRED_CSV.exists() and "--force" not in sys.argv:
        sys.exit(f"STOP: {PRED_CSV.name} already exists -> the test set was already "
                 "used. Use the saved predictions instead of re-evaluating.")

    # --- Decision fixed in Experiment 4 (never hard-coded here) ------------
    with open(TABLE_DIR / "decision.json") as f:
        decision = json.load(f)
    MODEL_NAME = decision["model"]
    THR, COST_FN, COST_FP = decision["threshold"], decision["cost_fn"], decision["cost_fp"]
    assert MODEL_NAME == "Logistic Regression", f"unexpected model: {MODEL_NAME}"
    print(f"Decision: {MODEL_NAME}, threshold = {THR}, cost = {COST_FN}*FN + {COST_FP}*FP")

    # --- 1. Fit on the WHOLE training set -----------------------------------
    X_train, y_train = load_train(ENROLLMENT_FEATURES)
    pipe = make_pipeline(tuned_models()[MODEL_NAME]).fit(X_train, y_train)
    baseline = make_pipeline(tuned_models()["Baseline (majority)"]).fit(X_train, y_train)
    print(f"Trained on {len(X_train)} training students, {len(ENROLLMENT_FEATURES)} features")

    # --- 2. Open the test set: the one and only time ------------------------
    test = pd.read_csv(TEST_CSV)
    X_test, y_test = test[ENROLLMENT_FEATURES], test[BINARY_TARGET].to_numpy()
    s_test = pipe.predict_proba(X_test)[:, 1]
    s_base = baseline.predict_proba(X_test)[:, 1]          # always 0 (majority = stay)
    s_all = np.ones(len(y_test))                            # reference: alert everyone
    print(f"Test set: {len(y_test)} students, dropout rate = {y_test.mean():.3f}")

    # --- 3. Test metrics ----------------------------------------------------
    rows = [{"model": f"{MODEL_NAME} (t={THR})", **metrics_at(y_test, s_test, THR, COST_FN, COST_FP)},
            {"model": f"{MODEL_NAME} (t=0.5)", **metrics_at(y_test, s_test, 0.5, COST_FN, COST_FP)},
            {"model": "Baseline (majority)", **metrics_at(y_test, s_base, THR, COST_FN, COST_FP)},
            {"model": "Reference: alert everyone", **metrics_at(y_test, s_all, THR, COST_FN, COST_FP)}]
    test_table = pd.DataFrame(rows)
    test_table.round(4).to_csv(METRICS_CSV, index=False)
    print("\nTEST results:")
    print(test_table.round(3).to_string(index=False))
    for r in rows:
        log("FINAL test", r["model"],
            {k: r[k] for k in ["precision", "recall", "f1", "roc_auc", "pr_auc",
                               "TP", "FP", "FN", "TN", "cost", "alert_rate"]})

    # --- 4. Test vs cross-validation (Experiment 4, out-of-fold on train) ---
    # Read from Experiment 4's saved tables; counts differ in size
    # (train 3539 vs test 885), so compare rates and cost PER STUDENT.
    scan = pd.read_csv(TABLE_DIR / "exp4_threshold_scan.csv")
    cv_t = scan.loc[(scan["threshold"] - THR).abs().idxmin()]
    cv_auc = pd.read_csv(TABLE_DIR / "exp4_metrics_default_threshold.csv")
    cv_auc = cv_auc[cv_auc["model"] == MODEL_NAME].iloc[0]
    n_cv = int(cv_t[["TP", "FP", "FN", "TN"]].sum())
    te = rows[0]
    compare = pd.DataFrame({
        "metric": ["ROC-AUC", "PR-AUC", "precision", "recall", "F1",
                   "alert rate", "FN per 100 students", "FP per 100 students",
                   "cost per student"],
        "cv_oof_train": [cv_auc["roc_auc"], cv_auc["pr_auc"], cv_t["precision"],
                         cv_t["recall"], cv_t["f1"], (cv_t["TP"] + cv_t["FP"]) / n_cv,
                         100 * cv_t["FN"] / n_cv, 100 * cv_t["FP"] / n_cv,
                         cv_t["cost"] / n_cv],
        "test": [te["roc_auc"], te["pr_auc"], te["precision"], te["recall"], te["f1"],
                 te["alert_rate"], 100 * te["FN"] / len(y_test),
                 100 * te["FP"] / len(y_test), te["cost"] / len(y_test)],
    })
    compare["diff (test - cv)"] = compare["test"] - compare["cv_oof_train"]
    compare.round(4).to_csv(COMPARE_CSV, index=False)
    print(f"\nTEST vs CV (Experiment 4, out-of-fold, threshold {THR}):")
    print(compare.round(3).to_string(index=False))
    print("Note: CV std of ROC-AUC across folds was about 0.005 (Experiment 3).")

    # --- 5. Calibration -----------------------------------------------------
    brier = brier_score_loss(y_test, s_test)
    # reference: always predict the training dropout rate (no information)
    brier_ref = brier_score_loss(y_test, np.full(len(y_test), y_train.mean()))
    frac_pos, mean_pred = calibration_curve(y_test, s_test, n_bins=10, strategy="uniform")
    # same binning rule as calibration_curve (searchsorted on the inner edges)
    counts = np.bincount(np.searchsorted(np.linspace(0, 1, 11)[1:-1], s_test), minlength=10)
    bins = pd.DataFrame({"mean_score": mean_pred, "observed_dropout_rate": frac_pos,
                         "n": counts[counts > 0]})
    bins["gap (observed - score)"] = bins["observed_dropout_rate"] - bins["mean_score"]
    bins.round(4).to_csv(CALIB_CSV, index=False)
    print(f"\nBrier score = {brier:.4f}  (no-skill reference = {brier_ref:.4f}; lower is better)")
    print("Calibration bins (10 equal-width bins; few students per bin -> noisy):")
    print(bins.round(3).to_string(index=False))
    log("FINAL test", f"{MODEL_NAME} | calibration",
        {"brier": brier, "brier_no_skill": brier_ref})

    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    CalibrationDisplay.from_predictions(y_test, s_test, n_bins=10, strategy="uniform",
                                        name=MODEL_NAME, ax=axes[0])
    axes[0].axvline(THR, ls="--", color="gray", label=f"threshold {THR}")
    axes[0].set_title(f"Calibration on TEST (Brier = {brier:.3f})")
    axes[0].legend(loc="upper left")
    axes[1].hist([s_test[y_test == 0], s_test[y_test == 1]], bins=20, stacked=True,
                 label=["stayed", "dropped out"], color=["steelblue", "crimson"])
    axes[1].axvline(THR, ls="--", color="black", label=f"threshold {THR}")
    axes[1].set(xlabel="Predicted score", ylabel="Students", title="Score distribution on TEST")
    axes[1].legend()
    plt.tight_layout()
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    plt.savefig(CALIB_PNG, dpi=150)
    plt.close()

    # --- 6. Save predictions and the model ----------------------------------
    # test.csv was written with index=False, so "row" = row number in test.csv.
    pd.DataFrame({"row": np.arange(len(y_test)), "y_true": y_test,
                  "score": s_test.round(6), "prediction": (s_test >= THR).astype(int)}
                 ).to_csv(PRED_CSV, index=False)
    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    joblib.dump(pipe, MODEL_PATH)
    print(f"\nSaved: {PRED_CSV.relative_to(ROOT)}, {MODEL_PATH.relative_to(ROOT)},")
    print(f"       {CALIB_PNG.relative_to(ROOT)}, reports/tables/final_*.csv")
