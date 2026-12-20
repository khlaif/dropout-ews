"""Experiment 4: compare metrics + confusion matrices, then choose a
decision THRESHOLD from validation predictions and the cost of errors.

Validation predictions = out-of-fold (OOF) predictions: every training
student is scored by a model that did NOT see that student (5-fold CV).
The test set is still untouched.

Cost of errors (decided with the user of the system, see README):
    missing a dropout (FN) costs 5, an unnecessary alert (FP) costs 1.
Run from the project root:   python src/exp4_threshold.py
"""
import json
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import (ConfusionMatrixDisplay, average_precision_score,
                             confusion_matrix, f1_score, precision_score,
                             recall_score, roc_auc_score, roc_curve,
                             precision_recall_curve)
from sklearn.model_selection import StratifiedKFold, cross_val_predict

import models  # noqa: F401  (also silences the FutureWarning)
from config import SEED, ENROLLMENT_FEATURES, FIG_DIR, TABLE_DIR
from models import tuned_models, make_pipeline
from preprocessing import load_train
from experiment_log import log

COST_FN, COST_FP = 5, 1
CV = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)


def oof_scores(model, X, y):
    """Out-of-fold score for every training row (+ the default threshold)."""
    pipe = make_pipeline(model)
    if hasattr(model, "predict_proba"):
        s = cross_val_predict(pipe, X, y, cv=CV, method="predict_proba", n_jobs=-1)[:, 1]
        return s, 0.5
    # SVC without probability=True gives a signed distance to the boundary
    s = cross_val_predict(pipe, X, y, cv=CV, method="decision_function", n_jobs=-1)
    return s, 0.0


def metrics_at(y, s, t):
    yhat = (s >= t).astype(int)
    tn, fp, fn, tp = confusion_matrix(y, yhat, labels=[0, 1]).ravel()
    return {"precision": precision_score(y, yhat, zero_division=0),
            "recall": recall_score(y, yhat), "f1": f1_score(y, yhat),
            "TP": tp, "FP": fp, "FN": fn, "TN": tn,
            "cost": COST_FN * fn + COST_FP * fp}


def compare_models(X, y):
    rows, scores = [], {}
    for name, model in tuned_models().items():
        s, t0 = oof_scores(model, X, y)
        scores[name] = s
        m = metrics_at(y, s, t0)
        m.update({"model": name, "roc_auc": roc_auc_score(y, s),
                  "pr_auc": average_precision_score(y, s)})
        rows.append(m)
        log("E4 metrics @ default threshold", name,
            {k: m[k] for k in ["precision", "recall", "f1", "roc_auc", "pr_auc", "cost"]})
    t = pd.DataFrame(rows)[["model", "precision", "recall", "f1", "roc_auc",
                            "pr_auc", "TP", "FP", "FN", "TN", "cost"]]
    t.round(4).to_csv(TABLE_DIR / "exp4_metrics_default_threshold.csv", index=False)
    print("Metrics at the DEFAULT threshold (out-of-fold, training set):")
    print(t.round(3).to_string(index=False))
    return t, scores


def plot_curves(y, scores):
    fig, axes = plt.subplots(1, 2, figsize=(13, 5))
    for name, s in scores.items():
        if name.startswith("Baseline"):
            continue
        fpr, tpr, _ = roc_curve(y, s)
        axes[0].plot(fpr, tpr, label=f"{name} ({roc_auc_score(y, s):.3f})")
        p, r, _ = precision_recall_curve(y, s)
        axes[1].plot(r, p, label=f"{name} ({average_precision_score(y, s):.3f})")
    axes[0].plot([0, 1], [0, 1], "k:", label="random")
    axes[0].set(xlabel="False positive rate", ylabel="True positive rate (recall)",
                title="ROC curves (AUC)")
    axes[1].axhline(y.mean(), color="k", ls=":", label=f"random ({y.mean():.2f})")
    axes[1].set(xlabel="Recall", ylabel="Precision", title="Precision-Recall curves (AP)")
    for ax in axes:
        ax.legend(fontsize=8)
    plt.tight_layout()
    plt.savefig(FIG_DIR / "exp4_roc_pr_curves.png", dpi=150)
    plt.close()


def choose_threshold(name, y, s):
    thresholds = np.round(np.arange(0.05, 0.951, 0.01), 2)
    rows = [{"threshold": t, **metrics_at(y, s, t)} for t in thresholds]
    t = pd.DataFrame(rows)
    t.round(4).to_csv(TABLE_DIR / "exp4_threshold_scan.csv", index=False)

    best_cost = t.loc[t["cost"].idxmin()]
    best_f1 = t.loc[t["f1"].idxmax()]
    default = t.loc[(t["threshold"] - 0.5).abs().idxmin()]

    fig, ax1 = plt.subplots(figsize=(9, 5))
    ax1.plot(t["threshold"], t["cost"], color="black", label=f"cost = {COST_FN}·FN + {COST_FP}·FP")
    ax1.set_xlabel("Decision threshold")
    ax1.set_ylabel("Total cost (training OOF)")
    ax2 = ax1.twinx()
    ax2.plot(t["threshold"], t["precision"], color="steelblue", label="precision")
    ax2.plot(t["threshold"], t["recall"], color="crimson", label="recall")
    ax2.set_ylabel("Precision / Recall")
    ax1.axvline(best_cost["threshold"], ls="--", color="black")
    ax1.axvline(0.5, ls=":", color="gray")
    lines = ax1.get_legend_handles_labels()[0] + ax2.get_legend_handles_labels()[0]
    labels = ax1.get_legend_handles_labels()[1] + ax2.get_legend_handles_labels()[1]
    ax1.legend(lines, labels, loc="upper center")
    ax1.set_title(f"{name}: chosen threshold = {best_cost['threshold']:.2f}")
    plt.tight_layout()
    plt.savefig(FIG_DIR / "exp4_threshold_cost.png", dpi=150)
    plt.close()

    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    for ax, thr, title in [(axes[0], 0.5, "default threshold 0.50"),
                           (axes[1], best_cost["threshold"],
                            f"cost-based threshold {best_cost['threshold']:.2f}")]:
        cm = confusion_matrix(y, (s >= thr).astype(int))
        ConfusionMatrixDisplay(cm, display_labels=["stay", "dropout"]).plot(
            ax=ax, colorbar=False, cmap="Blues")
        ax.set_title(title)
    plt.tight_layout()
    plt.savefig(FIG_DIR / "exp4_confusion_matrices.png", dpi=150)
    plt.close()

    print(f"\nThreshold choice for {name} (out-of-fold training predictions):")
    cols = ["threshold", "precision", "recall", "f1", "TP", "FP", "FN", "TN", "cost"]
    summary = pd.DataFrame([default, best_f1, best_cost])[cols]
    summary.insert(0, "rule", ["default 0.50", "max F1", f"min cost ({COST_FN}:{COST_FP})"])
    print(summary.round(3).to_string(index=False))

    print("\nSensitivity: how the best threshold moves with the cost ratio FN:FP")
    for ratio in [1, 2, 3, 5, 8, 10]:
        c = ratio * t["FN"] + t["FP"]
        r = t.loc[c.idxmin()]
        print(f"   FN cost = {ratio:>2} x FP -> threshold {r['threshold']:.2f} "
              f"(recall {r['recall']:.2f}, precision {r['precision']:.2f})")

    for _, r in summary.iterrows():
        log("E4 threshold", f"{name} | {r['rule']} | t={r['threshold']:.2f}",
            {k: r[k] for k in ["precision", "recall", "f1", "cost"]})
    return float(best_cost["threshold"])


if __name__ == "__main__":
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    X, y = load_train(ENROLLMENT_FEATURES)
    table, scores = compare_models(X, y)
    plot_curves(y, scores)

    # Selected model: highest ROC-AUC among models that give probabilities.
    candidates = table[~table["model"].str.startswith(("Baseline", "SVM"))]
    chosen = candidates.sort_values("roc_auc", ascending=False).iloc[0]["model"]
    print(f"\nSelected model (highest OOF ROC-AUC with probability output): {chosen}")
    thr = choose_threshold(chosen, y, scores[chosen])

    with open(TABLE_DIR / "decision.json", "w") as f:
        json.dump({"model": chosen, "threshold": thr,
                   "cost_fn": COST_FN, "cost_fp": COST_FP}, f, indent=2)
    print("\nSaved: reports/tables/decision.json, exp4_*.csv and reports/figures/exp4_*.png")
