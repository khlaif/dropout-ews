"""Experiment 2: ALL features vs a SELECTED SUBSET vs PCA.

- Selection: mutual information (SelectKBest) on the encoded columns,
  fitted inside each CV training fold.
- PCA: keep the first n principal components, also fitted inside the folds.
Models: Logistic Regression (selected model) and KNN (distance-based,
expected to gain most from fewer dimensions).
Run from the project root:   python src/exp2_features.py
"""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
from sklearn.decomposition import PCA
from sklearn.feature_selection import SelectKBest, mutual_info_classif
from sklearn.model_selection import StratifiedKFold, cross_val_score
from sklearn.pipeline import Pipeline

import models  # noqa: F401
from config import SEED, ENROLLMENT_FEATURES, FIG_DIR, TABLE_DIR
from models import tuned_models
from preprocessing import build_preprocessor, load_train
from experiment_log import log

CV = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)
K_VALUES = [5, 10, 20, 30, 50]
PCA_VALUES = [2, 5, 10, 20, 30, 50]


def mi(X, y):
    return mutual_info_classif(X, y, random_state=SEED)


def score(step, model, X, y):
    steps = [("prep", build_preprocessor())]
    if step is not None:
        steps.append(("reduce", step))
    steps.append(("model", model))
    s = cross_val_score(Pipeline(steps), X, y, cv=CV, scoring="roc_auc", n_jobs=-1)
    return s.mean(), s.std()


def top_features(X, y, n=15):
    """For the report: which encoded columns carry most information?"""
    prep = build_preprocessor()
    A = prep.fit_transform(X)
    names = [c.split("__", 1)[1] for c in prep.get_feature_names_out()]
    t = pd.DataFrame({"column": names, "mutual_info": mi(A, y)})
    t = t.sort_values("mutual_info", ascending=False)
    t.round(4).to_csv(TABLE_DIR / "exp2_mutual_info.csv", index=False)
    print(f"\nTop {n} encoded columns by mutual information "
          f"(out of {len(t)} after one-hot):")
    print(t.head(n).round(4).to_string(index=False))
    return A.shape[1]


if __name__ == "__main__":
    X, y = load_train(ENROLLMENT_FEATURES)
    n_cols = top_features(X, y)
    all_models = tuned_models()
    chosen = {"Logistic Regression": all_models["Logistic Regression"],
              "KNN": all_models["KNN"]}

    rows = []
    for name, model in chosen.items():
        m, s = score(None, model, X, y)
        rows.append({"model": name, "method": "all", "n": n_cols, "auc": m, "std": s})
        for k in K_VALUES:
            m, s = score(SelectKBest(mi, k=k), model, X, y)
            rows.append({"model": name, "method": "select", "n": k, "auc": m, "std": s})
        for c in PCA_VALUES:
            m, s = score(PCA(n_components=c, random_state=SEED), model, X, y)
            rows.append({"model": name, "method": "pca", "n": c, "auc": m, "std": s})
        print(f"  done: {name}")
    t = pd.DataFrame(rows)
    t.round(4).to_csv(TABLE_DIR / "exp2_features.csv", index=False)
    for _, r in t.iterrows():
        log("E2 features", f"{r['model']} | {r['method']} | n={r['n']}",
            {"val_auc": r["auc"], "val_auc_std": r["std"]})

    print("\nCV ROC-AUC (n = number of columns/components given to the model):")
    print(t.pivot_table(index=["method", "n"], columns="model", values="auc")
           .round(3).to_string())

    fig, axes = plt.subplots(1, 2, figsize=(13, 5), sharey=True)
    for ax, name in zip(axes, chosen):
        d = t[t["model"] == name]
        base = d[d["method"] == "all"]["auc"].iloc[0]
        for method, color in [("select", "steelblue"), ("pca", "darkorange")]:
            dd = d[d["method"] == method]
            ax.errorbar(dd["n"], dd["auc"], yerr=dd["std"], marker="o",
                        color=color, capsize=3,
                        label="mutual-info selection" if method == "select" else "PCA")
        ax.axhline(base, color="black", ls="--", label=f"all {n_cols} columns ({base:.3f})")
        ax.set_title(name)
        ax.set_xlabel("number of columns / components kept")
        ax.legend()
    axes[0].set_ylabel("5-fold CV ROC-AUC")
    plt.tight_layout()
    plt.savefig(FIG_DIR / "exp2_features.png", dpi=150)
    plt.close()
    print("\nSaved: reports/tables/exp2_*.csv, reports/figures/exp2_features.png")
