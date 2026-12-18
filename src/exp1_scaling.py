"""Experiment 1: RAW vs SCALED numeric features.

Hypothesis: distance-based models (KNN, SVM-RBF) and Logistic Regression
change a lot; the Decision Tree does not (it only compares a feature with a
threshold, so the unit of the feature does not matter).

Run from the project root:   python src/exp1_scaling.py
"""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold, cross_validate
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier

from config import SEED, ENROLLMENT_FEATURES, NUMERIC, FIG_DIR, TABLE_DIR
from preprocessing import build_preprocessor, load_train
from experiment_log import log

MODELS = {
    "KNN (k=5)": KNeighborsClassifier(n_neighbors=5),
    "SVM (RBF)": SVC(kernel="rbf", random_state=SEED),
    "Logistic Regression": LogisticRegression(max_iter=5000),
    "Decision Tree (control)": DecisionTreeClassifier(max_depth=5, random_state=SEED),
}


def distance_share(X):
    """WHY scaling matters: which features dominate the Euclidean distance?
    Average squared difference per column over random pairs of students."""
    rng = np.random.default_rng(SEED)
    rows = []
    for scale in [False, True]:
        prep = build_preprocessor(scale=scale)
        A = prep.fit_transform(X)
        names = prep.get_feature_names_out()
        i, j = rng.integers(0, len(A), 3000), rng.integers(0, len(A), 3000)
        contrib = ((A[i] - A[j]) ** 2).mean(axis=0)
        share = contrib / contrib.sum()
        for n, s in zip(names, share):
            group = n.split("__")[0]
            rows.append({"scaled": scale, "column": n.split("__")[1],
                         "group": group, "share": s})
    t = pd.DataFrame(rows)
    by_group = t.groupby(["scaled", "group"])["share"].sum().unstack().round(3)
    print("\nShare of the squared distance coming from each feature group:")
    print(by_group.rename(index={False: "raw", True: "scaled"}).to_string())
    top_raw = (t[~t["scaled"]].sort_values("share", ascending=False).head(3))
    print("\nIn RAW data, the top 3 columns produce "
          f"{top_raw['share'].sum():.0%} of the distance:")
    for _, r in top_raw.iterrows():
        print(f"   {r['column']:35s} {r['share']:.1%}")


def run():
    X, y = load_train(ENROLLMENT_FEATURES)
    print("Numeric feature ranges (raw):")
    print(X[NUMERIC].agg(["min", "max", "std"]).T.round(2).to_string())
    distance_share(X)

    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)
    rows = []
    for name, model in MODELS.items():
        for scale in [False, True]:
            pipe = Pipeline([("prep", build_preprocessor(scale=scale)),
                             ("model", model)])
            r = cross_validate(pipe, X, y, cv=cv, n_jobs=-1,
                               scoring=["roc_auc", "f1", "recall"])
            res = {"model": name, "features": "scaled" if scale else "raw",
                   "roc_auc": r["test_roc_auc"].mean(),
                   "roc_auc_std": r["test_roc_auc"].std(),
                   "f1": r["test_f1"].mean(), "recall": r["test_recall"].mean()}
            rows.append(res)
            log("E1 scaling", f"{name} | {res['features']}",
                {k: res[k] for k in ["roc_auc", "f1", "recall"]})
    t = pd.DataFrame(rows)
    TABLE_DIR.mkdir(parents=True, exist_ok=True)
    t.round(4).to_csv(TABLE_DIR / "exp1_scaling.csv", index=False)

    wide = t.pivot(index="model", columns="features", values="roc_auc")
    wide["change"] = wide["scaled"] - wide["raw"]
    print("\nCV ROC-AUC, raw vs scaled:\n", wide.round(3).to_string())

    ax = wide[["raw", "scaled"]].plot.bar(figsize=(9, 5), color=["gray", "steelblue"])
    ax.set_ylim(0.5, 0.9)
    ax.set_ylabel("5-fold CV ROC-AUC")
    ax.set_title("Experiment 1: raw vs scaled numeric features")
    ax.tick_params(axis="x", rotation=15)
    plt.tight_layout()
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    plt.savefig(FIG_DIR / "exp1_scaling.png", dpi=150)
    plt.close()
    print("\nSaved: reports/tables/exp1_scaling.csv, reports/figures/exp1_scaling.png")


if __name__ == "__main__":
    run()