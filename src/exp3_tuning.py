"""Experiment 3: hyper-parameter tuning with cross-validation, and
under-/over-fitting shown with TRAIN vs VALIDATION curves.

Part A: validation curves (one parameter at a time)
   - KNN: number of neighbours k
   - Decision Tree: max_depth
Part B: grid search for every model -> best settings saved for later steps.

Metric: ROC-AUC (does not depend on the decision threshold, which we choose
later in Experiment 4).
Run from the project root:   python src/exp3_tuning.py
"""
import json
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GridSearchCV, StratifiedKFold, validation_curve
from sklearn.naive_bayes import GaussianNB
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier

from config import SEED, ENROLLMENT_FEATURES, FIG_DIR, TABLE_DIR
from preprocessing import build_preprocessor, load_train
from experiment_log import log

CV = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)


def pipe(model):
    return Pipeline([("prep", build_preprocessor()), ("model", model)])


# ---------------------------------------------------------------- Part A ----
def curve(X, y, model, param, values, label, xlabel, fname, log_x=False):
    tr, va = validation_curve(pipe(model), X, y, param_name=f"model__{param}",
                              param_range=values, cv=CV, scoring="roc_auc",
                              n_jobs=-1)
    tr_m, va_m, va_s = tr.mean(1), va.mean(1), va.std(1)
    x = np.arange(len(values)) if not log_x else values
    fig, ax = plt.subplots(figsize=(8, 5))
    ax.plot(x, tr_m, "o-", color="gray", label="train")
    ax.plot(x, va_m, "o-", color="crimson", label="validation")
    ax.fill_between(x, va_m - va_s, va_m + va_s, color="crimson", alpha=0.15)
    best = int(np.argmax(va_m))
    ax.axvline(x[best], ls="--", color="black",
               label=f"best = {values[best]} (val AUC {va_m[best]:.3f})")
    if not log_x:
        ax.set_xticks(x)
        ax.set_xticklabels([str(v) for v in values])
    else:
        ax.set_xscale("log")
    ax.set_xlabel(xlabel)
    ax.set_ylabel("ROC-AUC (5-fold CV)")
    ax.set_title(label)
    ax.legend()
    plt.tight_layout()
    plt.savefig(FIG_DIR / fname, dpi=150)
    plt.close()

    print(f"\n{label}")
    print(f"  {param:>12} {'train':>7} {'val':>7} {'gap':>7}")
    for v, a, b in zip(values, tr_m, va_m):
        print(f"  {str(v):>12} {a:>7.3f} {b:>7.3f} {a - b:>7.3f}")
        log("E3 validation curve", f"{label} | {param}={v}",
            {"train_auc": a, "val_auc": b})
    return values[best]


# ---------------------------------------------------------------- Part B ----
GRIDS = {
    "KNN": (KNeighborsClassifier(),
            {"n_neighbors": [5, 15, 31, 51, 75, 101], "weights": ["uniform", "distance"]}),
    "Naive Bayes": (GaussianNB(),
            {"var_smoothing": [1e-9, 1e-6, 1e-3, 1e-2, 1e-1]}),
    "Decision Tree": (DecisionTreeClassifier(random_state=SEED),
            {"max_depth": [3, 4, 5, 6, 8, 10], "min_samples_leaf": [1, 10, 30, 60]}),
    "Random Forest": (RandomForestClassifier(n_estimators=200, random_state=SEED, n_jobs=1),
            {"max_depth": [5, 10, 20, None], "min_samples_leaf": [1, 5, 15],
             "max_features": ["sqrt", 0.3]}),
    "Logistic Regression": (LogisticRegression(max_iter=5000),
            {"C": [0.001, 0.01, 0.1, 1, 10]}),
    "SVM (RBF)": (SVC(kernel="rbf", random_state=SEED),
            {"C": [0.1, 1, 10], "gamma": ["scale", 0.01, 0.1]}),
}


def grid_search_all(X, y):
    rows, best_params = [], {}
    for name, (model, grid) in GRIDS.items():
        gs = GridSearchCV(pipe(model), {f"model__{k}": v for k, v in grid.items()},
                          cv=CV, scoring="roc_auc", n_jobs=-1,
                          return_train_score=True)
        gs.fit(X, y)
        i = gs.best_index_
        params = {k.replace("model__", ""): v for k, v in gs.best_params_.items()}
        best_params[name] = params
        res = {"model": name, "best_params": json.dumps(params),
               "val_auc": gs.cv_results_["mean_test_score"][i],
               "val_auc_std": gs.cv_results_["std_test_score"][i],
               "train_auc": gs.cv_results_["mean_train_score"][i],
               "n_settings_tried": len(gs.cv_results_["params"])}
        rows.append(res)
        log("E3 grid search", f"{name} | {params}",
            {"train_auc": res["train_auc"], "val_auc": res["val_auc"]},
            note=f"{res['n_settings_tried']} settings tried")
        print(f"  {name:20s} val AUC={res['val_auc']:.3f} ± {res['val_auc_std']:.3f}"
              f"  train AUC={res['train_auc']:.3f}  best={params}")
    return pd.DataFrame(rows), best_params


if __name__ == "__main__":
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    TABLE_DIR.mkdir(parents=True, exist_ok=True)
    X, y = load_train(ENROLLMENT_FEATURES)

    print("=" * 60, "\nPART A: validation curves\n" + "=" * 60)
    curve(X, y, KNeighborsClassifier(), "n_neighbors",
          [1, 3, 5, 11, 21, 31, 51, 75, 101, 151, 251, 501],
          "KNN: effect of k", "k (number of neighbours)", "exp3_knn_k.png")
    curve(X, y, DecisionTreeClassifier(random_state=SEED), "max_depth",
          [1, 2, 3, 4, 5, 6, 8, 10, 12, 15, 20, None],
          "Decision Tree: effect of max_depth", "max_depth (None = unlimited)",
          "exp3_tree_depth.png")

    print("\n" + "=" * 60, "\nPART B: grid search (this takes a few minutes)\n" + "=" * 60)
    table, best = grid_search_all(X, y)
    table.round(4).to_csv(TABLE_DIR / "exp3_tuned_models.csv", index=False)
    with open(TABLE_DIR / "best_params.json", "w") as f:
        json.dump(best, f, indent=2, default=str)
    print("\nSaved: reports/tables/exp3_tuned_models.csv, best_params.json,"
          " reports/figures/exp3_knn_k.png, exp3_tree_depth.png")