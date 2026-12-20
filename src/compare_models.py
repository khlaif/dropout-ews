"""Step 3: compare a baseline + 6 classifiers with 5-fold stratified CV
on the TRAINING set (the test set is still untouched).

Run from the project root:   python src/compare_models.py
"""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold, cross_validate
from sklearn.naive_bayes import GaussianNB
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier

from config import SEED, ENROLLMENT_FEATURES, FIG_DIR, TABLE_DIR
from preprocessing import build_preprocessor, load_train

# Default settings for now; tuning comes in the experiments step.
MODELS = {
    "Baseline (majority)": DummyClassifier(strategy="most_frequent"),
    "KNN (k=5)":           KNeighborsClassifier(n_neighbors=5),
    "Naive Bayes":         GaussianNB(),
    "Decision Tree":       DecisionTreeClassifier(random_state=SEED),
    "Random Forest":       RandomForestClassifier(n_estimators=300, random_state=SEED, n_jobs=-1),
    "Logistic Regression": LogisticRegression(max_iter=2000),
    "SVM (RBF)":           SVC(kernel="rbf", random_state=SEED),
}
METRICS = ["accuracy", "precision", "recall", "f1", "roc_auc"]


def evaluate_all(X, y):
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)
    rows = []
    for name, model in MODELS.items():
        pipe = Pipeline([("prep", build_preprocessor()), ("model", model)])
        res = cross_validate(pipe, X, y, cv=cv, scoring=METRICS,
                             return_train_score=True, n_jobs=-1)
        row = {"model": name}
        for m in METRICS:
            row[f"val_{m}"] = res[f"test_{m}"].mean()
            row[f"val_{m}_std"] = res[f"test_{m}"].std()
        row["train_f1"] = res["train_f1"].mean()
        row["train_roc_auc"] = res["train_roc_auc"].mean()
        rows.append(row)
        print(f"  {name:22s} val F1={row['val_f1']:.3f}  "
              f"val AUC={row['val_roc_auc']:.3f}  train F1={row['train_f1']:.3f}")
    return pd.DataFrame(rows)


def plot(results):
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    show = ["val_accuracy", "val_precision", "val_recall", "val_f1", "val_roc_auc"]
    t = results.set_index("model")[show]
    t.columns = [c.replace("val_", "") for c in show]
    ax = t.plot.bar(figsize=(12, 5), width=0.8)
    ax.set_ylim(0, 1)
    ax.set_ylabel("5-fold CV score (validation)")
    ax.tick_params(axis="x", rotation=20)
    ax.legend(ncol=5, loc="upper center", bbox_to_anchor=(0.5, 1.12))
    plt.tight_layout()
    plt.savefig(FIG_DIR / "models_01_cv_comparison.png", dpi=150)
    plt.close()


if __name__ == "__main__":
    X, y = load_train(ENROLLMENT_FEATURES)
    print(f"Training rows: {len(X)} | features: {X.shape[1]} | dropout rate: {y.mean():.3f}\n")
    results = evaluate_all(X, y)
    TABLE_DIR.mkdir(parents=True, exist_ok=True)
    results.round(3).to_csv(TABLE_DIR / "models_cv_comparison.csv", index=False)
    plot(results)
    cols = ["model", "val_accuracy", "val_precision", "val_recall", "val_f1",
            "val_roc_auc", "train_f1"]
    print("\nSummary (mean of 5 folds):\n", results[cols].round(3).to_string(index=False))
    print("\nSaved: reports/tables/models_cv_comparison.csv, "
          "reports/figures/models_01_cv_comparison.png")