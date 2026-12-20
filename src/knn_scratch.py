"""Step 4: K-Nearest Neighbours implemented FROM SCRATCH with NumPy,
then verified against scikit-learn on exactly the same inputs.

Run from the project root:   python src/knn_scratch.py
"""
import numpy as np
from sklearn.metrics import accuracy_score, f1_score, roc_auc_score
from sklearn.model_selection import train_test_split
from sklearn.neighbors import KNeighborsClassifier

from config import SEED, ENROLLMENT_FEATURES
from experiment_log import log
from preprocessing import build_preprocessor, load_train


class KNNScratch:
    """Plain KNN: Euclidean distance + majority vote among the k nearest."""

    def __init__(self, k=5):
        self.k = k

    def fit(self, X, y):
        # KNN does no "learning": it just memorises the training data.
        self.X_train = np.asarray(X, dtype=float)
        self.y_train = np.asarray(y, dtype=int)
        return self

    def _distances(self, x):
        """Euclidean distance from ONE point x to EVERY training point."""
        diff = self.X_train - x                    # shape (n_train, n_features)
        return np.sqrt(np.sum(diff ** 2, axis=1))  # shape (n_train,)

    def _neighbours(self, x):
        d = self._distances(x)
        idx = np.argsort(d, kind="stable")[: self.k]   # k smallest distances
        return idx, d[idx]

    def predict_proba(self, X):
        """Share of the k neighbours that are dropouts (class 1)."""
        X = np.asarray(X, dtype=float)
        p1 = np.empty(len(X))
        for i, x in enumerate(X):
            idx, _ = self._neighbours(x)
            p1[i] = self.y_train[idx].mean()
        return np.column_stack([1 - p1, p1])

    def predict(self, X, threshold=0.5):
        return (self.predict_proba(X)[:, 1] > threshold).astype(int)

    def explain(self, x):
        """Print the k neighbours of one point -> for manual tracing."""
        idx, dist = self._neighbours(np.asarray(x, dtype=float))
        print(f"  {'rank':>4} {'train_row':>9} {'distance':>9} {'label':>6}")
        for r, (j, d) in enumerate(zip(idx, dist), 1):
            print(f"  {r:>4} {j:>9} {d:>9.4f} {self.y_train[j]:>6}")
        votes = self.y_train[idx]
        print(f"  votes for dropout: {votes.sum()}/{self.k} "
              f"-> P(dropout) = {votes.mean():.2f} -> predict {int(votes.mean() > 0.5)}")


def toy_example():
    """Tiny 2-feature example you can check by hand on paper."""
    print("=" * 60, "\nTOY EXAMPLE (check by hand)\n" + "=" * 60)
    X = np.array([[1, 1], [2, 1], [4, 4], [5, 4], [5, 5]])
    y = np.array([0, 0, 1, 1, 1])
    query = np.array([3, 3])
    print("Training points:", X.tolist(), "labels:", y.tolist())
    print("Query point:", query.tolist(), "| k = 3")
    knn = KNNScratch(k=3).fit(X, y)
    knn.explain(query)
    p = knn.predict_proba([query])[0, 1]
    log("KNN scratch", "toy example | query (3,3), k=3",
        {"p_dropout": p, "prediction": knn.predict([query])[0]})


def verify_against_sklearn(k=5):
    print("\n" + "=" * 60 + f"\nVERIFICATION vs scikit-learn (k={k})\n" + "=" * 60)
    X, y = load_train(ENROLLMENT_FEATURES)
    # Internal validation split inside the TRAINING set (test set untouched)
    X_tr, X_val, y_tr, y_val = train_test_split(
        X, y, test_size=0.2, stratify=y, random_state=SEED)

    prep = build_preprocessor()               # fitted on X_tr only
    A_tr = prep.fit_transform(X_tr)
    A_val = prep.transform(X_val)
    print(f"Same inputs for both: train {A_tr.shape}, validation {A_val.shape}")

    ours = KNNScratch(k=k).fit(A_tr, y_tr)
    lib = KNeighborsClassifier(n_neighbors=k, algorithm="brute").fit(A_tr, y_tr)

    p_ours = ours.predict_proba(A_val)[:, 1]
    p_lib = lib.predict_proba(A_val)[:, 1]
    yhat_ours, yhat_lib = ours.predict(A_val), lib.predict(A_val)

    agree = (yhat_ours == yhat_lib).mean()
    n_diff = int((yhat_ours != yhat_lib).sum())
    print(f"\nPrediction agreement : {agree:.4f}  ({n_diff} different of {len(y_val)})")
    print(f"Max |prob difference|: {np.abs(p_ours - p_lib).max():.4f}")
    print(f"\n{'':12s}{'accuracy':>10}{'F1':>8}{'ROC-AUC':>9}")
    for name, yh, p in [("scratch", yhat_ours, p_ours), ("sklearn", yhat_lib, p_lib)]:
        print(f"{name:12s}{accuracy_score(y_val, yh):>10.4f}"
              f"{f1_score(y_val, yh):>8.4f}{roc_auc_score(y_val, p):>9.4f}")
    log("KNN scratch", f"vs sklearn | k={k}, validation split of train",
        {"agreement": agree, "n_different": n_diff, "n_validation": len(y_val),
         "max_prob_diff": np.abs(p_ours - p_lib).max(),
         "auc_scratch": roc_auc_score(y_val, p_ours),
         "auc_sklearn": roc_auc_score(y_val, p_lib)})
    if n_diff:
        print("\nNote: differences come from TIES in distance (two training points"
              " at exactly the same distance); each library breaks ties in its own order.")

    print("\nTrace of the first validation student:")
    ours.explain(A_val[0])
    print(f"  true label: {int(np.asarray(y_val)[0])}")


if __name__ == "__main__":
    toy_example()
    verify_against_sklearn(k=5)