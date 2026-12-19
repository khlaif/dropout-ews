"""Build the 6 classifiers with the settings chosen in Experiment 3."""
import json
import os
import warnings

# scikit-learn 1.10 warns that LogisticRegression's 'C' will be renamed;
# the results are identical, so we hide that warning (also in worker processes).
os.environ.setdefault("PYTHONWARNINGS", "ignore::FutureWarning")
warnings.filterwarnings("ignore", category=FutureWarning)

from sklearn.dummy import DummyClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.naive_bayes import GaussianNB
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier

from config import SEED, TABLE_DIR
from preprocessing import build_preprocessor


def tuned_models():
    with open(TABLE_DIR / "best_params.json") as f:
        p = json.load(f)
    return {
        "Baseline (majority)": DummyClassifier(strategy="most_frequent"),
        "KNN": KNeighborsClassifier(**p["KNN"]),
        "Naive Bayes": GaussianNB(**p["Naive Bayes"]),
        "Decision Tree": DecisionTreeClassifier(random_state=SEED, **p["Decision Tree"]),
        "Random Forest": RandomForestClassifier(n_estimators=300, random_state=SEED,
                                                n_jobs=-1, **p["Random Forest"]),
        "Logistic Regression": LogisticRegression(max_iter=5000, **p["Logistic Regression"]),
        "SVM (RBF)": SVC(kernel="rbf", random_state=SEED, **p["SVM (RBF)"]),
    }


def make_pipeline(model, **prep_kwargs):
    return Pipeline([("prep", build_preprocessor(**prep_kwargs)), ("model", model)])
