"""Rebuild the FINAL model from train.csv alone (no test set needed).

build_final_model() repeats exactly what final_eval.py trained: the model
named in decision.json, settings from best_params.json, all 23 enrollment
features, the whole training set. The app can call it instead of loading a
pickle, and it never touches test.csv.

Run from the project root to check that it reproduces the saved model:
    python src/final_model.py
"""
import json
import sys

import numpy as np

import models  # noqa: F401  (also silences the FutureWarning)
from config import ENROLLMENT_FEATURES, ROOT, TABLE_DIR
from experiment_log import log
from models import make_pipeline, tuned_models
from preprocessing import load_train

MODEL_PATH = ROOT / "models" / "final_model.joblib"


def load_decision() -> dict:
    """Model name, threshold and error costs chosen in Experiment 4."""
    with open(TABLE_DIR / "decision.json") as f:
        return json.load(f)


def build_final_model():
    """Fit the chosen pipeline on the whole training set and return it."""
    X, y = load_train(ENROLLMENT_FEATURES)
    return make_pipeline(tuned_models()[load_decision()["model"]]).fit(X, y)


if __name__ == "__main__":
    import joblib

    rebuilt = build_final_model()
    saved = joblib.load(MODEL_PATH)

    names_r = rebuilt["prep"].get_feature_names_out()
    names_s = saved["prep"].get_feature_names_out()
    same_names = np.array_equal(names_r, names_s)
    coef_diff = float(np.max(np.abs(rebuilt["model"].coef_ - saved["model"].coef_)))
    icpt_diff = float(np.max(np.abs(rebuilt["model"].intercept_ - saved["model"].intercept_)))
    X, _ = load_train(ENROLLMENT_FEATURES)          # compare scores on TRAIN only
    score_diff = float(np.max(np.abs(rebuilt.predict_proba(X)[:, 1]
                                     - saved.predict_proba(X)[:, 1])))
    identical = (same_names and np.array_equal(rebuilt["model"].coef_, saved["model"].coef_)
                 and np.array_equal(rebuilt["model"].intercept_, saved["model"].intercept_))

    print(f"Feature names identical : {same_names} ({len(names_r)} columns)")
    print(f"Max |coef_ difference|  : {coef_diff:.3e}")
    print(f"Max |intercept diff|    : {icpt_diff:.3e}")
    print(f"Max |score diff| (train): {score_diff:.3e}")
    print("RESULT:", "IDENTICAL to models/final_model.joblib" if identical
          else "DIFFERENT from models/final_model.joblib")
    log("FINAL model check", "build_final_model() vs final_model.joblib",
        {"identical": identical, "max_coef_diff": coef_diff, "max_score_diff": score_diff})
    sys.exit(0 if identical else 1)
