"""Step 13: ERROR ANALYSIS of the final model on the test set.

Nothing is re-evaluated or re-tuned here:
  * scores / predictions come from reports/test_predictions.csv
    (written ONCE by final_eval.py);
  * test.csv is read ONLY to fetch the features of the same rows
    ("row" = row number in test.csv) - its labels are only used to check
    that the rows line up with the saved predictions;
  * the model is rebuilt from train.csv with build_final_model()
    (identical to models/final_model.joblib, see final_model.py) and used
    only to explain the saved scores (weight x scaled value).
Nothing found here may feed back into model / threshold choices.

Outputs
  reports/error_groups.csv                      TP / FP / FN / TN profiles
  reports/tables/error_courses.csv              errors per course
  reports/tables/error_lr_coefficients.csv      all LR weights
  reports/tables/error_examples.csv             3 explained mistakes (w*z and w*(z-mean))
  reports/tables/error_subgroups_test_vs_exp5.csv
  reports/figures/error_lr_coefficients.png

Run from the project root:   python src/error_analysis.py
"""
import re

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import precision_score, recall_score, roc_auc_score

from config import (BINARY_TARGET, CATEGORICAL, ENROLLMENT_FEATURES, FIG_DIR,
                    RAW_DIR, ROOT, TABLE_DIR, TEST_CSV)
from experiment_log import log
from final_model import build_final_model, load_decision
from preprocessing import load_train

PRED_CSV = ROOT / "reports" / "test_predictions.csv"
GROUPS_CSV = ROOT / "reports" / "error_groups.csv"
EXP = "E7 error analysis (test)"


# --------------------------------------------------------------------------
# Readable names for one-hot columns ("cat__Course_9500" -> "Course = Nursing")
# --------------------------------------------------------------------------
def code_labels():
    """{column: {code: label}} parsed from the official UCI descriptions."""
    v = pd.read_csv(RAW_DIR / "uci_variables.csv", encoding="utf-8",
                    encoding_errors="replace")
    out = {}
    for _, r in v.iterrows():
        if r["name"] in CATEGORICAL and isinstance(r["description"], str):
            pairs = re.findall(r"(\d+)\s*[-\u2013\ufffd]\s*(.+?)(?=\s+\d+\s*[-\u2013\ufffd]\s|$)",
                               r["description"])
            out[r["name"]] = {int(c): lab.strip()[:40] for c, lab in pairs}
    return out


def readable(name, labels):
    """Turn a ColumnTransformer output name into plain words."""
    part, col = name.split("__", 1)
    if part != "cat":
        return col
    base = next(c for c in CATEGORICAL if col.startswith(c + "_"))
    code = col[len(base) + 1:]
    if code == "infrequent_sklearn":
        return f"{base} = (rare category)"
    try:
        code = int(float(code))
        return f"{base} = {labels.get(base, {}).get(code, code)}"
    except ValueError:
        return f"{base} = {code}"


# --------------------------------------------------------------------------
def profile(df, mask):
    d = df[mask]
    top = d["Course"].value_counts()
    return {"n": int(mask.sum()),
            "mean_score": d["score"].mean(),
            "mean_age": d["Age at enrollment"].mean(),
            "pct_age_25_plus": (d["Age at enrollment"] >= 25).mean(),
            "pct_scholarship": d["Scholarship holder"].mean(),
            "pct_fees_up_to_date": d["Tuition fees up to date"].mean(),
            "pct_debtor": d["Debtor"].mean(),
            "pct_male": d["Gender"].mean(),             # Gender: 1 = male, 0 = female
            "pct_evening": 1 - d["Daytime/evening attendance"].mean(),
            "mean_admission_grade": d["Admission grade"].mean(),
            "top_course": d["course_name"].mode().iat[0] if len(d) else "",
            "top_course_share": top.iat[0] / len(d) if len(d) else np.nan}


def subgroup_metrics(y, s, thr):
    yhat = (s >= thr).astype(int)
    return {"n": len(y), "true_rate": y.mean(), "alert_rate": yhat.mean(),
            "fpr": yhat[y == 0].mean() if (y == 0).any() else np.nan,  # false alarms
            "recall": recall_score(y, yhat, zero_division=0),
            "precision": precision_score(y, yhat, zero_division=0),
            "auc": roc_auc_score(y, s) if len(np.unique(y)) > 1 else np.nan,
            "mean_prob": s.mean()}


if __name__ == "__main__":
    decision = load_decision()
    THR = decision["threshold"]
    labels = code_labels()

    # --- Saved predictions + features of the same rows -----------------------
    pred = pd.read_csv(PRED_CSV)
    test = pd.read_csv(TEST_CSV)
    assert len(test) == len(pred), "test.csv and test_predictions.csv differ in length"
    assert (test[BINARY_TARGET].to_numpy() == pred["y_true"].to_numpy()).all(), \
        "rows of test.csv do not line up with test_predictions.csv"
    df = pd.concat([pred, test[ENROLLMENT_FEATURES]], axis=1)
    df["course_name"] = df["Course"].map(lambda c: labels["Course"].get(int(c), str(c)))
    y, s, yhat = df["y_true"].to_numpy(), df["score"].to_numpy(), df["prediction"].to_numpy()
    kind = np.select([(y == 1) & (yhat == 1), (y == 0) & (yhat == 1),
                      (y == 1) & (yhat == 0)], ["TP", "FP", "FN"], "TN")
    df["kind"] = kind

    # --- Explain the saved scores with the (identical) final model -----------
    pipe = build_final_model()
    names = pipe["prep"].get_feature_names_out()
    nice = np.array([readable(n, labels) for n in names])
    coef = pipe["model"].coef_[0]
    Z = pipe["prep"].transform(df[ENROLLMENT_FEATURES])        # scaled / one-hot values
    contrib = Z * coef                                          # weight x value
    logit = contrib.sum(axis=1) + pipe["model"].intercept_[0]
    rebuilt = 1 / (1 + np.exp(-logit))
    gap = float(np.max(np.abs(rebuilt - s)))
    assert gap < 1e-5, f"model does not reproduce the saved scores (max gap {gap})"
    print(f"Saved scores reproduced by weight x value (max gap {gap:.1e})")

    # Same explanation, but measured against the AVERAGE TRAINING student:
    # w x (z - mean_train(z)).  A value of 0 now counts too (e.g. "fees NOT
    # paid" when 88% of training students pay). Sum + average-student logit
    # = the same logit, so the model and the scores do not change.
    X_train, _ = load_train(ENROLLMENT_FEATURES)
    z_mean = pipe["prep"].transform(X_train).mean(axis=0)
    contrib_c = (Z - z_mean) * coef
    logit_avg = pipe["model"].intercept_[0] + float(z_mean @ coef)
    assert np.allclose(contrib_c.sum(axis=1) + logit_avg, logit)
    print(f"Average training student: logit {logit_avg:+.3f} -> score "
          f"{1 / (1 + np.exp(-logit_avg)):.3f}")

    # --- 1. Profiles of TP / FP / FN / TN -------------------------------------
    groups = pd.DataFrame([{"group": k, **profile(df, df["kind"] == k)}
                           for k in ["TP", "FN", "FP", "TN"]])
    groups.round(4).to_csv(GROUPS_CSV, index=False)
    print(f"\nWho is in each cell of the confusion matrix (threshold {THR}):")
    print(groups.round(3).to_string(index=False))
    for _, r in groups.iterrows():
        log(EXP, f"profile {r['group']}",
            {k: r[k] for k in ["n", "mean_score", "mean_age", "pct_scholarship",
                               "pct_fees_up_to_date", "pct_debtor", "pct_male"]},
            note=f"top course: {r['top_course']}")

    courses = (df.groupby("course_name")
                 .apply(lambda d: pd.Series({
                     "n": len(d), "dropout_rate": d["y_true"].mean(),
                     "alert_rate": d["prediction"].mean(),
                     "FN": int((d["kind"] == "FN").sum()), "FP": int((d["kind"] == "FP").sum()),
                     "recall": (d.loc[d["y_true"] == 1, "prediction"].mean()
                                if d["y_true"].sum() else np.nan)}),
                        include_groups=False)
                 .sort_values("n", ascending=False))
    courses.round(3).to_csv(TABLE_DIR / "error_courses.csv")
    print("\nErrors per course (test):")
    print(courses.round(2).to_string())

    # --- 2. LR coefficients ----------------------------------------------------
    co = pd.DataFrame({"feature": nice, "column": names, "coef": coef}).sort_values("coef")
    co.round(4).to_csv(TABLE_DIR / "error_lr_coefficients.csv", index=False)
    top_pos, top_neg = co.tail(10).iloc[::-1], co.head(10)
    print("\nTop 10 POSITIVE weights (push towards 'dropout'):")
    print(top_pos[["feature", "coef"]].round(3).to_string(index=False))
    print("\nTop 10 NEGATIVE weights (push towards 'stays'):")
    print(top_neg[["feature", "coef"]].round(3).to_string(index=False))
    print("Note: numeric weights are per 1 standard deviation; one-hot / binary "
          "weights are for having that value (0 -> 1).")
    for _, r in pd.concat([top_pos, top_neg]).iterrows():
        log(EXP, f"LR coef | {r['feature']}", {"coef": r["coef"]})

    both = pd.concat([top_neg, top_pos.iloc[::-1]])
    fig, ax = plt.subplots(figsize=(9, 7))
    ax.barh(both["feature"], both["coef"],
            color=np.where(both["coef"] > 0, "crimson", "steelblue"))
    ax.axvline(0, color="black", lw=0.8)
    ax.set(xlabel="Logistic Regression weight (C=0.1)",
           title="Top 10 weights each way  (red = more dropout risk)")
    plt.tight_layout()
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    plt.savefig(FIG_DIR / "error_lr_coefficients.png", dpi=150)
    plt.close()

    # --- 3. Three explained mistakes ------------------------------------------
    # Fixed rule (no cherry-picking): the 2 most confident misses (lowest
    # score among FN) and the most confident false alarm (highest among FP).
    fn = df[df["kind"] == "FN"].nsmallest(2, "score")
    fp = df[df["kind"] == "FP"].nlargest(1, "score")
    examples = []
    for _, r in pd.concat([fn, fp]).iterrows():
        i = int(r["row"])
        raw = pd.Series(contrib[i], index=nice)
        cen = pd.Series(contrib_c[i], index=nice)
        # union of the 6 biggest pushes under each method, ordered by the centred one
        keep = (raw[raw != 0].abs().nlargest(6).index
                .union(cen.abs().nlargest(6).index))
        t = (pd.DataFrame({"w_x_z": raw[keep], "w_x_(z-mean)": cen[keep]})
               .sort_values("w_x_(z-mean)", key=np.abs, ascending=False))
        print(f"\n{r['kind']} | test row {i} | score {r['score']:.3f} "
              f"(threshold {THR}) | truly dropped out: {bool(r['y_true'])}")
        print(f"   age {r['Age at enrollment']:.0f}, {'male' if r['Gender'] else 'female'}, "
              f"course {r['course_name']}, scholarship {int(r['Scholarship holder'])}, "
              f"fees up to date {int(r['Tuition fees up to date'])}, debtor {int(r['Debtor'])}, "
              f"admission grade {r['Admission grade']:.1f}")
        print(f"   start: intercept {pipe['model'].intercept_[0]:+.3f} (w x z) | "
              f"average student {logit_avg:+.3f} (w x (z-mean)); + = towards dropout")
        print(t.round(3).to_string().replace("\n", "\n      "))
        for f, row in t.iterrows():
            examples.append({"row": i, "kind": r["kind"], "score": r["score"],
                             "feature": f, "w_x_z": row["w_x_z"],
                             "w_x_(z-mean)": row["w_x_(z-mean)"]})
        log(EXP, f"example {r['kind']} row {i}", {"score": r["score"]},
            note="vs average: " + "; ".join(f"{f} {v:+.2f}"
                                            for f, v in t["w_x_(z-mean)"].head(3).items()))
    pd.DataFrame(examples).round(4).to_csv(TABLE_DIR / "error_examples.csv", index=False)

    # --- 4. Sub-groups on TEST vs Experiment 5 (validation part of train) ----
    sub = {
        "age < 25": df["Age at enrollment"] < 25,
        "age >= 25": df["Age at enrollment"] >= 25,
        "gender = 0": df["Gender"] == 0,
        "gender = 1": df["Gender"] == 1,
        "scholarship": df["Scholarship holder"] == 1,
        "evening classes": df["Daytime/evening attendance"] == 0,
    }
    exp5 = pd.read_csv(TABLE_DIR / "exp5_robustness.csv")
    exp5 = exp5[exp5["test"] == "sub-group"].set_index("level")
    rows = []
    for g, m in sub.items():
        t = subgroup_metrics(y[m], s[m], THR)
        rows.append({"group": g, **{f"test_{k}": v for k, v in t.items()},
                     **{f"exp5_{k}": exp5.loc[g, k] for k in
                        ["n", "true_rate", "alert_rate", "recall", "auc"]}})
        log(EXP, f"sub-group {g}", {k: t[k] for k in ["n", "true_rate", "alert_rate", "fpr",
                                                      "recall", "precision", "auc"]})
    sg = pd.DataFrame(rows)
    sg.round(4).to_csv(TABLE_DIR / "error_subgroups_test_vs_exp5.csv", index=False)
    show = ["group", "test_n", "test_true_rate", "test_alert_rate", "test_fpr", "test_recall",
            "test_precision", "test_auc", "exp5_alert_rate", "exp5_recall", "exp5_auc"]
    print("\nSub-groups: TEST vs Experiment 5 (gender: 1 = male, 0 = female):")
    print(sg[show].round(3).to_string(index=False))

    print(f"\nSaved: {GROUPS_CSV.relative_to(ROOT)}, reports/tables/error_*.csv, "
          "reports/figures/error_lr_coefficients.png")
