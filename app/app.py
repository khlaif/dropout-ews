"""Student dropout early-warning: a decision aid for the academic counsellor.

Run from the project root:   streamlit run app/app.py

- Model: build_final_model() = the final Logistic Regression, trained on
  train.csv (identical to models/final_model.joblib). test.csv is not used.
- Threshold: read from reports/tables/decision.json.
- Explanation: each factor's push compared with the AVERAGE training
  student, w x (z - mean), as in src/error_analysis.py.
- Warning numbers: read from the saved test results (reports/tables).
"""
import sys
from pathlib import Path

import pandas as pd
import streamlit as st

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from config import BINARY, CATEGORICAL, ENROLLMENT_FEATURES, NUMERIC, TABLE_DIR  # noqa: E402
from error_analysis import code_labels, readable  # noqa: E402
from final_model import build_final_model, load_decision  # noqa: E402
from preprocessing import load_train  # noqa: E402

# Plain words for the 0/1 columns (from uci_variables.csv)
BINARY_WORDS = {"Gender": ("Female", "Male"),
                "Daytime/evening attendance": ("Evening", "Daytime")}


# ---------------------------------------------------------------- model ---
@st.cache_resource
def load_model():
    """Train once per app start: pipeline, threshold, training data, average z."""
    pipe = build_final_model()
    X_train, _ = load_train(ENROLLMENT_FEATURES)
    z_mean = pipe["prep"].transform(X_train).mean(axis=0)
    return pipe, load_decision()["threshold"], X_train, z_mean


def default_student(X_train):
    """Median for numeric columns, most frequent value for the others."""
    return {c: (X_train[c].median() if c in NUMERIC else X_train[c].mode()[0])
            for c in ENROLLMENT_FEATURES}


def risk_score(pipe, student):
    """The model's score for one student (0 = low risk, 1 = high risk)."""
    return float(pipe.predict_proba(pd.DataFrame([student]))[0, 1])


def top_factors(pipe, z_mean, student, labels, n=5):
    """The n biggest pushes compared with the average training student."""
    z = pipe["prep"].transform(pd.DataFrame([student]))[0]
    push = pipe["model"].coef_[0] * (z - z_mean)
    names = [readable(f, labels) for f in pipe["prep"].get_feature_names_out()]
    t = pd.DataFrame({"factor": names, "push": push})
    return t.reindex(t["push"].abs().sort_values(ascending=False).index).head(n)


# ------------------------------------------------------------- warnings ---
def warning_numbers():
    """Numbers for the warnings, from the one-time test evaluation."""
    final = pd.read_csv(TABLE_DIR / "final_test_metrics.csv").iloc[0]
    g = pd.read_csv(TABLE_DIR / "error_subgroups_test_vs_exp5.csv").set_index("group")
    return {"alert": final["alert_rate"],
            "schol_recall": g.loc["scholarship", "test_recall"],
            "fpr_m": g.loc["gender = 1", "test_fpr"], "fpr_f": g.loc["gender = 0", "test_fpr"],
            "fpr_old": g.loc["age >= 25", "test_fpr"], "fpr_young": g.loc["age < 25", "test_fpr"]}


def show_warnings(w):
    st.warning(
        "**Read before using**\n"
        "- **The score is an approximate risk level, not an exact probability.** "
        "On the test set, scores between 0.2 and 0.4 were about 4-5 points too "
        "high, and scores between 0.6 and 0.8 were too low.\n"
        "- **A decision aid, not a decision.** The counsellor decides.\n"
        f"- **Many alerts:** the system flags about {w['alert']:.0%} of students "
        "(chosen on purpose: missing a dropout costs 5x a needless meeting).\n"
        f"- **Scholarship holders:** only {w['schol_recall']:.0%} of those who drop "
        "out are flagged. No alert does NOT mean safe.\n"
        f"- **False alarms differ by group:** students who will NOT drop out are "
        f"flagged {w['fpr_m']:.0%} of the time if male vs {w['fpr_f']:.0%} if female, "
        f"and {w['fpr_old']:.0%} if aged 25+ vs {w['fpr_young']:.0%} if younger.\n"
        "- **Missing data looks safe:** unknown values are filled with a typical "
        "student's value, which lowers the score. Enter real values.")


# ------------------------------------------------------------------- UI ---
def ask_student(X_train, labels):
    """One input per feature; defaults = median / most frequent value."""
    d, s = default_student(X_train), {}
    for c in CATEGORICAL:
        codes = X_train[c].value_counts().index.tolist()      # most common first
        s[c] = st.selectbox(c, codes, index=codes.index(d[c]), key=c,
                            format_func=lambda k, c=c: labels[c].get(int(k), str(k)))
    for c in BINARY:
        no, yes = BINARY_WORDS.get(c, ("No", "Yes"))
        s[c] = st.selectbox(c, [0, 1], index=int(d[c]), key=c,
                            format_func=lambda v, no=no, yes=yes: yes if v else no)
    for c in NUMERIC:
        s[c] = st.number_input(c, float(X_train[c].min()), float(X_train[c].max()),
                               float(d[c]), key=c)
    return s


def show_result(score, thr, factors):
    st.metric("Approximate risk level", f"{score:.2f}", help=f"Alert threshold: {thr}")
    if score >= thr:
        st.error(f"**Refer to the follow-up programme** (score {score:.2f} ≥ {thr})")
    else:
        st.success(f"**No alert** (score {score:.2f} < {thr}). Not a guarantee.")
    st.subheader("Top 5 factors (compared with the average student)")
    t = factors.assign(direction=factors["push"].map(
        lambda p: "↑ more risk" if p > 0 else "↓ less risk"))
    st.dataframe(t[["factor", "direction", "push"]].round(2), hide_index=True)


def main():
    st.set_page_config(page_title="Dropout early warning")
    st.title("Student dropout early warning")
    st.caption("For the academic counsellor, at enrollment. Logistic Regression, "
               "23 enrollment features.")
    pipe, thr, X_train, z_mean = load_model()
    labels = code_labels()
    show_warnings(warning_numbers())
    with st.sidebar:
        st.header("Student at enrollment")
        student = ask_student(X_train, labels)
    show_result(risk_score(pipe, student), thr,
                top_factors(pipe, z_mean, student, labels))


if __name__ == "__main__":
    main()
