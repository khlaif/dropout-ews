"""Step 2b: Exploratory Data Analysis on the TRAINING set only.

Produces figures in reports/figures/ and tables in reports/tables/.
Run from the project root:   python src/eda.py
"""
import matplotlib
matplotlib.use("Agg")                      # save figures without opening windows
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from matplotlib.patches import Patch
from sklearn.metrics import roc_auc_score

from config import (TRAIN_CSV, FIG_DIR, TABLE_DIR, TARGET, BINARY_TARGET,
                    CATEGORICAL, BINARY, NUMERIC, SEM1, SEM2)

sns.set_theme(style="whitegrid")


def save(fig, name):
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(FIG_DIR / name, dpi=150)
    plt.close(fig)
    print(f"  saved figure: reports/figures/{name}")


# 1) Target distribution -------------------------------------------------------
def plot_target(df):
    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    df[TARGET].value_counts().plot.bar(ax=axes[0], color="steelblue")
    axes[0].set_title("Original 3 classes")
    rate = df[BINARY_TARGET].value_counts(normalize=True).sort_index()
    rate.index = ["Not dropout (0)", "Dropout (1)"]
    rate.plot.bar(ax=axes[1], color=["gray", "crimson"])
    axes[1].set_title("Binary target (proportion)")
    for ax in axes:
        ax.tick_params(axis="x", rotation=0)
    save(fig, "eda_01_target.png")


# 2) Numeric features vs dropout -----------------------------------------------
def plot_numeric(df):
    fig, axes = plt.subplots(2, 4, figsize=(16, 7))
    for ax, col in zip(axes.flat, NUMERIC):
        sns.boxplot(data=df, x=BINARY_TARGET, y=col, ax=ax,
                    hue=BINARY_TARGET, palette=["gray", "crimson"], legend=False)
        ax.set_title(col, fontsize=10)
        ax.set_xlabel("dropout")
    axes.flat[-1].axis("off")
    save(fig, "eda_02_numeric_vs_dropout.png")


# 3) Dropout rate for each binary feature -------------------------------------
def plot_binary(df):
    base = df[BINARY_TARGET].mean()
    rows = []
    for col in BINARY:
        for val, grp in df.groupby(col):
            rows.append({"feature": f"{col} = {val}",
                         "dropout_rate": grp[BINARY_TARGET].mean(),
                         "n": len(grp)})
    t = pd.DataFrame(rows).sort_values("dropout_rate")
    fig, ax = plt.subplots(figsize=(9, 7))
    ax.barh(t["feature"], t["dropout_rate"], color="steelblue")
    ax.axvline(base, color="crimson", ls="--", label=f"overall rate = {base:.2f}")
    for i, (r, n) in enumerate(zip(t["dropout_rate"], t["n"])):
        ax.text(r + 0.01, i, f"n={n}", va="center", fontsize=8)
    ax.set_xlabel("Dropout rate")
    ax.legend()
    save(fig, "eda_03_binary_dropout_rate.png")


# 4) Categorical codes: how many categories, how rare? ------------------------
def categorical_table(df):
    rows = []
    for col in CATEGORICAL:
        vc = df[col].value_counts()
        rows.append({"feature": col,
                     "n_categories": len(vc),
                     "rare_categories(<1%)": int((vc / len(df) < 0.01).sum()),
                     "top_category_share": round(vc.iloc[0] / len(df), 3)})
    t = pd.DataFrame(rows)
    TABLE_DIR.mkdir(parents=True, exist_ok=True)
    t.to_csv(TABLE_DIR / "eda_categorical_summary.csv", index=False)
    print("\nCategorical features (codes):\n", t.to_string(index=False))

    # Dropout rate per course (the most interpretable categorical feature)
    c = (df.groupby("Course")[BINARY_TARGET].agg(["mean", "size"])
           .sort_values("mean"))
    fig, ax = plt.subplots(figsize=(8, 6))
    ax.barh(c.index.astype(str), c["mean"], color="steelblue")
    ax.axvline(df[BINARY_TARGET].mean(), color="crimson", ls="--")
    ax.set_xlabel("Dropout rate")
    ax.set_ylabel("Course code")
    save(fig, "eda_04_course_dropout_rate.png")


# 5) Outliers (IQR rule) -------------------------------------------------------
def outlier_table(df):
    rows = []
    for col in NUMERIC:
        q1, q3 = df[col].quantile([0.25, 0.75])
        iqr = q3 - q1
        lo, hi = q1 - 1.5 * iqr, q3 + 1.5 * iqr
        n_out = int(((df[col] < lo) | (df[col] > hi)).sum())
        rows.append({"feature": col, "min": df[col].min(), "max": df[col].max(),
                     "lower_fence": round(lo, 2), "upper_fence": round(hi, 2),
                     "n_outliers": n_out,
                     "pct_outliers": round(100 * n_out / len(df), 1)})
    t = pd.DataFrame(rows)
    t.to_csv(TABLE_DIR / "eda_outliers.csv", index=False)
    print("\nOutliers by IQR rule:\n", t.to_string(index=False))


# 6) Correlation between numeric features --------------------------------------
def plot_correlation(df):
    cols = NUMERIC + BINARY + [BINARY_TARGET]
    corr = df[cols].corr()
    fig, ax = plt.subplots(figsize=(12, 10))
    sns.heatmap(corr, cmap="RdBu_r", center=0, annot=True, fmt=".2f",
                annot_kws={"size": 7}, ax=ax)
    save(fig, "eda_05_correlation.png")


# 7) Leakage check: how well does EACH feature ALONE separate the classes? -----
def leakage_check(df):
    """Single-feature ROC-AUC. 0.5 = useless, 1.0 = perfect.
    We use max(auc, 1-auc) so direction does not matter."""
    groups = {c: "enrollment" for c in CATEGORICAL + BINARY + NUMERIC}
    groups.update({c: "1st semester" for c in SEM1})
    groups.update({c: "2nd semester" for c in SEM2})
    y = df[BINARY_TARGET]
    rows = []
    for col, grp in groups.items():
        x = df[col]
        if col in CATEGORICAL:
            # codes have no order -> replace each code by its dropout rate
            x = x.map(df.groupby(col)[BINARY_TARGET].mean())
        auc = roc_auc_score(y, x)
        rows.append({"feature": col, "group": grp,
                     "single_feature_auc": round(max(auc, 1 - auc), 3)})
    t = pd.DataFrame(rows).sort_values("single_feature_auc", ascending=False)
    t.to_csv(TABLE_DIR / "eda_single_feature_auc.csv", index=False)
    print("\nTop 15 features by single-feature AUC:\n",
          t.head(15).to_string(index=False))

    top = t.head(20).iloc[::-1]
    colors = top["group"].map({"enrollment": "steelblue",
                               "1st semester": "orange",
                               "2nd semester": "crimson"})
    fig, ax = plt.subplots(figsize=(9, 7))
    ax.barh(top["feature"], top["single_feature_auc"], color=colors)
    ax.axvline(0.5, color="black", ls=":")
    handles = [Patch(color=c, label=g) for g, c in
               [("enrollment", "steelblue"), ("1st semester", "orange"),
                ("2nd semester", "crimson")]]
    ax.set_xlim(0.45, 1.0)
    ax.set_xlabel("ROC-AUC of the feature alone")
    ax.legend(handles=handles, loc="lower right")
    save(fig, "eda_06_single_feature_auc.png")


if __name__ == "__main__":
    train = pd.read_csv(TRAIN_CSV)
    print(f"EDA on TRAIN only: {train.shape}")
    print("Missing values:", int(train.isna().sum().sum()),
          "| Duplicates:", int(train.duplicated().sum()))
    plot_target(train)
    plot_numeric(train)
    plot_binary(train)
    categorical_table(train)
    outlier_table(train)
    plot_correlation(train)
    leakage_check(train)
    print("\nDone. Open reports/figures/ to see the plots.")