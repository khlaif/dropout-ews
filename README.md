# Student Dropout Early-Warning System

Data Mining & Machine Learning semester project, An-Najah National University.

A decision aid that helps an **academic counsellor**, **at the moment a student enrolls**, decide whether to place the student in a follow-up and support programme because they are at risk of dropping out.

## Problem definition

| | |
|---|---|
| **User** | Academic counsellor |
| **Decision** | Refer the student to the follow-up programme, or not |
| **Decision time** | At enrollment: only information known at that moment may be used (no semester results) |
| **Target** | `dropout = 1` if `Target == "Dropout"`, else 0 (Graduate and Enrolled = 0). 32.1% of students |
| **Cost of errors** | Missing a student who will drop out (**FN**) costs **5**. An unnecessary alert (**FP**) costs **1** (one counselling meeting) |
| **Final model** | Logistic Regression (C = 0.1), 23 enrollment features, alert threshold **0.20** (minimum cost on cross-validation) |

## Dataset

*Predict Students' Dropout and Academic Success*, UCI ML Repository, id 697, DOI 10.24432/C5MC89, CC BY 4.0. 4,424 students, 36 features, no missing values. Every column, its role and its processing are described in [`docs/data_dictionary.md`](docs/data_dictionary.md).

- **Train/test split:** 80/20, stratified, `SEED = 42`, done **once** before any exploration.
- **Leakage:** the 12 semester columns are removed, because they are not known at enrollment.

## Results on the held-out test set (885 students, evaluated once)

| | Precision | Recall | F1 | ROC-AUC | PR-AUC | FN | FP | Cost (5·FN + FP) |
|---|---|---|---|---|---|---|---|---|
| **Logistic Regression @ 0.20** | 0.479 | **0.866** | 0.617 | **0.841** | 0.752 | 38 | 268 | **458** |
| Logistic Regression @ 0.50 | 0.796 | 0.521 | 0.630 | 0.841 | 0.752 | 136 | 38 | 718 |
| Baseline (majority class) | 0 | 0 | 0 | 0.500 | 0.321 | 284 | 0 | 1420 |
| Alert everyone | 0.321 | 1.000 | 0.486 | 0.500 | 0.321 | 0 | 601 | 601 |

- **Test vs cross-validation:** ROC-AUC 0.841 vs 0.821. The CV value lies inside the test 95% bootstrap interval [0.812, 0.868]. At 0.20 the precision, recall and cost per student are almost identical to CV, so the threshold carried over to new data.
- **Calibration:** Brier score 0.142 (no-skill reference 0.218). Scores are roughly calibrated (mean score 0.329 vs observed rate 0.321), but scores of 0.2–0.4 are about 4–5 points too high. Treat the score as an **approximate risk level**, not an exact probability.
- **Alerts:** about 58% of students are flagged. This is the price of the 5:1 cost ratio.
- **Error analysis and fairness** (`src/error_analysis.py`, `src/exp8_no_gender.py`):
  - Missed dropouts look like students who stay: young, paying fees, often on a scholarship.
  - Only 41% of scholarship holders who drop out are flagged.
  - False alarms: 72% for male vs 33% for female students, and 81% for students aged 25+ vs 37% for younger ones.
  - Removing `Gender` (CV only) halves the male–female gap at a small cost (AUC 0.821 → 0.817).
- **Main limitations:**
  - `Enrolled` students are counted as 0.
  - The timing of `Tuition fees up to date` / `Debtor` is uncertain (AUC 0.821 → 0.768 without them).
  - The macro-economic features describe the enrollment year, not the student.
  - The data comes from one institution in Portugal.

## Setup (WSL / Ubuntu)

> On native Windows, *Windows Application Control* blocks scikit-learn's compiled files inside a venv ("An Application Control policy has blocked this file"), so we run everything in **WSL (Ubuntu)** with the virtual environment `.venv-wsl`.

```bash
cd dropout-ews                      # the cloned repository
python3 -m venv .venv-wsl           # tested with Python 3.14
source .venv-wsl/bin/activate       # the prompt now starts with (.venv-wsl)
pip install -r requirements.txt     # numpy, pandas, scikit-learn are pinned
```

If `python3 -m venv` fails on Ubuntu, install the venv package first: `sudo apt install python3-venv`.

Run every command **from the project root**, with `.venv-wsl` activated.

## How to run (in this order)

Each script depends on the outputs of the ones before it. Every experiment **appends** its results to `reports/experiment_log.csv`, so running a script again adds new rows. That is expected.

| # | Command | What it does | Main output |
|---|---|---|---|
| 1 | `python src/load_data.py` | Load the raw data (downloads it only if `data/raw/` is empty) and print a first look | `data/raw/` |
| 2 | `python src/split.py` | ⚠️ **Already done. Do not run again.** It created the 80/20 split once, and it would overwrite `test.csv`. Both files are in the repository | `data/processed/train.csv`, `test.csv` |
| 3 | `python src/eda.py` | EDA on the training set only | `reports/figures/eda_*`, `reports/tables/eda_*` |
| 4 | `python src/compare_models.py` | Baseline + 6 models with default settings, 5-fold CV | `models_*` |
| 5 | `python src/knn_scratch.py` | KNN written with NumPy, checked against scikit-learn | terminal output |
| 6 | `python src/exp1_scaling.py` | Experiment 1: raw vs scaled features | `exp1_*` |
| 7 | `python src/exp3_tuning.py` | Experiment 3: tuning, under- and overfitting curves | `best_params.json` (needed by 8) |
| 8 | `python src/exp4_threshold.py` | Experiment 4: metrics and the cost-based threshold | `decision.json` (needed by 9 and later) |
| 9 | `python src/exp2_features.py` | Experiment 2: feature selection vs PCA | `exp2_*` |
| 10 | `python src/exp5_robustness.py` | Experiment 5: missing values, noise, shift, sub-groups | `exp5_*` |
| 11 | `python src/exp6_feature_sets.py` | Experiment 6: which information is allowed (leakage ablation) | `exp6_*` |
| 12 | `python src/final_eval.py` | ⚠️ **Final test evaluation. Already run once (2026-12-20). Do not run again.** It refuses to run when `reports/test_predictions.csv` exists | `reports/test_predictions.csv`, `reports/tables/final_*`, `reports/figures/final_calibration.png` |
| 13 | `python src/error_analysis.py` | Error analysis: uses the saved test predictions, and reads `test.csv` for features only | `reports/error_groups.csv`, `reports/tables/error_*`, `reports/figures/error_lr_coefficients.png` |
| 14 | `python src/exp8_no_gender.py` | Experiment 8: the model without `Gender` (CV on train only) | `reports/tables/exp8_no_gender.csv` |
| 15 | `streamlit run app/app.py` | The counsellor app. Open <http://localhost:8501> | — |

**Optional check:** `python src/final_model.py` confirms that `build_final_model()` (used by the app and the error analysis) rebuilds exactly the model saved by step 12. It needs `models/final_model.joblib`, which is **not** in git (`.gitignore`), so it only works on the machine that ran step 12.

### Rules we follow
1. `test.csv` is used only by `final_eval.py` (once) and, for features only, by `error_analysis.py`.
2. All preprocessing is fitted inside a scikit-learn `Pipeline`, so nothing is fitted on validation or test rows.
3. `SEED = 42` everywhere.
4. Every experiment is logged, including failures.

## Folder structure

```
dropout-ews/
├── app/
│   └── app.py                  # Streamlit app (step 15)
├── data/
│   ├── raw/                    # students_dropout_raw.csv, uci_variables.csv (UCI descriptions)
│   └── processed/              # train.csv, test.csv (fixed split, step 2)
├── docs/
│   └── data_dictionary.md      # every column: description, role, processing
├── models/                     # final_model.joblib (local only, not in git)
├── reports/
│   ├── experiment_log.csv      # every result, long format: timestamp, experiment, setting, metric, value
│   ├── experiment_log_legacy.csv  # old unparseable log, kept unchanged (converted by src/migrate_experiment_log.py)
│   ├── test_predictions.csv    # saved test predictions (row, y_true, score, prediction)
│   ├── error_groups.csv        # profiles of TP / FN / FP / TN
│   ├── error_analysis_paragraph_ar.md
│   ├── figures/                # all plots (eda_*, models_*, exp*_*, final_*, error_*)
│   └── tables/                 # all result tables, best_params.json, decision.json
├── src/
│   ├── config.py               # constants, SEED, feature groups
│   ├── preprocessing.py        # the preprocessing pipeline
│   ├── models.py               # model definitions (settings from best_params.json)
│   ├── experiment_log.py       # log(...) helper
│   ├── final_model.py          # build_final_model() + reproduction check
│   └── *.py                    # the scripts in the table above
├── HANDOFF.md                  # team handoff notes (Arabic)
├── requirements.txt
└── README.md
```

## Individual contribution

> ✏️ **To complete by each team member.** Below are the commits per author from `git log --format='%an %s'`. Describe your own work in your own words in the blank lines.

**Aws_Khlaif**: 13 commits
- Project skeleton
- Download raw dataset
- Train/test split and EDA
- Preprocessing pipeline and model comparison
- KNN from scratch + verification against sklearn
- Experiments 1 (scaling) and 3 (tuning)
- Experiments 1, 3 results + experiment 4 (metrics and threshold)
- Experiment 4: metrics and threshold selection
- Experiments 2, 5, 6 + imputation in preprocessing
- Experiments 2, 5, 6 + HANDOFF document
- Initial commit
- Merge GitHub initial commit
- Add project status summary to HANDOFF

_Description of my contribution:_ ______________________________________________

**emad-jararaa**: 4 commits (each carries a `Co-Authored-By: Claude` trailer)
- Final test evaluation, reproducible final model, pinned environment
- Error analysis, gender ablation (Exp. 8), calibration figure
- Data dictionary + HANDOFF corrections
- Streamlit app for the counsellor (task 3)

_Description of my contribution:_ ______________________________________________

_Shared work (problem definition, decisions, report):_ ______________________________________________

## AI assistance disclosure

> ⚠️ **Draft: edit this text to match how we actually used AI before submitting.**

An AI assistant (Claude) was used to help plan the project, write parts of the code, and explain concepts. All results were run and checked on our own machines. We discussed the decisions ourselves (decision time, cost of errors, choice of model) and can justify them.

## License

See [`LICENSE`](LICENSE).
