# Data Dictionary: Student Dropout Early-Warning System

**Source:** UCI Machine Learning Repository, *Predict Students' Dropout and Academic Success* (id 697, DOI 10.24432/C5MC89, CC BY 4.0). 4,424 students from one Portuguese higher-education institution, 36 features + 1 target, no missing values.

**Where each column below comes from**
- **Description:** `data/raw/uci_variables.csv` (official UCI text; long code lists are shortened, and the full lists are in that file).
- **UCI type:** UCI metadata.
- **Role:** the feature groups in `src/config.py` (`CATEGORICAL`, `BINARY`, `NUMERIC`, `SEM1`, `SEM2`, `DROPPED`).
- **Processing:** `src/preprocessing.py`.
- **1-feature AUC:** ROC-AUC of that column alone on the **training set** (`reports/tables/eda_single_feature_auc.csv`). 0.5 = no signal.

**Decision point:** the counsellor decides **at enrollment**, so only information known at that moment may be used.

## Processing per role

| Role | Processing (fitted inside every CV training fold via `Pipeline`) |
|---|---|
| **categorical** | Impute most frequent code, then one-hot (`OneHotEncoder(min_frequency=0.01, handle_unknown="infrequent_if_exist")`). Codes seen in < 1% of the training fold are merged into one "infrequent" column, and unseen codes go there too. The codes are labels, not quantities. |
| **binary** | Impute most frequent value, then kept as 0/1 (no scaling). |
| **numeric** | Impute training median, then `StandardScaler`. Outliers are **kept** (real values: mature students, grades on a 0–200 scale). |
| **removed-leakage** | Dropped from the model. The value is not known at enrollment. |
| **removed-constant** | Dropped from the model (see the summary for the exact reason). |
| **target** | Converted to the binary label `dropout`. |

## All columns

| # | Column | Description (UCI) | UCI type | Role | Processing | 1-feature AUC |
|---|---|---|---|---|---|---|
| 1 | Marital Status | 1 single, 2 married, 3 widower, 4 divorced, 5 facto union, 6 legally separated | Integer | categorical | one-hot → 4 columns | 0.534 |
| 2 | Application mode | Admission route, 18 codes (e.g. 1 = 1st phase general contingent, 39 = over 23 years old, 42 = transfer) | Integer | categorical | one-hot → 10 columns | 0.665 |
| 3 | Application order | Application order (between 0 = first choice and 9 = last choice) | Integer | numeric | median impute, standardise (treated as ordered) | 0.539 |
| 4 | Course | Degree programme, 17 codes (e.g. 9500 Nursing, 9147 Management, 9119 Informatics Engineering) | Integer | categorical | one-hot → 17 columns | 0.658 |
| 5 | Daytime/evening attendance | 1 = daytime, 0 = evening | Integer | binary | kept 0/1 | 0.526 |
| 6 | Previous qualification | Highest qualification before enrolling, 17 codes (e.g. 1 = secondary education) | Integer | categorical | one-hot → 5 columns | 0.561 |
| 7 | Previous qualification (grade) | Grade of previous qualification (between 0 and 200) | Continuous | numeric | median impute, standardise | 0.541 |
| 8 | Nacionality | Nationality, 21 codes (1 = Portuguese, …) | Integer | **removed-constant** | dropped | not measured |
| 9 | Mother's qualification | Mother's education level, 29 codes | Integer | categorical | one-hot → 9 columns | 0.592 |
| 10 | Father's qualification | Father's education level, 34 codes | Integer | categorical | one-hot → 8 columns | 0.590 |
| 11 | Mother's occupation | Mother's occupation, 32 codes (0 = student, …) | Integer | categorical | one-hot → 11 columns | 0.577 |
| 12 | Father's occupation | Father's occupation, 46 codes (0 = student, …) | Integer | categorical | one-hot → 13 columns | 0.581 |
| 13 | Admission grade | Admission grade (between 0 and 200) | Continuous | numeric | median impute, standardise | 0.555 |
| 14 | Displaced | 1 = yes, 0 = no | Integer | binary | kept 0/1 | 0.559 |
| 15 | Educational special needs | 1 = yes, 0 = no | Integer | binary | kept 0/1 | 0.501 |
| 16 | Debtor | 1 = yes, 0 = no | Integer | binary ⚠️ | kept 0/1. Timing uncertain (`SUSPECT`), tested in Exp. 6 | 0.582 |
| 17 | Tuition fees up to date | 1 = yes, 0 = no | Integer | binary ⚠️ | kept 0/1. Timing uncertain (`SUSPECT`), tested in Exp. 6 | 0.646 |
| 18 | Gender | 1 = male, 0 = female | Integer | binary | kept 0/1. Fairness issue, see Exp. 8 | 0.603 |
| 19 | Scholarship holder | 1 = yes, 0 = no | Integer | binary | kept 0/1 | 0.613 |
| 20 | Age at enrollment | Age of student at enrollment | Integer | numeric | median impute, standardise | 0.666 |
| 21 | International | 1 = yes, 0 = no | Integer | binary | kept 0/1 | 0.502 |
| 22 | Curricular units 1st sem (credited) | Number of curricular units credited in the 1st semester | Integer | **removed-leakage** | dropped (used only in Exp. 6, set C/D) | 0.508 |
| 23 | Curricular units 1st sem (enrolled) | Number of curricular units enrolled in the 1st semester | Integer | **removed-leakage** | dropped (Exp. 6 only) | 0.606 |
| 24 | Curricular units 1st sem (evaluations) | Number of evaluations to curricular units in the 1st semester | Integer | **removed-leakage** | dropped (Exp. 6 only) | 0.535 |
| 25 | Curricular units 1st sem (approved) | Number of curricular units approved in the 1st semester | Integer | **removed-leakage** | dropped (Exp. 6 only) | **0.816** |
| 26 | Curricular units 1st sem (grade) | Grade average in the 1st semester (between 0 and 20) | Integer* | **removed-leakage** | dropped (Exp. 6 only) | **0.768** |
| 27 | Curricular units 1st sem (without evaluations) | Number of curricular units without evaluations in the 1st semester | Integer | **removed-leakage** | dropped (Exp. 6 only) | 0.517 |
| 28 | Curricular units 2nd sem (credited) | Number of curricular units credited in the 2nd semester | Integer | **removed-leakage** | dropped (Exp. 6, set D only) | 0.510 |
| 29 | Curricular units 2nd sem (enrolled) | Number of curricular units enrolled in the 2nd semester | Integer | **removed-leakage** | dropped (Exp. 6, set D only) | 0.611 |
| 30 | Curricular units 2nd sem (evaluations) | Number of evaluations to curricular units in the 2nd semester | Integer | **removed-leakage** | dropped (Exp. 6, set D only) | 0.569 |
| 31 | Curricular units 2nd sem (approved) | Number of curricular units approved in the 2nd semester | Integer | **removed-leakage** | dropped (Exp. 6, set D only) | **0.853** |
| 32 | Curricular units 2nd sem (grade) | Grade average in the 2nd semester (between 0 and 20) | Integer* | **removed-leakage** | dropped (Exp. 6, set D only) | **0.805** |
| 33 | Curricular units 2nd sem (without evaluations) | Number of curricular units without evaluations in the 2nd semester** | Integer | **removed-leakage** | dropped (Exp. 6, set D only) | 0.520 |
| 34 | Unemployment rate | Unemployment rate (%) | Continuous | numeric | median impute, standardise. Macro value: 10 distinct values (one per enrollment year) | 0.502 |
| 35 | Inflation rate | Inflation rate (%) | Continuous | numeric | median impute, standardise. Macro value, 9 distinct values | 0.517 |
| 36 | GDP | GDP | Continuous | numeric | median impute, standardise. Macro value, 10 distinct values | 0.532 |
| — | **Target** | Dropout / Enrolled / Graduate at the end of the normal duration of the course | Categorical | **target** | → `dropout` = 1 if `Target == "Dropout"`, else 0 | — |
| — | `dropout` *(derived, not in UCI)* | Binary label used by every model. 32.1% = 1 in train | — | **target** | stratified 80/20 split, `SEED = 42` | — |

\* UCI lists these as Integer, but they are averages with decimals (float in the data).
\*\* The UCI text for this column says "1st semester". That's a typo in the source, and the column is the 2nd-semester one.

## Summary

### 23 features → 92 model columns

| Group | Features | Model columns after preprocessing |
|---|---|---|
| categorical | 8 | **77** (Course 17, Father's occupation 13, Mother's occupation 11, Application mode 10, Mother's qualification 9, Father's qualification 8, Previous qualification 5, Marital Status 4), including one "infrequent" column per feature where rare codes exist |
| binary | 8 | 8 |
| numeric | 7 | 7 |
| **Total** | **23** (`config.ENROLLMENT_FEATURES`) | **92** |

Many categorical codes are rare. Father's occupation, for example, has 43 codes in the training set, and 31 of them each cover fewer than 1% of students. Merging these into "infrequent" is what keeps the one-hot output at 77 columns instead of 189 (one per code seen in training).

### Why each removed column was removed (13 columns)

**12 semester columns (`SEM1` + `SEM2`): removed-leakage.** They record what happened *during* the first and second semesters (units enrolled, evaluated, approved, average grade). None of this is known when the counsellor decides at enrollment. They are also very strong: `2nd sem (approved)` alone reaches AUC 0.853, while the best enrollment-time column (`Age at enrollment`) reaches 0.666. Keeping them would make the model look far better than it can be in practice. Experiment 6 measures this: enrollment features AUC 0.821, + 1st semester 0.903, + both semesters 0.921.

**`Nacionality`: removed-constant (more precisely, near-constant and redundant).** 97.6% of training students have the same value (Portuguese), and the remaining 2.4% are spread over 18 other codes, almost all of them rare. The useful part of this information ("not Portuguese") is already in the binary column `International`, so keeping both would duplicate it.

### Columns kept but flagged
- **`Tuition fees up to date`, `Debtor` (`SUSPECT`):** it is not certain they are recorded at enrollment. Removing both lowers AUC from 0.821 to 0.768 (Exp. 6). This is a main limitation.
- **`Gender`:** used directly by the model (weight +0.53 for male). Removing it halves the male–female gap in false alarms at a small cost in AUC (Exp. 8).
- **`Unemployment rate`, `Inflation rate`, `GDP`:** these describe the enrollment year, not the student (10, 9 and 10 distinct values). Changing them shifts alerts without any real change in students (Exp. 5).
