# Early Warning of Student Dropout at Enrollment

**Data Mining & Machine Learning: Semester Project. An-Najah National University**
*Draft. Authors: [name 1], [name 2]. Date: [date]*

---

## 1. Problem

Some students leave university before finishing their degree. A counsellor can offer support, but only to a limited number of students. We built a decision aid for this situation.

- **User:** the academic counsellor.
- **Decision:** refer a new student to a follow-up and support programme, or not.
- **Decision time:** at enrollment. Only information known at that moment may be used, so semester results are excluded.
- **Target:** `dropout = 1` if the student's final status is *Dropout*, and 0 if it is *Graduate* or *Enrolled*.
- **Cost of errors:** missing a student who will drop out (false negative, FN) is worse than an unnecessary alert (false positive, FP). An unnecessary alert costs one counselling meeting. We set FN = 5 and FP = 1, and we choose the model and threshold that minimise **cost = 5·FN + FP**.

## 2. Data

We use the UCI dataset *Predict Students' Dropout and Academic Success* (id 697, CC BY 4.0). It describes 4,424 students of one Portuguese higher-education institution with 36 features and no missing values. Every column, its role and its processing are listed in `docs/data_dictionary.md`.

**Split.** Before any exploration, we held out a stratified 20% test set (885 students, `SEED = 42`). All exploration, tuning and model choices used only the 3,539 training students. The test set was used once, at the end (Section 7).

**Class balance.** 32.1% of training students dropped out. This is imbalanced but not extreme. A model that always predicts "stays" is correct 67.9% of the time and finds no dropouts, so accuracy is not a useful measure here. We report ROC-AUC, PR-AUC, precision, recall and cost.

**Feature types.** Many integer columns are codes, not quantities. For example, `Course = 9500` means Nursing. We treat 8 such columns as categorical (one-hot), 8 as binary (0/1) and 7 as numeric (standardised). Several categorical columns have many rare codes: *Father's occupation* has 43 codes in the training set, and 31 of them each cover less than 1% of students. Codes below 1% are merged into one "infrequent" column. The 23 features become 92 model columns.

**Outliers.** We kept outliers because they are real values. For example, 9.6% of students are outside the interquartile fence for age (range 17 to 62), and age is one of the strongest predictors.

## 3. Leakage

The dataset contains 12 columns about the first and second semesters (units enrolled, evaluated, approved, and grade average). These values are **not known at enrollment**. Figure 1 shows the ROC-AUC of each column used alone. `Curricular units 2nd sem (approved)` reaches 0.853 alone, while the best enrollment-time column (`Age at enrollment`) reaches 0.666. A model with these columns would look much better than it can be in practice. We removed all 12 columns. We also removed `Nacionality`: it duplicates the binary column `International`, and 97.6% of students share one value.

![Figure 1. ROC-AUC of each column used alone (training set). Semester columns are far stronger than any enrollment-time column.](figures/eda_06_single_feature_auc.png)

Experiment 6 (Table 1) measures the effect. Adding the first-semester columns raises ROC-AUC from 0.821 to 0.903, and adding both semesters raises it to 0.921. This also shows a real trade-off: waiting one semester gives a more accurate model but a later intervention.

Two kept columns are uncertain: `Tuition fees up to date` and `Debtor`. We do not know whether they are recorded at enrollment or later. Removing them lowers ROC-AUC from 0.821 to 0.768. We keep them and report this as a main limitation (Section 9).

**Table 1. Experiment 6: which information is allowed (Logistic Regression, 5-fold CV on train)**

| Feature set | Features | ROC-AUC | PR-AUC |
|---|---|---|---|
| **A: enrollment only (used)** | 23 | **0.821** | 0.734 |
| B: A without fees / debtor | 21 | 0.768 | 0.610 |
| C: A + 1st semester | 29 | 0.903 | 0.855 |
| D: A + both semesters (leaky) | 35 | 0.921 | 0.880 |

**Other leakage controls.** We split before exploration. All preprocessing (imputation, one-hot, scaling) is part of a scikit-learn `Pipeline`, so it is fitted inside each training fold and never sees validation or test rows.

## 4. Methodology

**Pipeline.** Categorical features: impute the most frequent code, then one-hot. Numeric features: impute the training median, then standardise. Binary features: impute the most frequent value. The training data has no missing values. Imputation is there to protect the deployed model (Experiment 5).

**Evaluation.** All comparisons use stratified 5-fold cross-validation on the training set with a fixed seed. For thresholds and confusion matrices we use out-of-fold predictions: each training student is scored by a model that did not see that student.

**Models.** We compared a majority-class baseline with six classifiers: k-nearest neighbours (KNN), Gaussian Naive Bayes, a decision tree, a random forest, logistic regression (LR), and an RBF support vector machine (SVM). With default settings, LR had the highest ROC-AUC (0.821), followed by the random forest (0.818) and the SVM (0.813). The default decision tree reached 1.000 on the training folds but only 0.656 on validation, which is a clear case of overfitting.

**KNN from scratch.** We implemented KNN with NumPy (Euclidean distance, sort, the k nearest, majority vote) and checked it against scikit-learn's `KNeighborsClassifier` (k = 5) on a validation split of the training set (708 students). The two agreed on 100% of the predictions, and the largest difference in predicted probability was 0.0000. Both reached the same ROC-AUC (0.719). A small example can be checked by hand: five points, the query (3, 3) and k = 3. Two of the three nearest neighbours are dropouts, so the model predicts dropout with probability 0.67 (`src/knn_scratch.py`).

## 5. Experiments

### 5.1 Experiment 1: raw vs scaled features

**Question:** does feature scaling matter, and for which models? **Result (Figure 2):** scaling raised the SVM's ROC-AUC from 0.719 to 0.813 and KNN's from 0.639 to 0.703. It did not change the decision tree (0.763 both) or LR (0.821 both).

**Explanation.** Distance-based models depend on units. Without scaling, a few wide-range columns (grades on a 0–200 scale, age) dominate the distance. A tree compares one column with a cut-off ("age > 23"), so units do not matter. LR can compensate for units through its weights.

![Figure 2. Experiment 1: ROC-AUC with raw and scaled features.](figures/exp1_scaling.png)

### 5.2 Experiment 2: feature selection vs PCA

**Question:** do fewer features help? We compared keeping the top-k columns by mutual information with PCA to k components.

| Columns kept | LR ROC-AUC | KNN ROC-AUC |
|---|---|---|
| All 92 | **0.8215** | 0.759 |
| Top 50 (mutual information) | 0.814 | 0.759 |
| Top 30 | 0.806 | **0.769** |
| Top 10 | 0.786 | 0.722 |
| PCA, 50 components | 0.813 | 0.759 |
| PCA, 10 components | 0.718 | 0.708 |

- **LR:** selection did not help, because regularisation already gives weak columns small weights.
- **KNN:** keeping 30 columns improved it. Weak columns add noise to the distance (the curse of dimensionality).
- **PCA:** at the same size, PCA was weaker than selection, because it is unsupervised. It keeps the directions with the most variance, not the most information about dropout.
- **Strongest columns by mutual information:** `Tuition fees up to date` (0.091), `Age at enrollment` (0.056), `Debtor` (0.041), `Scholarship holder` (0.041).

### 5.3 Experiment 3: tuning, underfitting and overfitting

We tuned each model with a grid search (5-fold CV, ROC-AUC). Figure 3 shows the effect of one complexity setting.

- **Decision tree depth:** at depth 1 the model underfits (train 0.646, validation 0.646). Validation is highest at depth 4 (0.772). With no depth limit the tree overfits (train 1.000, validation 0.656).
- **KNN neighbours:** k = 1 overfits (train 1.000, validation 0.609). Validation is best around k = 51 (0.757). At k = 501, train and validation meet (0.747 and 0.744) and start to fall, which is the beginning of underfitting.

![Figure 3a. Decision tree: train and validation ROC-AUC by maximum depth.](figures/exp3_tree_depth.png)

![Figure 3b. KNN: train and validation ROC-AUC by number of neighbours.](figures/exp3_knn_k.png)

**Table 2. Tuned models (5-fold CV ROC-AUC on train)**

| Model | Best settings | Validation | Train |
|---|---|---|---|
| **Logistic Regression** | C = 0.1 | **0.8215 ± 0.0054** | 0.838 |
| Random Forest | min leaf 5, sqrt features | 0.8195 ± 0.0078 | 0.942 |
| SVM (RBF) | C = 1, γ = 0.01 | 0.8172 ± 0.0043 | 0.850 |
| Naive Bayes | var_smoothing = 0.01 | 0.7877 ± 0.0062 | 0.798 |
| Decision Tree | depth 5, min leaf 30 | 0.7804 ± 0.0143 | 0.799 |
| KNN | k = 51, distance weights | 0.7589 ± 0.0086 | 1.000* |

\* With distance weights, each training student is its own nearest neighbour at distance 0, so the training score has no meaning.

Validation values here are the mean of the five fold AUCs (± standard deviation). Tables 1 and 3 use the AUC of the pooled out-of-fold predictions instead, which gives 0.821 for the same Logistic Regression.

### 5.4 Experiment 4: metrics and threshold

The default threshold of 0.5 treats both errors as equally costly. Our costs are 5:1, so we scanned thresholds from 0.05 to 0.95 on the out-of-fold LR predictions and chose the one with the lowest cost (Figure 4).

**Table 3. Logistic Regression, out-of-fold on train (3,539 students)**

| Rule | Threshold | Precision | Recall | F1 | FN | FP | Cost |
|---|---|---|---|---|---|---|---|
| Default | 0.50 | 0.764 | 0.485 | 0.593 | 586 | 170 | 3,100 |
| Maximum F1 | 0.30 | 0.581 | 0.727 | 0.646 | 310 | 597 | 2,147 |
| **Minimum cost (5:1)** | **0.20** | 0.475 | **0.878** | 0.616 | **139** | 1,105 | **1,800** |

The threshold of 0.20 misses 139 dropouts instead of 586, at the price of more unnecessary meetings. The choice depends on the cost ratio. A 1:1 ratio gives a threshold of 0.53, close to the default, which is a useful sanity check. Ratios of 2:1, 3:1, 5:1 and 10:1 give 0.30, 0.25, 0.20 and 0.09.

![Figure 4. Experiment 4: total cost, precision and recall by threshold (Logistic Regression, out-of-fold).](figures/exp4_threshold_cost.png)

### 5.5 Experiment 5: robustness

We trained on 80% of the training set and damaged the remaining 20% (708 students). Clean data gave ROC-AUC 0.831, recall 0.886 and an alert rate of 57.5% (Figure 5).

- **Missing values, failure case 1:** without imputation, the pipeline **crashed** on the first missing value (`ValueError`). With imputation it ran, but performance fell as more cells were missing: ROC-AUC 0.820 at 10% missing, 0.774 at 30% and 0.710 at 50%. Recall fell to 0.551 at 50%. The reason is that imputation fills gaps with a typical student's values. The mean score dropped from 0.320 to 0.212, so **students with missing data look safer than they are**.
- **Noise:** adding Gaussian noise of 0.5 standard deviations to numeric features barely changed ROC-AUC (0.829). At 2 standard deviations it was 0.790.
- **Shift, failure case 2:** adding 5 points to the unemployment rate did not change the ranking (ROC-AUC 0.831), but the alert rate rose from 57.5% to 67.5% with no change in the students. The macro-economic features describe the enrollment year, not the student.
- **Dependence on fees:** setting every student to "fees paid, not a debtor" lowered ROC-AUC to 0.770. The model relies heavily on these two columns.

![Figure 5. Experiment 5: ROC-AUC and recall under missing values and noise.](figures/exp5_robustness.png)

## 6. Model and threshold choice

LR, the random forest and the SVM had almost the same ROC-AUC (0.8215, 0.8195 and 0.8172). The differences are smaller than the fold-to-fold standard deviations (Table 2). We chose **Logistic Regression (C = 0.1)** for three reasons:

- **Little overfitting:** a train–validation gap of 0.838 vs 0.8215, against 0.942 vs 0.8195 for the random forest.
- **It gives a score that can be thresholded.**
- **Its weights can be explained to a counsellor.**

The threshold is **0.20**, from Experiment 4. Both choices were fixed before the test set was opened.

## 7. Final result on the test set

We trained the chosen pipeline on all 3,539 training students and evaluated it once on the 885 test students.

**Table 4. Test set (885 students, dropout rate 32.1%)**

| | Precision | Recall | F1 | ROC-AUC | PR-AUC | FN | FP | Cost |
|---|---|---|---|---|---|---|---|---|
| **LR, threshold 0.20** | 0.479 | **0.866** | 0.617 | **0.841** | 0.752 | **38** | 268 | **458** |
| LR, threshold 0.50 | 0.796 | 0.521 | 0.630 | 0.841 | 0.752 | 136 | 38 | 718 |
| Baseline (always "stays") | 0 | 0 | 0 | 0.500 | 0.321 | 284 | 0 | 1,420 |
| Alert everyone | 0.321 | 1.000 | 0.486 | 0.500 | 0.321 | 0 | 601 | 601 |

- **Cost:** the model costs 458, against 1,420 for the baseline and 601 for alerting everyone.
- **Alerts:** it flags 58.1% of students and finds 86.6% of those who drop out.

**Test vs cross-validation.**
- ROC-AUC on the test set was 0.841, against 0.821 in CV. A 95% bootstrap interval for the test ROC-AUC (2,000 resamples) is [0.812, 0.868]. It contains the CV value, so the difference is consistent with chance in a sample of 885 students.
- At threshold 0.20 the operating numbers were very close to CV: precision 0.479 vs 0.475, recall 0.866 vs 0.878, and cost per student 0.518 vs 0.509. The threshold carried over to new data.

**Calibration (Figure 6).**
- **Brier score:** 0.142, against 0.218 for a no-skill model that always predicts the base rate.
- **On average** the scores match reality: the mean test score is 0.329 and the observed dropout rate is 0.321.
- **The middle range is too high.** Students with scores of 0.2–0.3 (mean 0.244) dropped out at a rate of 0.194, and those with scores of 0.3–0.4 (mean 0.345) at 0.310.
- **The 0.6–0.7 range is too low:** mean 0.666, observed 0.788. That bin has only 33 students.

A score of 0.30 therefore corresponds to a risk somewhat below 30%. The score is an **approximate risk level**, not an exact probability, and the application says so.

![Figure 6. Calibration curve and score distribution on the test set.](figures/final_calibration.png)

## 8. Error analysis and fairness

**What the model relies on.** Figure 7 shows the largest LR weights. Paying fees on time has the largest weight (−2.07 toward "stays"). Next come holding a scholarship (−0.91) and being a debtor (+0.65). Being male has a weight of +0.53.

![Figure 7. The ten largest positive and negative LR weights (red = higher dropout risk).](figures/error_lr_coefficients.png)

**Who is missed.**
- **Missed dropouts look like students who stay.** The 38 missed dropouts (FN) are young (mean age 20.9), 44.7% hold a scholarship, all paid their fees, and none is a debtor. Correctly cleared students (TN) look the same: mean age 20.2, 53.5% scholarship, all paying fees.
- **Correctly flagged dropouts (TP) are different:** mean age 28.0, 4.9% scholarship, 60.2% paying fees, 21.1% debtors.

**Three examples.** We chose them with a fixed rule: the two misses with the lowest score and the false alarm with the highest. Each factor's push is measured against the average training student, w·(z − mean).
- **The two missed students** (scores 0.048 and 0.056) were pushed down mainly by their scholarship (−0.69) and their course (Nursing −0.53, Social Service −0.36).
- **The false alarm** (score 0.947) was pushed up by unpaid fees (+1.83), debt (+0.57), the Basic Education course (+0.50) and admission as a student over 23 (+0.45).

### Summary of the error analysis

The error analysis on the test set shows that the students the system missed (38 students who dropped out without an alert) are very similar to students who stayed. Most of them are young, about half hold a scholarship, and all of them paid their fees and had no debts. In other words, the enrollment data alone does not contain what distinguishes them from students who continue. Experiment 6 supports this: adding first-semester results raises ROC-AUC from 0.82 to 0.90. A large part of the information that predicts dropout only becomes available after studies begin.

On the other side, the system raises many alerts for students who in fact stayed, especially older students, students who had not paid their fees, and students in some courses. The model relies heavily on fee payment, scholarship and debt.

Some patterns need attention for fairness:
- A male student who will not drop out receives an alert in 72% of cases, against 33% for a female student.
- The rate is 81% for students aged 25 or older, against 37% for younger students.
- The model misses more than half of the dropouts among scholarship holders.

When we removed the gender variable, the gap in false alarms between the sexes fell by about half (from 40 to 21 percentage points), with a small drop in performance (ROC-AUC from 0.821 to 0.817). The gap did not disappear, because actual dropout rates differ and other variables are related to gender.

The same patterns appeared in the validation data (Experiment 5), which shows that they are stable properties of the model and not chance. We therefore recommend using the system as an aid for the academic counsellor, not as a decision tool. The absence of an alert should not be used to exclude a student from follow-up, especially scholarship holders.

**Table 5. Sub-groups on the test set (threshold 0.20), compared with Experiment 5**

| Group | n | Actual dropout | Alert rate | False-alarm rate (FPR) | Recall | Recall in Exp. 5 |
|---|---|---|---|---|---|---|
| Age < 25 | 652 | 23.5% | 46.6% | 37.1% | 0.778 | 0.814 |
| Age ≥ 25 | 233 | 56.2% | 90.1% | 81.4% | 0.969 | 0.980 |
| Female | 564 | 24.5% | 44.7% | 33.3% | 0.797 | 0.813 |
| Male | 321 | 45.5% | 81.6% | 72.0% | 0.932 | 0.957 |
| Scholarship holders | 231 | 12.6% | 15.6% | 11.9% | **0.414** | 0.476 |

**Experiment 8: the model without gender** (5-fold CV on train only; the final model is unchanged).

| | ROC-AUC | Cost at 0.20 | FPR female | FPR male | Gap | Recall female | Recall male |
|---|---|---|---|---|---|---|---|
| With gender (final) | 0.821 | 1,800 | 0.347 | 0.747 | 0.400 | 0.809 | 0.950 |
| Without gender | 0.817 | 1,850 | 0.419 | 0.629 | 0.210 | 0.849 | 0.906 |

- **ROC-AUC:** the paired difference per fold was −0.004 ± 0.005, which is within noise.
- **The trade-off:** removing gender lowers false alarms for male students but raises them for female students. Choosing between these options is a policy decision, not only a technical one.

## 9. Limitations

1. **Enrolled students are counted as "not dropout".** They had not left when the data was collected, but some may leave later.
2. **Timing of fee and debt data.** We do not know whether `Tuition fees up to date` and `Debtor` are known at enrollment. They are the model's strongest features. Without them, ROC-AUC falls from 0.821 to 0.768.
3. **Macro-economic features** (unemployment, inflation, GDP) take only 9–10 distinct values, one per enrollment year. A change in them shifts the alert rate without any change in the students (57.5% → 67.5% in Experiment 5).
4. **Many alerts.** The model flags about 58% of students. This follows from the 5:1 cost ratio, but it may exceed counselling capacity. A different ratio gives a different threshold (Section 5.4).
5. **Fairness.** False-alarm rates differ by gender (72% vs 33%) and age (81% vs 37%). Scholarship holders who drop out are often missed (recall 0.414).
6. **Calibration.** The score is only roughly calibrated (Section 7) and should not be read as an exact probability.
7. **One institution, one country.** All students come from one Portuguese institution. The model may not transfer to other universities.
8. **Uninformative feature kept.** `Educational special needs` was kept although 98.8% of students share one value and its single-feature ROC-AUC is 0.501. It adds nothing, but it does not harm the model.

## Appendix A: Experiment log

Every experiment appends its settings and results to `reports/experiment_log.csv`, including failures (for example the crash without imputation in Experiment 5). The log has one row per result, with the columns `timestamp, experiment, setting, metric, value`. A free-text note is a row with `metric = note`. An earlier version of the logger wrote a file that could not be parsed. That file is kept unchanged as `reports/experiment_log_legacy.csv`, and `src/migrate_experiment_log.py` converted it without losing any value (857 values and 28 notes). The code, the run order and the fixed seed are documented in `README.md`.

## Appendix B: AI assistance disclosure

> ⚠️ Draft: edit to match how we actually used AI before submitting.

An AI assistant (Claude) was used to help plan the project, write parts of the code, and explain concepts. All results were run and checked on our own machines. We discussed the decisions ourselves (decision time, cost of errors, choice of model) and can justify them.

---

## Appendix C: Source of every number

All paths are relative to the repository root. "Row" means a data row of the CSV. Log references give `experiment / setting / metric` in `reports/experiment_log.csv` (long format). Some entries were logged twice (the original run and a re-run under WSL). The two runs agree on 471 of 480 numeric entries. The other 9 differ only in the fourth decimal (at most 0.0003, mostly KNN), which does not change any number in this report. "Derived" means a sum or ratio of the listed values.

| Section | Number(s) in the report | Source |
|---|---|---|
| 1 | FN = 5, FP = 1, threshold 0.20 | `reports/tables/decision.json` (`cost_fn`, `cost_fp`, `threshold`) |
| 2 | 4,424 students | Derived: 3,539 + 885 (below) |
| 2 | 36 features, no missing values | `docs/data_dictionary.md` (UCI metadata, `data/raw/uci_variables.csv`) ‡ |
| 2 | 3,539 training students | `reports/tables/exp4_threshold_scan.csv`, any row: TP + FP + FN + TN |
| 2 | 885 test students | `reports/tables/final_test_metrics.csv`, row `Logistic Regression (t=0.2)`: TP + FP + FN + TN; `reports/test_predictions.csv`, 885 rows |
| 2 | 32.1% dropout (train); 67.9% majority accuracy | `reports/tables/models_cv_comparison.csv`, row `Baseline (majority)`, `val_accuracy` = 0.679; derived 1137 / 3539 from `exp4_metrics_default_threshold.csv`, Baseline `FN` |
| 2 | 8 / 8 / 7 features; 23 → 92 columns | `reports/tables/exp6_feature_sets.csv` (A: `n_features` 23); `reports/tables/exp2_features.csv`, row `all` (`n` 92); `reports/tables/error_lr_coefficients.csv` (92 rows); group sizes from `src/config.py` ‡ |
| 2 | 43 codes, 31 rare (Father's occupation) | `reports/tables/eda_categorical_summary.csv`, row `Father's occupation` |
| 2 | 9.6% age outliers, range 17–62 | `reports/tables/eda_outliers.csv`, row `Age at enrollment` |
| 3 | 0.853, 0.666 | `reports/tables/eda_single_feature_auc.csv`, rows `Curricular units 2nd sem (approved)`, `Age at enrollment` |
| 3 | 97.6% (Nacionality) | `docs/data_dictionary.md`, summary ‡ |
| 3, T1 | 0.821/0.734, 0.768/0.610, 0.903/0.855, 0.921/0.880; 23/21/29/35 | `reports/tables/exp6_feature_sets.csv`, Logistic Regression rows A–D (`roc_auc`, `pr_auc`, `n_features`) |
| 4 | 708; 100%; 0.0000; 0.719; 0.67 (k = 5; toy k = 3) | `reports/experiment_log.csv`: `KNN scratch / vs sklearn \| k=5, validation split of train /` `n_validation`, `agreement`, `max_prob_diff`, `auc_scratch` = `auc_sklearn`; `KNN scratch / toy example \| query (3,3), k=3 / p_dropout` |
| 4 | 0.821, 0.818, 0.813, 1.000 / 0.656 | `reports/tables/models_cv_comparison.csv` (`val_roc_auc`; Decision Tree `train_roc_auc`, `val_roc_auc`) |
| 5.1 | 0.719 → 0.813 (SVM), 0.639 → 0.703 (KNN), 0.763, 0.821 | `reports/tables/exp1_scaling.csv`, `roc_auc` (raw / scaled rows) |
| 5.2 | All values in the table | `reports/tables/exp2_features.csv` (`auc` for `all`, `select` 50/30/10, `pca` 50/10) |
| 5.2 | 0.091, 0.056, 0.041, 0.041 | `reports/tables/exp2_mutual_info.csv`, top 4 rows |
| 5.3 | 0.646/0.646, 0.772, 1.000/0.656 (tree) | `reports/experiment_log.csv`: `E3 validation curve / Decision Tree: effect of max_depth \| max_depth=1`, `=4`, `=None` / `train_auc`, `val_auc` |
| 5.3 | 1.000/0.609, 0.757, 0.747/0.744 (KNN) | `reports/experiment_log.csv`: `E3 validation curve / KNN: effect of k \| n_neighbors=1`, `=51`, `=501` / `train_auc`, `val_auc` |
| 5.3, T2 | All values in Table 2 | `reports/tables/exp3_tuned_models.csv` (`val_auc`, `val_auc_std`, `train_auc`, `best_params`) |
| 5.4, T3 | All values in Table 3 | `reports/tables/exp4_threshold_scan.csv`, rows `threshold` = 0.5, 0.3, 0.2 |
| 5.4 | 0.53, 0.30, 0.25, 0.20, 0.09 | Derived from `exp4_threshold_scan.csv`: threshold minimising r·FN + FP for r = 1, 2, 3, 5, 10 |
| 5.5 | 708; 0.831, 0.886, 57.5% | `reports/tables/exp5_robustness.csv`, row `clean` (`n`, `auc`, `recall`, `alert_rate`) |
| 5.5 | crash (`ValueError`) | `reports/experiment_log.csv`: `E5 robustness / missing 5% \| no imputer / note` |
| 5.5 | 0.820, 0.774, 0.710; recall 0.551; mean score 0.320 → 0.212 | `exp5_robustness.csv`, rows `missing values` 10%/30%/50% (`auc`, `recall`, `mean_prob`) and `clean` (`mean_prob`) |
| 5.5 | 0.829, 0.790 | `exp5_robustness.csv`, rows `noise` 0.5 / 2.0 × std |
| 5.5 | 0.831, 57.5% → 67.5%; 0.770 | `exp5_robustness.csv`, rows `unemployment +5`, `everyone pays fees` |
| 6 | 0.8215 / 0.8195 / 0.8172; 0.838, 0.942 | `reports/tables/exp3_tuned_models.csv` |
| 7, T4 | All values in Table 4; 58.1% | `reports/tables/final_test_metrics.csv` (all four rows; `alert_rate`) |
| 7 | 0.841 vs 0.821; 0.479 vs 0.475; 0.866 vs 0.878; 0.518 vs 0.509 | `reports/tables/final_test_vs_cv.csv` (`test`, `cv_oof_train`) |
| 7 | [0.812, 0.868], 2,000 resamples | `reports/tables/final_bootstrap_ci.csv`, row `roc_auc` (`src/bootstrap_ci.py`) |
| 7 | Brier 0.142, no-skill 0.218 | `reports/experiment_log.csv`: `FINAL test / Logistic Regression \| calibration / brier`, `brier_no_skill` |
| 7 | Mean score 0.329 | Derived: mean of `score` in `reports/test_predictions.csv` |
| 7 | 0.244 / 0.194, 0.345 / 0.310, 0.666 / 0.788, n = 33 | `reports/tables/final_calibration_bins.csv`, rows 3, 4, 7 |
| 8 | −2.07, −0.91, +0.65, +0.53 | `reports/tables/error_lr_coefficients.csv` (`coef`) |
| 8 | FN: 38, 20.9, 44.7%, 100%, 0%; TN: 20.2, 53.5%, 100%; TP: 28.0, 4.9%, 60.2%, 21.1% | `reports/error_groups.csv` (`n`, `mean_age`, `pct_scholarship`, `pct_fees_up_to_date`, `pct_debtor`) |
| 8 | 0.048, 0.056, 0.947; −0.69, −0.53, −0.36; +1.83, +0.57, +0.50, +0.45 | `reports/tables/error_examples.csv` (`score`, `w_x_(z-mean)`) |
| 8 | 0.82 → 0.90 | `reports/tables/exp6_feature_sets.csv`, LR rows A and C |
| 8, T5 | 72% / 33%, 81% / 37%, all Table 5 values | `reports/tables/error_subgroups_test_vs_exp5.csv` (`test_n`, `test_true_rate`, `test_alert_rate`, `test_fpr`, `test_recall`, `exp5_recall`) |
| 8 | Table "Experiment 8"; 40 → 21 points | `reports/tables/exp8_no_gender.csv` (`roc_auc`, `cost`, `female_fpr`, `male_fpr`, `fpr_gap_male_minus_female`, `female_recall`, `male_recall`) |
| 8 | −0.004 ± 0.005 | `reports/experiment_log.csv`: `E8 no gender (CV) / paired AUC difference (without - with) / mean`, `std` |
| 9 | 0.821 → 0.768 | `exp6_feature_sets.csv`, LR rows A and B |
| 9 | 9–10 distinct values | `docs/data_dictionary.md` (computed on `train.csv`) ‡ |
| 9 | 57.5% → 67.5%; 58%; 72%/33%, 81%/37%, 0.414 | `exp5_robustness.csv`; `final_test_metrics.csv`; `error_subgroups_test_vs_exp5.csv` |
| 9 | 98.8%, 0.501 | `docs/data_dictionary.md` (share) ‡; `reports/tables/eda_single_feature_auc.csv`, row `Educational special needs` |

‡ This number comes from a file outside `reports/` (`docs/`, `src/config.py`, or `data/raw/`). It was computed from the training data or the UCI metadata only.
