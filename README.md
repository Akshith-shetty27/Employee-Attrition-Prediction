# Employee Attrition Prediction System

A machine learning system that predicts whether an employee is likely to leave an
organization and how likely that is, served through a Streamlit web app.

Built with Python and scikit-learn during a Machine Learning internship at
**Infobharat Interns**.

![Streamlit app: high-risk prediction](screenshots/03_high_risk_result.jpg)

**Results at a glance (held-out test set, 294 employees):** the deployed model catches
**72.3% of employees who left** (34 of 47) with ROC-AUC **0.748**, and its probabilities
are calibrated (Brier score 0.116 vs 0.134 for always guessing the average rate).

---

## Table of contents

1. [Project overview](#1-project-overview)
2. [Problem statement](#2-problem-statement)
3. [Project objectives](#3-project-objectives)
4. [Technologies used](#4-technologies-used)
5. [Dataset description](#5-dataset-description)
6. [Project architecture](#6-project-architecture)
7. [Data preprocessing methodology](#7-data-preprocessing-methodology)
8. [EDA findings](#8-eda-findings)
9. [Model training methodology](#9-model-training-methodology)
10. [Model performance comparison](#10-model-performance-comparison)
11. [Final model selection and justification](#11-final-model-selection-and-justification)
12. [Installation](#12-installation)
13. [How to run the project](#13-how-to-run-the-project)
14. [Streamlit interface screenshots](#14-streamlit-interface-screenshots)
15. [Future improvements](#15-future-improvements)

---

## 1. Project overview

The system takes nine pieces of information about an employee (age, department, monthly
income, years at the company, job satisfaction, work-life balance, performance rating,
overtime and distance from home) and returns:

- **Predicted attrition:** Yes / No
- **Attrition probability:** a calibrated percentage

The project covers the full workflow: data auditing, leakage-safe preprocessing,
exploratory analysis, cross-validated model tuning, probability calibration, test-set
evaluation, explainability and a validated prediction interface, with 31 automated tests.

## 2. Problem statement

Replacing an employee is costly, and people who leave often show warning signs
beforehand. HR teams want to know **which employees are at higher risk of leaving** so they
can start a conversation early.

Two things make this hard:

- **Imbalance:** only about 16% of employees in the data left. A model that always predicts
  "stays" is 84% accurate but useless, so accuracy cannot be the goal.
- **Asymmetric costs:** missing someone who is about to leave is usually worse than a false
  alarm. The model therefore prioritises **recall** (the share of leavers it catches).

## 3. Project objectives

- Audit the dataset and remove columns that carry no information or raise ethical concerns.
- Build preprocessing that cannot leak test information into training.
- Explore which factors are associated with attrition.
- Train and compare Logistic Regression and Random Forest with hyperparameter tuning and
  cross-validation, handling class imbalance.
- Evaluate with accuracy, precision, recall, F1 and ROC-AUC, prioritising recall.
- Explain which features drive predictions, without confusing correlation with causation.
- Serve predictions through a Streamlit app that validates inputs and reuses the exact
  training pipeline.

## 4. Technologies used

| Purpose | Tools |
|---|---|
| Language | Python 3.13 |
| Data handling | pandas, NumPy |
| Machine learning | scikit-learn (Pipeline, ColumnTransformer, GridSearchCV, CalibratedClassifierCV) |
| Class imbalance | imbalanced-learn (SMOTE inside an imblearn Pipeline) |
| Visualization | Matplotlib, Seaborn |
| Model persistence | Joblib |
| Web interface | Streamlit |
| Testing | pytest, Streamlit AppTest |

Exact versions are pinned in [`requirements.txt`](requirements.txt).
XGBoost and SHAP were considered but not used: with 1,176 training rows, the gap between
models was small compared with the gain from adding features (see section 10), and
permutation importance plus coefficients already answer the explainability question.

## 5. Dataset description

**Source:** [IBM HR Analytics Employee Attrition & Performance](https://www.kaggle.com/datasets/pavansubhasht/ibm-hr-analytics-attrition-dataset) (Kaggle).

> **Important:** this is a **fictional dataset created by IBM data scientists**. Results
> describe patterns in this dataset, not real employee behaviour.

| Property | Value |
|---|---|
| Rows × columns | 1,470 × 35 |
| Missing values | 0 |
| Duplicate rows | 0 |
| Target | `Attrition`: No 1,233 / Yes 237 (**16.12%** attrition) |

The CSV is not included in this repository. To retrain, download it and save it as
`data/employee_data.csv` (the app itself runs without it, using the saved model).

### Column audit: what was kept and why

| Column(s) | Decision | Reason |
|---|---|---|
| `EmployeeCount`, `StandardHours`, `Over18` | Dropped | A single value in every row |
| `EmployeeNumber` | Dropped | Row ID, describes nothing |
| `DailyRate`, `HourlyRate`, `MonthlyRate` | Excluded | No relationship with attrition (r = −0.057, −0.007, +0.015) or income; undocumented meaning |
| `Gender`, `MaritalStatus` | Excluded | Protected attributes; excluded for ethical reasons even though `MaritalStatus` is predictive |
| `JobLevel` | Excluded from benchmark | Duplicates `MonthlyIncome` (r = 0.95) |
| `PerformanceRating` | Kept (required) | Only values 3 and 4 occur, and attrition is 16.1% vs 16.4%: almost no signal |

**Leakage audit:** no column records information from after an employee left (such as an
exit date or reason). The dataset does not say when each feature was measured, so the
results are associations in a snapshot, not a true forecast.

### Two feature sets

- **App model (9 features):** exactly the inputs the Streamlit app collects, so the deployed
  model never has to invent missing values.
- **Benchmark model (24 features):** all remaining usable columns, used only to measure how
  much predictive power the 9-feature app model gives up.

## 6. Project architecture

```
Employee-Attrition-Prediction/
├── app.py                       # Streamlit interface (loads the saved model, never retrains)
├── data/
│   └── employee_data.csv        # downloaded separately (not in git)
├── models/
│   ├── best_model.joblib        # deployed pipeline: preprocessing + calibrated Random Forest
│   └── model_metadata.json      # threshold, features, all CV and test results
├── notebooks/
│   └── EDA_and_Modeling.ipynb   # narrative walkthrough with outputs
├── screenshots/                 # Streamlit interface screenshots
├── src/
│   ├── utils.py                 # paths, feature lists, valid input ranges (single source of truth)
│   ├── preprocessing.py         # load, clean, stratified split, ColumnTransformer
│   ├── eda.py                   # EDA tables and charts 01-08
│   ├── train_model.py           # tuning, calibration, threshold, model selection
│   ├── evaluate_model.py        # one-time test evaluation, explainability charts 09-14
│   └── predict.py               # input validation + prediction (used by the app and tests)
├── tests/
│   ├── test_predict.py          # validation, model loading and prediction tests
│   └── test_app.py              # headless Streamlit app tests
├── visuals/                     # all generated charts
├── pytest.ini
├── requirements.txt
└── README.md
```

**Workflow**

```
CSV ─► preprocessing.py ─► stratified 80/20 split ─┬─► train (1,176 rows) ─► train_model.py ─► best_model.joblib ─► predict.py ─► app.py
                                                   └─► test (294 rows) ───────────────────► evaluate_model.py (used once)
```

## 7. Data preprocessing methodology

1. **Loading:** the CSV starts with a byte-order mark, so it is read with `utf-8-sig`; the
   loader checks every required column exists and gives a clear message if the file is missing.
2. **Cleaning:** strip stray spaces, drop rows with a missing or invalid target, remove
   duplicates, drop constant and ID columns. (This dataset has none of these problems; the
   steps protect against future data.)
3. **Target encoding:** `Attrition` Yes → 1, No → 0.
4. **Stratified split:** 80% train / 20% test, keeping the attrition rate equal
   (train 16.16%, test 15.99%).
5. **ColumnTransformer** inside the model pipeline:
   - numeric and 1–4 rating columns: median imputation → standard scaling
   - categorical columns (`Department`, `OverTime`, …): most-frequent imputation → one-hot encoding
6. **Class imbalance:** compared inside cross-validation between **SMOTE** (synthetic
   leavers, applied only while fitting via an imblearn Pipeline) and
   **`class_weight="balanced"`**.

**Leakage prevention:** the preprocessor is never fitted on its own. It sits inside the
model pipeline, so in every cross-validation fold it learns its medians, means and
categories from that fold's training part only. The test set is used once, in
`evaluate_model.py`. A shuffled-label check gives chance-level ROC-AUC (0.45–0.53),
confirming no information leaks.

## 8. EDA findings

| | |
|---|---|
| ![Attrition by department](visuals/02_attrition_by_department.png) | ![Attrition by overtime](visuals/03_attrition_by_overtime.png) |
| ![Monthly income by attrition](visuals/06_monthly_income_by_attrition.png) | ![Attrition by job satisfaction](visuals/04_attrition_by_job_satisfaction.png) |

- **Overall:** 237 of 1,470 employees left (**16.1%**).
- **Department:** Sales **20.6%** and Human Resources **19.0%** vs Research & Development
  **13.8%** (HR has only 63 employees, so its rate is less certain).
- **Overtime:** the strongest pattern: **30.5%** attrition with overtime vs **10.4%** without.
- **Job satisfaction:** falls from **22.8%** at "Low" to **11.3%** at "Very High".
- **Work-life balance:** "Bad" stands out at **31.2%**; the other levels range 14.2–17.6%.
- **Income:** leavers' median monthly income is **$3,202** vs **$5,204** for those who
  stayed, but the ranges overlap heavily.
- **Numeric relationships** ([heatmap](visuals/07_correlation_heatmap.png),
  [correlations](visuals/08_numeric_correlation_with_attrition.png)): every numeric
  feature correlates only weakly with leaving (|r| ≤ 0.17), so the model has to combine
  several signals.

All 14 charts are in [`visuals/`](visuals/), and the
[notebook](notebooks/EDA_and_Modeling.ipynb) discusses each one.

## 9. Model training methodology

All choices use **only the training set**, with the same 5 stratified folds throughout
([`src/train_model.py`](src/train_model.py)):

1. **Hyperparameter search (GridSearchCV, scored by ROC-AUC):**
   - Logistic Regression: regularisation `alpha` ∈ {1000, 100, 10, 1, 0.1}
     (scikit-learn 1.10 replaced `C` with `alpha = 1/C`)
   - Random Forest (300 trees): `max_depth` ∈ {4, 8, None}, `min_samples_leaf` ∈ {1, 5, 10},
     `max_features` ∈ {sqrt, 0.5}
   - each combination tried with both SMOTE and class weights
2. **Probability calibration:** sigmoid (Platt) scaling learned from cross-validated
   predictions. Class weighting inflated the raw scores; calibration fixes the scale
   without changing the ranking of employees.
3. **Threshold tuning:** the cut-off that maximises **F2** (recall weighted twice as much as
   precision) on out-of-fold probabilities.
4. **Model selection:** the **one-standard-error rule**: if the simpler model scores within
   one standard error of the best F2, choose the simpler one.

Training is fully reproducible: rebuilding from a fresh clone reproduced all 195 saved
values and all 14 charts exactly.

## 10. Model performance comparison

### Cross-validation (training set, out-of-fold, each model at its tuned threshold)

| Features | Model | Imbalance | Threshold | Precision | Recall | F1 | F2 (mean ± std) | ROC-AUC |
|---|---|---|---|---|---|---|---|---|
| app (9) | Logistic Regression | class weights | 0.14 | 0.278 | 0.774 | 0.409 | 0.570 ± 0.057 | 0.760 |
| **app (9)** | **Random Forest** | class weights | 0.13 | 0.304 | 0.774 | 0.437 | **0.591 ± 0.029** | **0.784** |
| benchmark (24) | Logistic Regression | class weights | 0.23 | 0.458 | 0.711 | 0.557 | 0.639 ± 0.037 | 0.833 |
| benchmark (24) | Random Forest | SMOTE | 0.15 | 0.356 | 0.758 | 0.484 | 0.616 ± 0.046 | 0.816 |

### Held-out test set (294 employees, 47 leavers; evaluated once)

| Features | Model | Threshold | Accuracy | Precision | Recall | F1 | ROC-AUC | Brier |
|---|---|---|---|---|---|---|---|---|
| app (9) | Logistic Regression | 0.14 | 0.639 | 0.278 | 0.787 | 0.411 | 0.744 | 0.112 |
| **app (9)** | **Random Forest (deployed)** | 0.13 | 0.656 | 0.279 | **0.723** | 0.402 | **0.748** | 0.116 |
| benchmark (24) | Logistic Regression | 0.23 | 0.823 | 0.458 | 0.574 | 0.509 | 0.803 | 0.098 |
| benchmark (24) | Random Forest | 0.15 | 0.735 | 0.340 | 0.702 | 0.458 | 0.790 | 0.109 |

| | |
|---|---|
| ![Confusion matrix](visuals/12_confusion_matrix.png) | ![ROC curves](visuals/13_roc_curves.png) |

**Reading the results**

- The deployed model caught **34 of 47 leavers** and raised **88 false alarms** among 247
  stayers: about 1 in 4 flagged employees actually left. That suits an HR "check in with
  this person" tool, not decisions with consequences for the employee.
- Accuracy (65.6%) is below the 84% of always predicting "stays": the deliberate price of
  prioritising recall.
- The threshold matters as much as the algorithm: at the default 0.5, the calibrated model
  would catch only **19.1%** of leavers.
- Adding the other 15 features raises ROC-AUC from 0.748 to 0.803: the 9-input limit, not
  the algorithm, is the main constraint.
- With only 47 leavers in the test set, one leaver moves recall by 2.1 points, so test
  scores carry real uncertainty.

### Calibration

![Calibration](visuals/14_calibration.png)

Before calibration the deployed model's percentages were far too high (employees scored
around 70% actually left 42% of the time), and its Brier score (0.161) was worse than
predicting the average for everyone (0.134). After calibration the Brier score is **0.116**.

> **Disclosure:** calibration was added after the first test evaluation exposed the problem
> (it had been flagged as a risk beforehand). It rescales probabilities without changing
> the ranking, so ROC-AUC and the model choice are unchanged.

### Explainability

| | |
|---|---|
| ![Feature importance](visuals/09_feature_importance.png) | ![Permutation importance](visuals/10_permutation_importance.png) |

- **Permutation importance on the test set** (what the model actually relies on):
  **OverTime** dominates (ROC-AUC drops by 0.120 when shuffled), followed by
  MonthlyIncome (0.029) and JobSatisfaction (0.024). Shuffling DistanceFromHome or
  Department slightly *improves* the score, so their use does not generalise.
- **Random Forest impurity importance** ranks MonthlyIncome, Age and YearsAtCompany
  highest; this measure is known to favour continuous features, which is why both
  methods are shown.
- **Logistic Regression coefficients**
  ([chart](visuals/11_logistic_regression_coefficients.png)) agree with the EDA:
  overtime (+0.33), Sales (+0.18) and distance (+0.15) raise the odds of leaving; age,
  income, satisfaction, tenure and work-life balance lower them; PerformanceRating ≈ 0.

> **Correlation is not causation.** "OverTime is the most important feature" means the
> model relies on it to predict. It does not show that overtime *causes* people to leave.

## 11. Final model selection and justification

**Deployed model: calibrated Random Forest on the 9 app features, threshold 0.13.**

- Chosen *before* looking at the test set, by the one-standard-error rule on cross-validated
  F2: Random Forest 0.591 ± 0.029 vs Logistic Regression 0.570 ± 0.057. The cut-off is
  0.591 − 0.029/√5 = **0.578**; Logistic Regression falls below it, so the simpler model
  does not qualify.
- It also had the higher cross-validated ROC-AUC (0.784 vs 0.760) and the more stable F2
  across folds.
- On the test set the two app models are effectively tied (Logistic Regression had slightly
  higher recall, 0.787 vs 0.723). The model was **not** switched based on test results,
  because that would turn the test set into a validation set.
- Hyperparameters: `max_depth=None`, `max_features="sqrt"`, `min_samples_leaf=5`,
  `class_weight="balanced"`.

## 12. Installation

Requires Python 3.13 (other recent 3.x versions will likely work but are untested).

```bash
git clone https://github.com/Akshith-shetty27/Employee-Attrition-Prediction.git
cd Employee-Attrition-Prediction
python3 -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

## 13. How to run the project

**Run the app** (works immediately: the trained model is included):

```bash
streamlit run app.py
```

Then open http://localhost:8501.

**Run the tests** (31 tests: validation, model loading, prediction, and the app itself):

```bash
pytest -q
```

**Rebuild everything from the data.** Download the dataset from Kaggle (section 5), unzip
it, and save `WA_Fn-UseC_-HR-Employee-Attrition.csv` as `data/employee_data.csv`:

```bash
mkdir -p data
```

```bash
python -m src.preprocessing    # check loading, cleaning and the split
python -m src.eda              # EDA charts 01-08 -> visuals/
python -m src.train_model      # tuning, calibration, model selection (under a minute)
python -m src.evaluate_model   # test-set evaluation, charts 09-14
python -m src.predict          # example predictions, including rejected input
```

Run the commands from the project root, with `-m`, so the `src` package imports correctly.
The notebook [`notebooks/EDA_and_Modeling.ipynb`](notebooks/EDA_and_Modeling.ipynb)
walks through the whole project and needs `src.train_model` to have run first.

## 14. Streamlit interface screenshots

| Input form | Low-risk result |
|---|---|
| ![Input form](screenshots/01_input_form.png) | ![Low-risk prediction](screenshots/02_low_risk_result.jpg) |

| High-risk result | Input validation |
|---|---|
| ![High-risk prediction](screenshots/03_high_risk_result.jpg) | ![Validation errors](screenshots/04_validation_errors.jpg) |

The app validates every input (numbers, ranges, categories, and age vs years at the
company) and lists all problems at once. It shows a clear message instead of a crash if
the model file is missing or damaged.

## 15. Future improvements

- **Better data:** the 9-input model is limited by its inputs. Collecting job role, stock
  options and business travel in the app would move performance toward the 24-feature
  benchmark (ROC-AUC 0.803 vs 0.748).
- **Real data:** retrain and validate on real, consented HR data before any practical use.
  This model is trained on fictional data.
- **Per-employee explanations:** show the factors behind each individual prediction (for
  example with SHAP), so HR sees *why* someone was flagged.
- **Fairness checks:** measure performance across age groups and departments to catch
  uneven error rates.
- **Threshold control:** let HR choose the trade-off between catching more leavers and
  raising fewer false alarms.
- **Gradient boosting:** try XGBoost or HistGradientBoosting if more data becomes available.
- **Deployment:** host the app (for example on Streamlit Community Cloud) and add
  monitoring for data drift.

---

*Project completed as part of a Machine Learning internship at Infobharat Interns.*
