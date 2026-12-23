# Credit Risk Prediction Model — ID/X Partners × Rakamin Academy

![Python](https://img.shields.io/badge/Python-3.10%2B-3776AB?logo=python&logoColor=white)
![R](https://img.shields.io/badge/R-4.3%2B-276DC3?logo=r&logoColor=white)
![Model](https://img.shields.io/badge/Model-XGBoost%20%7C%20Logistic%20Regression-orange)
![Optimization](https://img.shields.io/badge/Optimization-Optuna-blueviolet)
![Explainability](https://img.shields.io/badge/Explainability-SHAP-brightgreen)

An end-to-end credit-risk classification project developed for the ID/X Partners × Rakamin Academy Data Scientist task. The workflow covers borrower data validation, financial feature engineering, baseline modelling, XGBoost hyperparameter optimization, decision-threshold analysis, and model explainability.

> **Reproducibility note:** The metrics below are the results reported in the original project presentation. They are historical reported results, not a claim that the current refactored code has independently reproduced them. Run the pipeline against the authorized source dataset to generate fresh metrics.

## Project at a glance

| Item | Description |
|---|---|
| Observation count | 5,000 historical borrowers |
| Core input attributes | 6 |
| Model input variables | 11 (6 raw + 5 engineered) |
| Target distribution | 80% Good Loan / 20% Bad Loan |
| Holdout strategy | Stratified 80:20 split |
| Baseline | Logistic Regression |
| Main model | XGBoost |
| Hyperparameter search | Optuna, 100 trials, 5-fold stratified CV |
| Explainability | SHAP |

## Business objective

Build a transparent machine-learning workflow to identify borrowers with potential loan-default risk. The project compares a linear baseline with a non-linear tree-ensemble model and explores decision thresholds under an explicitly stated portfolio-utility assumption.

## Data and target

The source dataset contains 5,000 borrower records. The six core attributes used in the report are:

- `annual_inc`: annual income
- `loan_amnt`: loan amount
- `int_rate`: interest rate
- `dti`: debt-to-income ratio
- `emp_length`: employment length
- `revol_util`: revolving credit utilization

The modelling convention in the report is `loan_status = 0` for Good Loan and `loan_status = 1` for Bad Loan. Confirm that the supplied source file follows this encoding before running the pipeline.

The dataset is not committed to this repository. Place the authorized file at `data/loan_data.csv`. Do not upload borrower-level or confidential data to a public repository.

## Feature engineering

Five features are created from the six raw inputs:

| Feature | Definition | Interpretation |
|---|---|---|
| `lti` | `loan_amnt / max(annual_inc, 1)` | Loan-to-income burden |
| `dscr` | `income_monthly / debt_monthly` | DTI-derived debt-service proxy |
| `interest_burden` | `loan_amnt * int_rate / max(annual_inc, 1)` | Relative interest exposure |
| `risk_compound` | `1.5 * lti + (dti / 20) * (revol_util / 50)` | Combined risk pressure |
| `high_risk_flag` | 1 when DTI > 35, utilization > 75, and LTI > 0.3 | Rule-based risk indicator |

**Feature-definition caveat:** Under the current report implementation, monthly debt is estimated from monthly income multiplied by DTI. Therefore, the resulting DSCR is mathematically a transformation of DTI (`100 / dti`, subject to the lower bound), not an independently observed debt-service coverage ratio. It is retained for methodological traceability and should not be interpreted as an independently measured financial quantity.

## Modelling methodology

1. Validate required columns, numeric types, missing values, and binary target encoding.
2. Engineer the five report-defined financial features.
3. Split data into stratified training (80%) and holdout test (20%) partitions.
4. Train Logistic Regression as the baseline.
5. Tune XGBoost on the training partition using Optuna (100 trials) and stratified 5-fold ROC-AUC.
6. Estimate decision thresholds from training-only out-of-fold probabilities.
7. Evaluate the selected models once on the untouched holdout test set.
8. Generate ROC, threshold-utility, and SHAP global-importance visualizations.

The current Python pipeline implements the modelling and evaluation workflow. The R scripts are retained as complementary data-preparation and modelling references; their Optuna implementation is not claimed to be equivalent to the Python search.

## Reported results

The following values are transcribed from the original final presentation:

| Model | Reported ROC-AUC | Reported threshold |
|---|---:|---:|
| Logistic Regression | 0.9994 | 0.62 |
| XGBoost + Optuna | **0.9995** | **0.10** |

The presentation also reports F1-score of 1.0000 for the final model and maximum net-profit estimates of Rp 1,470,000,000 (Logistic Regression) and Rp 1,477,500,000 (XGBoost).

These figures should be interpreted in the context of the original experiment. They are not hard-coded into the refactored pipeline. Reproduction may differ because the updated workflow uses training-only cross-validation for model selection and out-of-fold threshold selection, preserving the holdout test set for final evaluation.

### Portfolio utility assumption

The report's simplified utility function assigns:
- +Rp 2,000,000 for each true negative (Good Loan correctly classified as Good).
- −Rp 5,000,000 for each false negative (Bad Loan classified as Good).
- Zero assigned utility to true positives and false positives.

This is a simplified analytical assumption, not a complete lending profit model. Real deployment would require stakeholder-approved costs and benefits for all confusion-matrix outcomes, plus calibration, policy constraints, and validation on out-of-time data.

## Repository structure

```text
credit-risk-prediction-idxpartners/
├── README.md
├── requirements.txt
├── .gitignore
├── data/
│   └── README.md
├── python/
│   └── main_pipeline.py
├── R/
│   ├── 01_eda_and_data_cleaning.R
│   └── 02_modelling_and_evaluation.R
└── outputs/
    ├── figures/
    └── metrics/
```

## Getting started

### 1. Clone the repository

```bash
git clone https://github.com/mochafifulislam/credit-risk-prediction-idxpartners.git
cd credit-risk-prediction-idxpartners
```

### 2. Create an environment and install dependencies

```bash
python -m venv .venv
```

Windows PowerShell:
```powershell
.venv\Scripts\Activate.ps1
```

macOS/Linux:
```bash
source .venv/bin/activate
```

Install packages:
```bash
pip install -r requirements.txt
```

### 3. Add the authorized dataset

Place the source CSV at:

```text
data/loan_data.csv
```

The CSV must contain the six core attributes and binary `loan_status` target described above. The pipeline intentionally stops if required fields are missing, non-numeric, or inconsistently encoded; it does not silently impute or remap labels.

### 4. Run the pipeline

From the repository root:

```bash
python python/main_pipeline.py
```

Generated artifacts are written to:
- `outputs/metrics/evaluation_metrics.json`
- `outputs/figures/roc_auc_comparison.png`
- `outputs/figures/threshold_utility.png`
- `outputs/figures/shap_global_importance.png`

## Technology stack

- **Python:** pandas, NumPy, scikit-learn
- **Machine learning:** XGBoost, Logistic Regression
- **Optimization:** Optuna
- **Explainability:** SHAP
- **Visualization:** Matplotlib
- **Complementary analysis:** R, tidyverse, caret, pROC

## Limitations and responsible use

- This is an educational/portfolio project, not a production credit-decision system.
- The dataset's provenance, sampling design, observation period, and target-label construction should be documented before deployment or external validation.
- Very high reported performance warrants a careful target-leakage and label-construction audit.
- Threshold utility is illustrative and depends on simplified assumptions.
- No fairness, adverse-action, calibration, stability, or out-of-time validation claim is made.
- Borrower data should remain private and must not be committed.

## Author

**Moch Afiful Islam**  
Mathematics | Data Science | Machine Learning

Project: ID/X Partners × Rakamin Academy — Data Scientist Task (August 2026)
