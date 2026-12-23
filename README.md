# Credit Risk Prediction Model — ID/X Partners × Rakamin Academy

![Python](https://img.shields.io/badge/Python-3.10+-blue.svg)
![R](https://img.shields.io/badge/R-4.3+-276DC3.svg)
![Model](https://img.shields.io/badge/Model-XGBoost%20%2B%20Optuna-orange.svg)
![Explainability](https://img.shields.io/badge/Explainability-SHAP-brightgreen.svg)

End-to-end machine learning workflow for predicting loan default risk (`Good Loan` vs `Bad Loan`) while keeping decisions transparent, auditable, and aligned with portfolio profit optimization.

## Project Overview
* **Dataset:** 5,000 historical borrowers with an 80:20 stratified target split (4,000 Good Loans, 1,000 Bad Loans).
* **Core Attributes (6):** `annual_inc`, `loan_amnt`, `int_rate`, `dti`, `emp_length`, `revol_util`.
* **Engineered Features (5):**
  * `lti` = `loan_amnt / max(annual_inc, 1)`
  * `dscr` = `income_monthly / debt_monthly`
  * `interest_burden` = `(loan_amnt * int_rate) / max(annual_inc, 1)`
  * `risk_compound` = `1.5 * lti + (dti / 20) * (revol_util / 50)`
  * `high_risk_flag` = 1 if (`dti > 35` & `revol_util > 75` & `lti > 0.3`) else 0

## Key Findings & Model Performance
Evaluated on an independent 20% test set ($N = 1{,}000$, stratified):

| Model | ROC-AUC | Optimal Threshold | Max Net Profit |
| :--- | :---: | :---: | :---: |
| Logistic Regression (Baseline) | `0.9994` | `0.62` | Rp 1,470,000,000 |
| **XGBoost + Optuna (100 trials, 5-fold CV)** | **`0.9995`** | **`0.10`** | **Rp 1,477,500,000** |

**Top Drivers (Correlation & SHAP Global Importance):**
1. `risk_compound` (correlation `+0.72`)
2. `lti` (correlation `+0.71`)
3. `interest_burden` (correlation `+0.70`)
4. `high_risk_flag`

## Repository Structure
```text
├── python/
│   └── main_pipeline.py          # End-to-end Python pipeline (FE, Optuna XGBoost, SHAP, Profit Curve)
├── R/
│   ├── 01_eda_and_data_cleaning.R
│   └── 02_modelling_and_evaluation.R
├── requirements.txt
└── README.md
