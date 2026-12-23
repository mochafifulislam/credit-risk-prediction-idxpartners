"""Reproducible credit-risk modelling pipeline.

Expected input: data/loan_data.csv
Target convention: loan_status=0 (Good Loan), loan_status=1 (Bad Loan).
The target convention must match the source dataset and should be verified before use.
"""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import optuna
import pandas as pd
import shap
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    classification_report,
    confusion_matrix,
    roc_auc_score,
    roc_curve,
)
from sklearn.model_selection import (
    StratifiedKFold,
    cross_val_predict,
    cross_val_score,
    train_test_split,
)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from xgboost import XGBClassifier

ROOT = Path(__file__).resolve().parents[1]
OUTPUT_DIR = ROOT / "outputs"
FIGURE_DIR = OUTPUT_DIR / "figures"
METRIC_DIR = OUTPUT_DIR / "metrics"
RANDOM_STATE = 42
N_TRIALS = 100
N_SPLITS = 5

RAW_FEATURES = [
    "annual_inc", "loan_amnt", "int_rate", "dti", "emp_length", "revol_util"
]
FEATURES = RAW_FEATURES + [
    "lti", "dscr", "interest_burden", "risk_compound", "high_risk_flag"
]


def prepare_data(df: pd.DataFrame, target_col: str = "loan_status"):
    """Validate source columns, coerce numeric inputs, and engineer report features."""
    required = RAW_FEATURES + [target_col]
    missing = [col for col in required if col not in df.columns]
    if missing:
        raise ValueError(f"Missing required columns: {missing}")

    data = df[required].copy()
    for col in required:
        data[col] = pd.to_numeric(data[col], errors="coerce")

    if data.isna().any().any():
        counts = data.isna().sum()
        counts = counts[counts > 0].to_dict()
        raise ValueError(
            "Missing/non-numeric values found after numeric conversion: "
            f"{counts}. Resolve them explicitly; this pipeline does not silently impute."
        )

    labels = set(data[target_col].unique().tolist())
    if labels != {0, 1}:
        raise ValueError(
            f"Expected binary target encoded as 0/1; found {sorted(labels)}. "
            "Confirm and map the source labels before training."
        )

    # The report defines 0=Good Loan and 1=Bad Loan.
    annual_inc_safe = data["annual_inc"].clip(lower=1)
    monthly_income = annual_inc_safe / 12.0
    monthly_debt_proxy = (monthly_income * data["dti"] / 100.0).clip(lower=1)

    data["lti"] = data["loan_amnt"] / annual_inc_safe
    # This is a proxy derived from DTI, not an independently observed debt-service ratio.
    data["dscr"] = monthly_income / monthly_debt_proxy
    data["interest_burden"] = (
        data["loan_amnt"] * data["int_rate"] / annual_inc_safe
    )
    data["risk_compound"] = (
        1.5 * data["lti"]
        + (data["dti"] / 20.0) * (data["revol_util"] / 50.0)
    )
    data["high_risk_flag"] = (
        (data["dti"] > 35)
        & (data["revol_util"] > 75)
        & (data["lti"] > 0.3)
    ).astype(int)

    return data[FEATURES], data[target_col].astype(int)


def profit_by_threshold(
    y_true,
    probabilities,
    thresholds=None,
    profit_tn: float = 2_000_000,
    loss_fn: float = 5_000_000,
):
    """Apply the report's simplified TN/FN-only portfolio utility assumptions.

    This is an illustrative utility function, not a complete lending P&L model:
    TP and FP have zero assigned value/cost unless business stakeholders define them.
    """
    if thresholds is None:
        thresholds = np.round(np.arange(0.01, 1.00, 0.01), 2)

    y_true = np.asarray(y_true)
    probabilities = np.asarray(probabilities)
    profits = []

    for threshold in thresholds:
        predicted_bad = (probabilities >= threshold).astype(int)
        tn = np.sum((y_true == 0) & (predicted_bad == 0))
        fn = np.sum((y_true == 1) & (predicted_bad == 0))
        profits.append(float(tn * profit_tn - fn * loss_fn))

    best_idx = int(np.argmax(profits))
    return float(thresholds[best_idx]), profits[best_idx], thresholds, profits


def build_xgb(params: dict | None = None):
    base = {
        "n_estimators": 450,
        "max_depth": 6,
        "learning_rate": 0.0342,
        "subsample": 0.85,
        "colsample_bytree": 0.80,
        "min_child_weight": 2,
        "gamma": 0.12,
        "objective": "binary:logistic",
        "eval_metric": "logloss",
        "random_state": RANDOM_STATE,
        "n_jobs": -1,
    }
    if params:
        base.update(params)
    return XGBClassifier(**base)


def optimize_xgb(X_train, y_train):
    """Tune XGBoost on training data only using stratified 5-fold ROC-AUC."""
    cv = StratifiedKFold(
        n_splits=N_SPLITS, shuffle=True, random_state=RANDOM_STATE
    )

    def objective(trial):
        params = {
            "n_estimators": trial.suggest_int("n_estimators", 200, 700),
            "max_depth": trial.suggest_int("max_depth", 3, 8),
            "learning_rate": trial.suggest_float("learning_rate", 0.01, 0.15, log=True),
            "subsample": trial.suggest_float("subsample", 0.65, 1.0),
            "colsample_bytree": trial.suggest_float("colsample_bytree", 0.60, 1.0),
            "min_child_weight": trial.suggest_int("min_child_weight", 1, 8),
            "gamma": trial.suggest_float("gamma", 0.0, 0.5),
        }
        model = build_xgb(params)
        scores = cross_val_score(
            model, X_train, y_train, cv=cv, scoring="roc_auc", n_jobs=1
        )
        return float(np.mean(scores))

    study = optuna.create_study(
        direction="maximize",
        sampler=optuna.samplers.TPESampler(seed=RANDOM_STATE),
        study_name="credit-risk-xgboost",
    )
    study.optimize(objective, n_trials=N_TRIALS, show_progress_bar=False)
    return study


def save_roc_plot(y_test, lr_prob, xgb_prob):
    FIGURE_DIR.mkdir(parents=True, exist_ok=True)
    plt.figure(figsize=(8, 6))
    for y_score, label in [
        (lr_prob, "Logistic Regression"),
        (xgb_prob, "Optimized XGBoost"),
    ]:
        fpr, tpr, _ = roc_curve(y_test, y_score)
        auc = roc_auc_score(y_test, y_score)
        plt.plot(fpr, tpr, label=f"{label} (AUC={auc:.4f})")
    plt.plot([0, 1], [0, 1], "k--", alpha=0.5)
    plt.xlabel("False Positive Rate")
    plt.ylabel("True Positive Rate")
    plt.title("ROC Curve — Holdout Test Set")
    plt.legend(loc="lower right")
    plt.grid(alpha=0.25)
    plt.tight_layout()
    plt.savefig(FIGURE_DIR / "roc_auc_comparison.png", dpi=160)
    plt.close()


def save_profit_plot(thresholds, lr_profits, xgb_profits):
    plt.figure(figsize=(9, 5))
    plt.plot(thresholds, lr_profits, label="Logistic Regression")
    plt.plot(thresholds, xgb_profits, label="Optimized XGBoost")
    plt.xlabel("Bad-loan probability threshold")
    plt.ylabel("Illustrative net utility (IDR)")
    plt.title("Training OOF Threshold Utility")
    plt.legend()
    plt.grid(alpha=0.25)
    plt.tight_layout()
    plt.savefig(FIGURE_DIR / "threshold_utility.png", dpi=160)
    plt.close()


def run_pipeline(data_path: str | Path = ROOT / "data" / "loan_data.csv"):
    data_path = Path(data_path)
    if not data_path.is_absolute():
        data_path = ROOT / data_path
    if not data_path.exists():
        raise FileNotFoundError(
            f"Dataset not found: {data_path}. Place the authorized dataset at "
            "data/loan_data.csv; the dataset is intentionally not committed."
        )

    OUTPUT_DIR.mkdir(exist_ok=True)
    FIGURE_DIR.mkdir(parents=True, exist_ok=True)
    METRIC_DIR.mkdir(parents=True, exist_ok=True)

    raw = pd.read_csv(data_path)
    X, y = prepare_data(raw)

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.20, random_state=RANDOM_STATE, stratify=y
    )

    # Baseline model
    lr = Pipeline([
        ("scaler", StandardScaler()),
        ("classifier", LogisticRegression(max_iter=2000, random_state=RANDOM_STATE)),
    ])
    lr.fit(X_train, y_train)
    lr_test_prob = lr.predict_proba(X_test)[:, 1]

    # Hyperparameter search is restricted to the training partition.
    study = optimize_xgb(X_train, y_train)
    xgb = build_xgb(study.best_params)
    xgb.fit(X_train, y_train)
    xgb_test_prob = xgb.predict_proba(X_test)[:, 1]

    # Select decision thresholds from training-only out-of-fold probabilities.
    cv = StratifiedKFold(
        n_splits=N_SPLITS, shuffle=True, random_state=RANDOM_STATE
    )
    lr_oof_prob = cross_val_predict(
        lr, X_train, y_train, cv=cv, method="predict_proba", n_jobs=-1
    )[:, 1]
    xgb_oof_prob = cross_val_predict(
        build_xgb(study.best_params), X_train, y_train,
        cv=cv, method="predict_proba", n_jobs=1
    )[:, 1]

    lr_threshold, lr_oof_utility, thresholds, lr_utilities = profit_by_threshold(
        y_train, lr_oof_prob
    )
    xgb_threshold, xgb_oof_utility, _, xgb_utilities = profit_by_threshold(
        y_train, xgb_oof_prob, thresholds
    )

    lr_test_pred = (lr_test_prob >= lr_threshold).astype(int)
    xgb_test_pred = (xgb_test_prob >= xgb_threshold).astype(int)

    metrics = {
        "dataset": str(data_path.name),
        "n_rows": int(len(raw)),
        "n_features": len(FEATURES),
        "target_mapping": {"0": "Good Loan", "1": "Bad Loan"},
        "split": {"train": int(len(X_train)), "test": int(len(X_test))},
        "optuna": {
            "trials": N_TRIALS,
            "cv_folds": N_SPLITS,
            "best_training_cv_roc_auc": float(study.best_value),
            "best_params": study.best_params,
        },
        "models": {
            "logistic_regression": {
                "test_roc_auc": float(roc_auc_score(y_test, lr_test_prob)),
                "threshold_from_training_oof": lr_threshold,
                "training_oof_utility": lr_oof_utility,
                "test_classification_report": classification_report(
                    y_test, lr_test_pred, output_dict=True, zero_division=0
                ),
                "test_confusion_matrix": confusion_matrix(
                    y_test, lr_test_pred
                ).tolist(),
            },
            "xgboost": {
                "test_roc_auc": float(roc_auc_score(y_test, xgb_test_prob)),
                "threshold_from_training_oof": xgb_threshold,
                "training_oof_utility": xgb_oof_utility,
                "test_classification_report": classification_report(
                    y_test, xgb_test_pred, output_dict=True, zero_division=0
                ),
                "test_confusion_matrix": confusion_matrix(
                    y_test, xgb_test_pred
                ).tolist(),
            },
        },
        "utility_assumptions_idr": {
            "true_negative_reward": 2_000_000,
            "false_negative_cost": 5_000_000,
            "false_positive_and_true_positive": 0,
        },
        "notes": [
            "Thresholds are selected from training out-of-fold predictions.",
            "The holdout test set is used only for final evaluation.",
            "DSCR is a DTI-derived proxy under the current report formula.",
            "Reported historical metrics are not asserted as reproduced until this pipeline is run on the authorized dataset.",
        ],
    }

    with (METRIC_DIR / "evaluation_metrics.json").open("w", encoding="utf-8") as f:
        json.dump(metrics, f, indent=2)

    save_roc_plot(y_test, lr_test_prob, xgb_test_prob)
    save_profit_plot(thresholds, lr_utilities, xgb_utilities)

    # SHAP explanation on a bounded test sample for manageable runtime.
    sample = X_test.sample(min(500, len(X_test)), random_state=RANDOM_STATE)
    explainer = shap.TreeExplainer(xgb)
    shap_values = explainer.shap_values(sample)
    shap.summary_plot(shap_values, sample, plot_type="bar", show=False)
    plt.tight_layout()
    plt.savefig(FIGURE_DIR / "shap_global_importance.png", dpi=160, bbox_inches="tight")
    plt.close()

    print(f"Training rows: {len(X_train)} | Test rows: {len(X_test)}")
    print(f"Best CV ROC-AUC: {study.best_value:.4f}")
    print(f"Logistic Regression test ROC-AUC: {metrics['models']['logistic_regression']['test_roc_auc']:.4f}")
    print(f"Optimized XGBoost test ROC-AUC: {metrics['models']['xgboost']['test_roc_auc']:.4f}")
    print(f"Artifacts saved under: {OUTPUT_DIR}")


if __name__ == "__main__":
    run_pipeline()
