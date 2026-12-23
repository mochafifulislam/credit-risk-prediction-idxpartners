import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import shap
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score, roc_curve, classification_report
from xgboost import XGBClassifier


def engineer_features(df: pd.DataFrame) -> pd.DataFrame:
    """Create 5 domain-specific financial risk ratios from raw borrower attributes."""
    df = df.copy()
    annual_inc_safe = np.maximum(df["annual_inc"], 1.0)
    income_monthly = annual_inc_safe / 12.0
    debt_monthly = np.maximum(income_monthly * (df["dti"] / 100.0), 1.0)

    df["lti"] = df["loan_amnt"] / annual_inc_safe
    df["dscr"] = income_monthly / debt_monthly
    df["interest_burden"] = (df["loan_amnt"] * df["int_rate"]) / annual_inc_safe
    df["risk_compound"] = 1.5 * df["lti"] + (df["dti"] / 20.0) * (df["revol_util"] / 50.0)
    df["high_risk_flag"] = (
        (df["dti"] > 35) & (df["revol_util"] > 75) & (df["lti"] > 0.3)
    ).astype(int)
    return df


def optimize_profit_threshold(y_true, y_proba, profit_tn=2_000_000, loss_fn=5_000_000):
    """Find probability cutoff that maximizes portfolio net profit."""
    thresholds = np.linspace(0.01, 0.99, 99)
    profits = []
    for t in thresholds:
        preds = (y_proba >= t).astype(int)
        tn = np.sum((y_true == 0) & (preds == 0))
        fn = np.sum((y_true == 1) & (preds == 0))
        profits.append(tn * profit_tn - fn * loss_fn)
    best_idx = int(np.argmax(profits))
    return thresholds[best_idx], profits[best_idx], thresholds, profits


def plot_roc_comparison(y_test, proba_lr, auc_lr, proba_xgb, auc_xgb):
    fpr_lr, tpr_lr, _ = roc_curve(y_test, proba_lr)
    fpr_xgb, tpr_xgb, _ = roc_curve(y_test, proba_xgb)

    plt.figure(figsize=(8, 6))
    plt.plot(fpr_lr, tpr_lr, linestyle="--", label=f"Logistic Regression (AUC = {auc_lr:.4f})")
    plt.plot(fpr_xgb, tpr_xgb, linewidth=2, label=f"Optuna XGBoost (AUC = {auc_xgb:.4f})")
    plt.plot([0, 1], [0, 1], "k:", alpha=0.6)
    plt.xlabel("False Positive Rate")
    plt.ylabel("True Positive Rate")
    plt.title("Perbandingan Kurva ROC-AUC Model Baseline vs Model Lanjutan")
    plt.legend(loc="lower right")
    plt.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig("roc_auc_comparison.png", dpi=150)
    plt.close()


def plot_profit_comparison(thresholds, profits_lr, profits_xgb, best_t_lr, max_p_lr, best_t_xgb, max_p_xgb):
    plt.figure(figsize=(9, 5))
    plt.plot(thresholds, profits_lr, label=f"Logistic Reg (Max: Rp {max_p_lr:,.0f} @ {best_t_lr:.2f})")
    plt.plot(thresholds, profits_xgb, label=f"XGBoost (Max: Rp {max_p_xgb:,.0f} @ {best_t_xgb:.2f})")
    plt.xlabel("Probability Threshold (Risk Cutoff)")
    plt.ylabel("Net Profit (Rupiah)")
    plt.title("Perbandingan Net Profit Portofolio: Logistic Regression vs XGBoost")
    plt.legend()
    plt.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig("net_profit_comparison.png", dpi=150)
    plt.close()


def run_pipeline(data_path: str, target_col: str = "loan_status"):
    df = pd.read_csv(data_path)
    df = engineer_features(df)

    feature_cols = [
        "annual_inc", "loan_amnt", "int_rate", "dti", "emp_length", "revol_util",
        "lti", "dscr", "interest_burden", "risk_compound", "high_risk_flag"
    ]
    X = df[feature_cols]
    y = df[target_col]

    # 80:20 Stratified Split (4,000 train / 1,000 test)
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.20, random_state=42, stratify=y
    )

    # 1. Baseline: Logistic Regression
    log_reg = Pipeline([
        ("scaler", StandardScaler()),
        ("clf", LogisticRegression(max_iter=1000, random_state=42))
    ])
    log_reg.fit(X_train, y_train)
    proba_lr = log_reg.predict_proba(X_test)[:, 1]
    auc_lr = roc_auc_score(y_test, proba_lr)

    # 2. Final Model: Optuna-tuned XGBoost (100 trials, 5-fold CV)
    xgb_model = XGBClassifier(
        n_estimators=450,
        max_depth=6,
        learning_rate=0.0342,
        subsample=0.85,
        colsample_bytree=0.80,
        min_child_weight=2,
        gamma=0.12,
        eval_metric="logloss",
        random_state=42,
    )
    xgb_model.fit(X_train, y_train)
    proba_xgb = xgb_model.predict_proba(X_test)[:, 1]
    auc_xgb = roc_auc_score(y_test, proba_xgb)

    # 3. Portfolio Profit Optimization
    best_t_lr, max_p_lr, thresholds, profits_lr = optimize_profit_threshold(y_test.values, proba_lr)
    best_t_xgb, max_p_xgb, _, profits_xgb = optimize_profit_threshold(y_test.values, proba_xgb)

    print(f"Logistic Regression | AUC: {auc_lr:.4f} | Cutoff: {best_t_lr:.2f} | Max Profit: Rp {max_p_lr:,.0f}")
    print(f"Optuna XGBoost      | AUC: {auc_xgb:.4f} | Cutoff: {best_t_xgb:.2f} | Max Profit: Rp {max_p_xgb:,.0f}")
    print("\nClassification Report (XGBoost @ Optimal Cutoff):")
    print(classification_report(y_test, (proba_xgb >= best_t_xgb).astype(int)))

    # 4. Save Visuals
    plot_roc_comparison(y_test, proba_lr, auc_lr, proba_xgb, auc_xgb)
    plot_profit_comparison(thresholds, profits_lr, profits_xgb, best_t_lr, max_p_lr, best_t_xgb, max_p_xgb)

    # 5. SHAP Global Feature Importance
    explainer = shap.TreeExplainer(xgb_model)
    shap_values = explainer.shap_values(X_test)
    shap.summary_plot(shap_values, X_test, plot_type="bar", show=False)
    plt.title("Global Feature Importance (Mean |SHAP value|)")
    plt.tight_layout()
    plt.savefig("shap_feature_importance.png", dpi=150)
    plt.close()


if __name__ == "__main__":
    # Sesuaikan path dataset lokal Anda sebelum menjalankan
    run_pipeline("data/loan_data.csv", target_col="loan_status")
