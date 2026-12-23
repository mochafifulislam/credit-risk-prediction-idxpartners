# ==============================================================================
# 02_modelling_and_evaluation.R
# Credit Risk Prediction Model — ID/X Partners x Rakamin Academy
# Author: Moch Afiful Islam
#
# Note: This is a complementary R reference implementation with fixed XGBoost
# parameters. The Optuna 100-trial / 5-fold search is implemented in Python.
# Threshold selection is intentionally not optimized on the holdout test set.
# ==============================================================================

library(tidyverse)
library(caret)
library(pROC)
library(xgboost)

set.seed(42)

# 1. Load engineered data
fe_df <- read_csv("data/loan_data_engineered.csv", show_col_types = FALSE)

if (!all(c("loan_status") %in% names(fe_df))) {
  stop("Required target column loan_status is missing.")
}
if (!setequal(unique(fe_df$loan_status), c(0L, 1L))) {
  stop("Expected loan_status encoded as 0 = Good Loan and 1 = Bad Loan.")
}

# 2. Stratified holdout split
train_idx <- createDataPartition(fe_df$loan_status, p = 0.80, list = FALSE)
train_df <- fe_df[train_idx, ]
test_df  <- fe_df[-train_idx, ]
feature_cols <- setdiff(names(fe_df), "loan_status")

# 3. Baseline: Logistic Regression
lr_model <- glm(
  loan_status ~ .,
  data = train_df,
  family = binomial(link = "logit")
)
proba_lr <- predict(lr_model, newdata = test_df, type = "response")
roc_lr <- roc(test_df$loan_status, proba_lr, quiet = TRUE)

# 4. XGBoost with the configuration reported in the project presentation.
# This R implementation uses fixed parameters; it does NOT run Optuna.
dtrain <- xgb.DMatrix(
  data = as.matrix(train_df[, feature_cols]),
  label = train_df$loan_status
)
dtest <- xgb.DMatrix(
  data = as.matrix(test_df[, feature_cols]),
  label = test_df$loan_status
)

params <- list(
  objective = "binary:logistic",
  eval_metric = "logloss",
  max_depth = 6,
  eta = 0.0342,
  subsample = 0.85,
  colsample_bytree = 0.80,
  min_child_weight = 2,
  gamma = 0.12
)

xgb_model <- xgb.train(
  params = params,
  data = dtrain,
  nrounds = 450,
  verbose = 0
)

proba_xgb <- predict(xgb_model, dtest)
roc_xgb <- roc(test_df$loan_status, proba_xgb, quiet = TRUE)

# 5. Holdout evaluation at the pre-specified 0.50 cutoff.
# Do not tune a decision threshold on this holdout set.
threshold <- 0.50
pred_lr <- as.integer(proba_lr >= threshold)
pred_xgb <- as.integer(proba_xgb >= threshold)

cat(sprintf("Logistic Regression | Test ROC-AUC: %.4f | Cutoff: %.2f\n",
            as.numeric(auc(roc_lr)), threshold))
cat(sprintf("Fixed-parameter XGBoost | Test ROC-AUC: %.4f | Cutoff: %.2f\n",
            as.numeric(auc(roc_xgb)), threshold))

cat("\nLogistic Regression classification report:\n")
print(confusionMatrix(
  factor(pred_lr, levels = c(0, 1)),
  factor(test_df$loan_status, levels = c(0, 1)),
  positive = "1"
))

cat("\nXGBoost classification report:\n")
print(confusionMatrix(
  factor(pred_xgb, levels = c(0, 1)),
  factor(test_df$loan_status, levels = c(0, 1)),
  positive = "1"
))

# 6. Feature importance (gain)
imp_matrix <- xgb.importance(feature_names = feature_cols, model = xgb_model)
print(imp_matrix)
