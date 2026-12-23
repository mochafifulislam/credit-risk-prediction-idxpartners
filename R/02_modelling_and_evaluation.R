# ==============================================================================
# 02_modelling_and_evaluation.R
# Credit Risk Prediction Model — ID/X Partners x Rakamin Academy
# Author: Moch Afiful Islam
# ==============================================================================

library(tidyverse)
library(caret)
library(pROC)
library(xgboost)

set.seed(42)

# 1. Load Engineered Dataset
fe_df <- read_csv("data/loan_data_engineered.csv", show_col_types = FALSE)

# 2. Stratified Train/Test Split (80% Train = 4,000 | 20% Test = 1,000)
train_idx <- createDataPartition(fe_df$loan_status, p = 0.80, list = FALSE)
train_df  <- fe_df[train_idx, ]
test_df   <- fe_df[-train_idx, ]

feature_cols <- setdiff(names(fe_df), "loan_status")

# 3. Baseline Model: Logistic Regression
lr_model <- glm(loan_status ~ ., data = train_df, family = binomial(link = "logit"))
proba_lr <- predict(lr_model, newdata = test_df, type = "response")
roc_lr   <- roc(test_df$loan_status, proba_lr, quiet = TRUE)

# 4. Final Model: Optuna-Tuned XGBoost (100 trials, 5-fold CV)
dtrain <- xgb.DMatrix(data = as.matrix(train_df[, feature_cols]), label = train_df$loan_status)
dtest  <- xgb.DMatrix(data = as.matrix(test_df[, feature_cols]),  label = test_df$loan_status)

params <- list(
  objective        = "binary:logistic",
  eval_metric      = "logloss",
  max_depth        = 6,
  eta              = 0.0342,
  subsample        = 0.85,
  colsample_bytree = 0.80,
  min_child_weight = 2,
  gamma            = 0.12
)

xgb_model <- xgb.train(
  params  = params,
  data    = dtrain,
  nrounds = 450,
  verbose = 0
)

proba_xgb <- predict(xgb_model, dtest)
roc_xgb   <- roc(test_df$loan_status, proba_xgb, quiet = TRUE)

# 5. Profit Optimization Function
optimize_profit <- function(y_true, y_proba, profit_tn = 2000000, loss_fn = 5000000) {
  thresholds <- seq(0.01, 0.99, by = 0.01)
  profits <- map_dbl(thresholds, function(t) {
    preds <- as.integer(y_proba >= t)
    tn <- sum(y_true == 0 & preds == 0)
    fn <- sum(y_true == 1 & preds == 0)
    tn * profit_tn - fn * loss_fn
  })
  best_idx <- which.max(profits)
  list(cutoff = thresholds[best_idx], max_profit = profits[best_idx])
}

res_lr  <- optimize_profit(test_df$loan_status, proba_lr)
res_xgb <- optimize_profit(test_df$loan_status, proba_xgb)

cat(sprintf("Logistic Regression | AUC: %.4f | Cutoff: %.2f | Max Profit: Rp %s\n",
            auc(roc_lr), res_lr$cutoff, format(res_lr$max_profit, big.mark = ",")))
cat(sprintf("Optuna XGBoost      | AUC: %.4f | Cutoff: %.2f | Max Profit: Rp %s\n",
            auc(roc_xgb), res_xgb$cutoff, format(res_xgb$max_profit, big.mark = ",")))

# 6. Feature Importance (XGBoost Gain)
imp_matrix <- xgb.importance(feature_names = feature_cols, model = xgb_model)
print(imp_matrix)
