# ==============================================================================
# PROJECT: Credit Risk Prediction (ID/X Partners)
# FILE: 02_modelling_and_evaluation.R
# DESCRIPTION: Data Splitting, Model Training, ROC-AUC Evaluation & Metrics
# ==============================================================================

# 1. LOAD LIBRARIES & CLEANED DATA
# ------------------------------------------------------------------------------
if (!require("pacman")) install.packages("pacman")
pacman::p_load(tidyverse, caret, randomForest, pROC, e1071)

set.seed(42)

cat("--- Loading Cleaned Dataset ---\n")
df <- read.csv("C:/Users/HP/Downloads/loan_data_cleaned.csv", stringsAsFactors = FALSE)

# Pilih variabel predictor kunci untuk pemodelan
selected_features <- c("loan_amnt", "int_rate", "installment", "dti", 
                       "annual_inc", "term_months", "emp_length_years", 
                       "revol_util", "total_acc", "target")

df_model <- df %>% select(all_of(selected_features))

# Format target sebagai factor untuk Machine Learning
df_model$target_factor <- factor(df_model$target, levels = c(0, 1), labels = c("Good", "Bad"))

# 2. DATA SPLITTING (TRAIN 80%, TEST 20%)
# ------------------------------------------------------------------------------
train_index <- createDataPartition(df_model$target_factor, p = 0.8, list = FALSE)
train_set <- df_model[train_index, ]
test_set  <- df_model[-train_index, ]

cat("Ukuran Train Set:", nrow(train_set), "\n")
cat("Ukuran Test Set :", nrow(test_set), "\n")

# 3. MODEL 1: LOGISTIC REGRESSION (WAJIB)
# ------------------------------------------------------------------------------
cat("\n--- Training Model 1: Logistic Regression ---\n")
model_lr <- glm(target ~ loan_amnt + int_rate + installment + dti + 
                  annual_inc + term_months + emp_length_years + revol_util, 
                data = train_set, family = binomial)

summary(model_lr)

# Prediksi Probability & Class pada Test Set
prob_lr <- predict(model_lr, newdata = test_set, type = "response")
pred_lr <- factor(ifelse(prob_lr > 0.5, "Bad", "Good"), levels = c("Good", "Bad"))

# Evaluasi Logistic Regression
cm_lr <- confusionMatrix(pred_lr, test_set$target_factor, positive = "Bad")
roc_lr <- roc(test_set$target, prob_lr)

# 4. MODEL 2: RANDOM FOREST
# ------------------------------------------------------------------------------
cat("\n--- Training Model 2: Random Forest ---\n")
# Sampling 50k data untuk efisiensi RAM & kecepatan komputasi
set.seed(42)
train_rf_sample <- train_set %>% sample_n(min(50000, nrow(train_set)))

model_rf <- randomForest(
  target_factor ~ loan_amnt + int_rate + installment + dti + 
    annual_inc + term_months + emp_length_years + revol_util,
  data = train_rf_sample, 
  ntree = 100,
  importance = TRUE
)

# Prediksi Probability & Class
pred_rf <- predict(model_rf, newdata = test_set)
prob_rf <- predict(model_rf, newdata = test_set, type = "prob")[, "Bad"]

# Evaluasi Random Forest
cm_rf <- confusionMatrix(pred_rf, test_set$target_factor, positive = "Bad")
roc_rf <- roc(test_set$target, prob_rf)

# 5. METRICS EVALUATION & COMPARISON
# ------------------------------------------------------------------------------
cat("\n==================================================\n")
cat("            EVALUATION RESULTS COMPARISON         \n")
cat("==================================================\n")

cat("\n--- LOGISTIC REGRESSION METRICS ---\n")
print(cm_lr$overall["Accuracy"])
print(cm_lr$byClass[c("Sensitivity", "Specificity", "Precision", "Recall", "F1")])
cat("AUC-ROC Logistic Regression:", auc(roc_lr), "\n")

cat("\n--- RANDOM FOREST METRICS ---\n")
print(cm_rf$overall["Accuracy"])
print(cm_rf$byClass[c("Sensitivity", "Specificity", "Precision", "Recall", "F1")])
cat("AUC-ROC Random Forest:", auc(roc_rf), "\n")

# 6. ROC CURVE VISUALIZATION
# ------------------------------------------------------------------------------
plot(roc_lr, col = "#1f77b4", lwd = 2, main = "ROC Curve Comparison (Credit Risk)")
plot(roc_rf, col = "#d62728", lwd = 2, add = TRUE)
legend("bottomright", 
       legend = c(paste0("Logistic Regression (AUC = ", round(auc(roc_lr), 3), ")"),
                  paste0("Random Forest (AUC = ", round(auc(roc_rf), 3), ")")),
       col = c("#1f77b4", "#d62728"), lwd = 2)

# Feature Importance Plot (Random Forest)
varImpPlot(model_rf, main = "Feature Importance - Random Forest")