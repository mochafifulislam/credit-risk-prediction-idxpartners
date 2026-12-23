# ==============================================================================
# 01_eda_and_data_cleaning.R
# Credit Risk Prediction Model — ID/X Partners x Rakamin Academy
# Author: Moch Afiful Islam
# ==============================================================================

library(tidyverse)

# 1. Load Data
# Sesuaikan path dataset lokal Anda
data_path <- "data/loan_data.csv"
raw_df <- read_csv(data_path, show_col_types = FALSE)

# 2. Data Validation
cat("Dimensi dataset:", nrow(raw_df), "baris x", ncol(raw_df), "kolom\n")
cat("Total missing values:", sum(is.na(raw_df)), "\n")

# Pastikan tidak ada missing values dan tipe numerik konsisten
clean_df <- raw_df %>%
  mutate(
    across(c(annual_inc, loan_amnt, int_rate, dti, emp_length, revol_util), as.numeric),
    loan_status = as.integer(loan_status)
  )

# 3. Domain-Specific Feature Engineering (5 Engineered Features)
fe_df <- clean_df %>%
  mutate(
    annual_inc_safe = pmax(annual_inc, 1),
    income_monthly  = annual_inc_safe / 12,
    debt_monthly    = pmax(income_monthly * (dti / 100), 1),
    lti             = loan_amnt / annual_inc_safe,
    dscr            = income_monthly / debt_monthly,
    interest_burden = (loan_amnt * int_rate) / annual_inc_safe,
    risk_compound   = 1.5 * lti + (dti / 20) * (revol_util / 50),
    high_risk_flag  = if_else(dti > 35 & revol_util > 75 & lti > 0.3, 1L, 0L)
  ) %>%
  select(
    annual_inc, loan_amnt, int_rate, dti, emp_length, revol_util,
    lti, dscr, interest_burden, risk_compound, high_risk_flag,
    loan_status
  )

# 4. Target Distribution (80% Good Loan / 20% Bad Loan)
target_dist <- fe_df %>%
  count(loan_status) %>%
  mutate(pct = round(n / sum(n) * 100, 2))
print(target_dist)

# 5. Feature-Target Correlation
cor_df <- fe_df %>%
  summarise(across(-loan_status, ~ cor(.x, loan_status, use = "complete.obs"))) %>%
  pivot_longer(everything(), names_to = "feature", values_to = "correlation") %>%
  arrange(desc(abs(correlation)))

print(cor_df)

# Save plot distribusi target & korelasi
p_target <- ggplot(fe_df, aes(x = factor(loan_status, labels = c("Good Loan", "Bad Loan")))) +
  geom_bar(aes(fill = factor(loan_status)), show.legend = FALSE) +
  labs(title = "Distribusi Target Kredit (N = 5,000)", x = "Status Kredit", y = "Jumlah Nasabah") +
  theme_minimal()
ggsave("target_distribution.png", p_target, width = 6, height = 4, dpi = 150)

p_cor <- ggplot(cor_df, aes(x = reorder(feature, correlation), y = correlation)) +
  geom_col(fill = "#1f77b4") +
  coord_flip() +
  labs(title = "Feature-Target Correlation", x = "Feature", y = "Correlation with Target") +
  theme_minimal()
ggsave("feature_target_correlation.png", p_cor, width = 7, height = 5, dpi = 150)

# 6. Export Cleaned & Engineered Dataset
write_csv(fe_df, "data/loan_data_engineered.csv")
cat("Selesai! Dataset tersimpan di data/loan_data_engineered.csv\n")
