# ==============================================================================
# PROJECT: Credit Risk Prediction (ID/X Partners)
# FILE: 01_eda_and_data_cleaning.R
# DESCRIPTION: Data Understanding, Cleaning, Feature Engineering & EDA
# ==============================================================================

# 1. LOAD LIBRARIES & SETUP
# ------------------------------------------------------------------------------
if (!require("pacman")) install.packages("pacman")
pacman::p_load(tidyverse, corrplot, gridExtra, scales)

set.seed(42)

# 2. DATA UNDERSTANDING & LOADING
# ------------------------------------------------------------------------------
cat("--- Loading Raw Dataset ---\n")
df_raw <- read.csv("C:/Users/HP/Downloads/loan_data_2007_2014.csv", stringsAsFactors = FALSE)

# Eksplorasi Struktur Dataset
cat("Dimensi dataset awal:", dim(df_raw), "\n")
glimpse(df_raw)

# 3. CREATING TARGET VARIABLE (DOMAIN KNOWLEDGE)
# ------------------------------------------------------------------------------
# Mendefinisikan Bad Loan (1) vs Good Loan (0) berdasarkan loan_status
bad_status <- c("Charged Off", "Default", 
                "Does not meet the credit policy. Status:Charged Off")

df_filtered <- df_raw %>%
  filter(loan_status %in% c("Fully Paid", "Charged Off", "Default", 
                            "Does not meet the credit policy. Status:Fully Paid",
                            "Does not meet the credit policy. Status:Charged Off")) %>%
  mutate(
    target = if_else(loan_status %in% bad_status, 1, 0)
  )

cat("Distribusi Target Variable:\n")
print(table(df_filtered$target))
print(prop.table(table(df_filtered$target)) * 100)

# 4. DATA CLEANING & PREPROCESSING
# ------------------------------------------------------------------------------
# A. Hapus kolom dengan missing value > 40%
missing_ratio <- colMeans(is.na(df_filtered))
cols_to_keep <- names(missing_ratio[missing_ratio < 0.4])

df_clean <- df_filtered %>% select(all_of(cols_to_keep))

# B. Hapus kolom ID, teks bebas, atau data tanggal yang tidak relevan
cols_to_drop <- c("X", "id", "member_id", "url", "title", "emp_title", 
                  "zip_code", "issue_d", "earliest_cr_line", "last_pymnt_d", 
                  "next_pymnt_d", "last_credit_pull_d", "loan_status")
df_clean <- df_clean %>% select(-any_of(cols_to_drop))

# C. Feature Engineering (Parsing Teks ke Numerik)
df_clean <- df_clean %>%
  mutate(
    term_months = as.numeric(str_extract(term, "\\d+")),
    emp_length_years = parse_number(emp_length),
    emp_length_years = ifelse(is.na(emp_length_years), 0, emp_length_years)
  ) %>%
  select(-term, -emp_length)

# D. Imputasi Missing Values (Median untuk numerik, Mode/Unknown untuk karakter)
df_clean <- df_clean %>%
  mutate(across(where(is.numeric), ~ifelse(is.na(.), median(., na.rm = TRUE), .))) %>%
  mutate(across(where(is.character), ~ifelse(is.na(.), "Unknown", .)))

# 5. EXPLORATORY DATA ANALYSIS (EDA) & VISUALIZATION
# ------------------------------------------------------------------------------
# Plot 1: Distribusi Target (Good vs Bad)
p1 <- ggplot(df_clean, aes(x = as.factor(target), fill = as.factor(target))) +
  geom_bar() +
  scale_fill_manual(values = c("#1f77b4", "#d62728"), labels = c("Good (0)", "Bad (1)")) +
  scale_y_continuous(labels = comma) +
  labs(title = "Distribusi Class Target Credit Risk", x = "Status Credit Risk", y = "Jumlah Peminjam") +
  theme_minimal() +
  theme(legend.position = "none")

# Plot 2: Interest Rate vs Credit Risk
p2 <- ggplot(df_clean, aes(x = as.factor(target), y = int_rate, fill = as.factor(target))) +
  geom_boxplot(alpha = 0.7) +
  scale_fill_manual(values = c("#1f77b4", "#d62728")) +
  labs(title = "Suku Bunga Berdasarkan Risiko Kredit", x = "Status (0: Good, 1: Bad)", y = "Interest Rate (%)") +
  theme_minimal() +
  theme(legend.position = "none")

# Tampilkan Plot Utama Side-by-Side
grid.arrange(p1, p2, ncol = 2)

# Plot 3: Matriks Korelasi Fitur Numerik
num_vars <- df_clean %>% 
  select(loan_amnt, int_rate, installment, dti, annual_inc, total_acc, target)

cor_matrix <- cor(num_vars, use = "complete.obs")
corrplot(cor_matrix, method = "color", type = "upper", 
         addCoef.col = "black", number.cex = 0.7, 
         title = "Correlation Matrix", mar = c(0,0,1,0))

# 6. SAVE CLEANED DATASET
# ------------------------------------------------------------------------------
write.csv(df_clean, "loan_data_cleaned.csv", row.names = FALSE)
cat("\n--- Data Cleaning Selesai! Data disimpan ke 'loan_data_cleaned.csv' ---\n")