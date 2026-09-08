import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report, roc_auc_score, confusion_matrix

# 1. Load Data
df = pd.read_csv('loan_data_2007_2014.csv', low_memory=False)

# 2. Target Definition
bad_status = ['Charged Off', 'Default', 'Does not meet the credit policy. Status:Charged Off']
df = df[df['loan_status'].isin(['Fully Paid', 'Charged Off', 'Default', 
                                'Does not meet the credit policy. Status:Fully Paid',
                                'Does not meet the credit policy. Status:Charged Off'])].copy()

df['target'] = df['loan_status'].apply(lambda x: 1 if x in bad_status else 0)

# 3. Preprocessing Sederhana
features = ['loan_amnt', 'int_rate', 'installment', 'dti', 'annual_inc']
X = df[features].fillna(df[features].median())
y = df['target']

# 4. Train-Test Split
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)

# 5. Model 1: Logistic Regression (Wajib)
lr = LogisticRegression(max_iter=1000)
lr.fit(X_train, y_train)
y_pred_lr = lr.predict(X_test)
print("--- Logistic Regression Report ---")
print(classification_report(y_test, y_pred_lr))

# 6. Model 2: Random Forest
rf = RandomForestClassifier(n_estimators=100, random_state=42)
rf.fit(X_train, y_train)
y_pred_rf = rf.predict(X_test)
print("--- Random Forest Report ---")
print(classification_report(y_test, y_pred_rf))
