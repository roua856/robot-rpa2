"""
ML Credit Scoring Model — Bank Loan Robot 2
Replaces the rule-based Sub_CalculateCreditScore workflow
"""

import pandas as pd
import numpy as np
import pickle
import json
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import accuracy_score, classification_report

# ─────────────────────────────────────────────
# STEP 1: Generate training data
# (In real life, this comes from your past loans database)
# ─────────────────────────────────────────────
np.random.seed(42)
n = 2000

# Simulate past loan applicants
monthly_income    = np.random.randint(5000, 200000, n)       # Monthly income
loan_amount       = np.random.randint(50000, 5000000, n)     # Loan requested
existing_debt     = np.random.randint(0, 50000, n)           # Existing monthly debt
employment_status = np.random.choice(
    ['Employed', 'Self-Employed', 'Retired', 'Unemployed'], n,
    p=[0.60, 0.20, 0.10, 0.10]
)
loan_type = np.random.choice(
    ['Personal', 'Home', 'Car', 'Business', 'Education'], n
)

# Calculate ratios
annual_income  = monthly_income * 12
estimated_emi  = loan_amount / 60
total_debt     = existing_debt + estimated_emi
dti_ratio      = total_debt / monthly_income
lti_ratio      = loan_amount / annual_income

# Employment encoding for logic
emp_map = {'Employed': 1.0, 'Self-Employed': 0.75, 'Retired': 0.6, 'Unemployed': 0.1}
emp_score = np.array([emp_map[e] for e in employment_status])

# Simulate whether the loan was repaid (1=repaid, 0=defaulted)
# Based on realistic banking logic
repaid_prob = (
    (monthly_income / 200000) * 0.35 +
    np.clip(1 - dti_ratio, 0, 1) * 0.30 +
    np.clip(1 - lti_ratio / 10, 0, 1) * 0.20 +
    emp_score * 0.15
)
repaid_prob = np.clip(repaid_prob + np.random.normal(0, 0.1, n), 0, 1)
repaid = (repaid_prob > 0.5).astype(int)

# ─────────────────────────────────────────────
# STEP 2: Build the dataset
# ─────────────────────────────────────────────
le_emp  = LabelEncoder()
le_loan = LabelEncoder()

df = pd.DataFrame({
    'monthly_income':    monthly_income,
    'loan_amount':       loan_amount,
    'existing_debt':     existing_debt,
    'dti_ratio':         dti_ratio.round(4),
    'lti_ratio':         lti_ratio.round(4),
    'employment_status': le_emp.fit_transform(employment_status),
    'loan_type':         le_loan.fit_transform(loan_type),
    'repaid':            repaid
})

X = df.drop('repaid', axis=1)
y = df['repaid']

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# ─────────────────────────────────────────────
# STEP 3: Train the ML model (Random Forest)
# ─────────────────────────────────────────────
model = RandomForestClassifier(
    n_estimators=100,
    max_depth=10,
    random_state=42
)
model.fit(X_train, y_train)

# ─────────────────────────────────────────────
# STEP 4: Evaluate the model
# ─────────────────────────────────────────────
y_pred = model.predict(X_test)
accuracy = accuracy_score(y_test, y_pred)
print(f"\n✅ Model Accuracy: {accuracy*100:.1f}%")
print("\nDetailed Report:")
print(classification_report(y_test, y_pred, target_names=['Defaulted', 'Repaid']))

# Feature importance
features = X.columns.tolist()
importances = model.feature_importances_
print("\n📊 Feature Importance (what the ML cares about most):")
for feat, imp in sorted(zip(features, importances), key=lambda x: -x[1]):
    bar = "█" * int(imp * 40)
    print(f"  {feat:<22} {bar} {imp*100:.1f}%")

# ─────────────────────────────────────────────
# STEP 5: Save model + encoders
# ─────────────────────────────────────────────
pickle.dump(model,   open(r'C:\RPA\Robot2\ML\credit_model.pkl', 'wb'))
pickle.dump(le_emp,  open(r'C:\RPA\Robot2\ML\le_employment.pkl', 'wb'))
pickle.dump(le_loan, open(r'C:\RPA\Robot2\ML\le_loantype.pkl', 'wb'))
print("\n💾 Model saved to credit_model.pkl")
