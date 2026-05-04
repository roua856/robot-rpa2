import pickle
import json
import sys
import warnings
warnings.filterwarnings('ignore')

def score(monthly_income, loan_amount, existing_debt, employment_status, loan_type):

    # Load model and encoders
    model   = pickle.load(open(r'C:\RPA\Robot2\ML\credit_model.pkl', 'rb'))
    le_emp  = pickle.load(open(r'C:\RPA\Robot2\ML\le_employment.pkl', 'rb'))
    le_loan = pickle.load(open(r'C:\RPA\Robot2\ML\le_loantype.pkl', 'rb'))

    # Calculate ratios
    annual_income = float(monthly_income) * 12
    estimated_emi = float(loan_amount) / 60
    total_debt    = float(existing_debt) + estimated_emi
    dti_ratio     = total_debt / float(monthly_income)
    lti_ratio     = float(loan_amount) / annual_income

    # Encode inputs
    try:
        emp_enc  = le_emp.transform([employment_status])[0]
    except:
        emp_enc  = 0

    try:
        loan_enc = le_loan.transform([loan_type])[0]
    except:
        loan_enc = 0

    # Run ML model
    features = [[
        float(monthly_income),
        float(loan_amount),
        float(existing_debt),
        dti_ratio,
        lti_ratio,
        emp_enc,
        loan_enc
    ]]

    prob         = model.predict_proba(features)[0][1]
    credit_score = int(round(prob * 100))

    # Risk level
    if   credit_score >= 80: risk_level = "Low"
    elif credit_score >= 50: risk_level = "Medium"
    else:                    risk_level = "High"

    # Return JSON string
    result = {
        "creditScore":      credit_score,
        "riskLevel":        risk_level,
        "dtiRatio":         round(dti_ratio, 4),
        "ltiRatio":         round(lti_ratio, 4),
        "repayProbability": round(prob * 100, 1)
    }

    return json.dumps(result)


if __name__ == "__main__":
    monthly_income    = float(sys.argv[1])
    loan_amount       = float(sys.argv[2])
    existing_debt     = float(sys.argv[3])
    employment_status = sys.argv[4]
    loan_type         = sys.argv[5]
    print(score(monthly_income, loan_amount, existing_debt, employment_status, loan_type))