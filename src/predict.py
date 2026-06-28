import joblib
import pandas as pd

#loading the saved model
model = joblib.load("models/logistic_model.pkl")
scaler = joblib.load("models/scaler.pkl")


print("=" * 45)
print("        CREDIT SCORING SYSTEM")
print("=" * 45)

# Age
age = int(input("Age : "))

# Income
income = float(input("Income : "))

# Home Ownership
valid_home = ["RENT", "OWN", "MORTGAGE", "OTHER"]
home = input("Home Ownership (RENT/OWN/MORTGAGE/OTHER): ").upper()

if home not in valid_home:
    print("Error: Invalid Home Ownership.")
    exit()

# Employment Length
emp = float(input("Employment Length : "))

# Loan Intent
valid_intent = [
    "PERSONAL",
    "EDUCATION",
    "MEDICAL",
    "VENTURE",
    "HOMEIMPROVEMENT",
    "DEBTCONSOLIDATION"
]

intent = input(
    "Loan Intent (PERSONAL/EDUCATION/MEDICAL/VENTURE/HOMEIMPROVEMENT/DEBTCONSOLIDATION): "
).upper()

if intent not in valid_intent:
    print("Error: Invalid Loan Intent.")
    exit()

# Loan Grade
grade = input("Loan Grade (A-G): ").upper()

grade_map = {
    "A": 0,
    "B": 1,
    "C": 2,
    "D": 3,
    "E": 4,
    "F": 5,
    "G": 6
}

if grade not in grade_map:
    print("Error: Invalid Loan Grade.")
    exit()

grade = grade_map[grade]

# Loan Details
loan = float(input("Loan Amount : "))
interest = float(input("Interest Rate : "))
percent = float(input("Loan Percent Income : "))

# Previous Default
default = input("Previous Default (Y/N): ").upper()

if default not in ["Y", "N"]:
    print("Error: Please enter only Y or N.")
    exit()

default = 1 if default == "Y" else 0

# Credit History
history = int(input("Credit History Length : "))

home_other = 0
home_own = 0
home_rent = 0

intent_education = 0
intent_home = 0
intent_medical = 0
intent_personal = 0
intent_venture = 0

if home == "OTHER":
    home_other = 1
elif home == "OWN":
    home_own = 1
elif home == "RENT":
    home_rent = 1

if intent == "EDUCATION":
    intent_education = 1

elif intent == "HOMEIMPROVEMENT":
    intent_home = 1

elif intent == "MEDICAL":
    intent_medical = 1

elif intent == "PERSONAL":
    intent_personal = 1

elif intent == "VENTURE":
    intent_venture = 1



input_df = pd.DataFrame([{
    "person_age": age,
    "person_income": income,
    "person_emp_length": emp,
    "loan_grade": grade,
    "loan_amnt": loan,
    "loan_int_rate": interest,
    "loan_percent_income": percent,
    "cb_person_default_on_file": default,
    "cb_person_cred_hist_length": history,
    "person_home_ownership_OTHER": home_other,
    "person_home_ownership_OWN": home_own,
    "person_home_ownership_RENT": home_rent,
    "loan_intent_EDUCATION": intent_education,
    "loan_intent_HOMEIMPROVEMENT": intent_home,
    "loan_intent_MEDICAL": intent_medical,
    "loan_intent_PERSONAL": intent_personal,
    "loan_intent_VENTURE": intent_venture
}])

input_scaled = scaler.transform(input_df)

#predicting
prediction = model.predict(input_scaled)[0]
probability = model.predict_proba(input_scaled)[0]


print("\n========================================")
print("Prediction")
print("========================================")

print("\nCustomer Summary")

print(f"Age : {age}")
print(f"Income : {income}")
print(f"Loan Amount : {loan}")
print(f"Loan Grade : {grade}")

risk = probability[1] * 100

if prediction == 1:
    print(f"HIGH CREDIT RISK ({risk:.2f}%)")
else:
    print(f"LOW CREDIT RISK ({risk:.2f}%)")

print(f"\nProbability of Default : {probability[1]*100:.2f}%")
print(f"Probability of Repayment : {probability[0]*100:.2f}%")