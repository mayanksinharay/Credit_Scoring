import pandas as pd

df = pd.read_csv("C:/Users/Rochana/Desktop/CreditScoringProject/data/credit_data_cleaned.csv")

grade_map = {
    'A':0,
    'B':1,
    'C':2,
    'D':3,
    'E':4,
    'F':5,
    'G':6
}

df["loan_grade"] = df["loan_grade"].map(grade_map)

df["cb_person_default_on_file"] = (df["cb_person_default_on_file"].map({'N':0,'Y':1}))

df = pd.get_dummies(df,columns=["person_home_ownership","loan_intent"],drop_first=True)

print(df.dtypes)

df.to_csv("C:/Users/Rochana/Desktop/CreditScoringProject/data/credit_data_encoded.csv",index=False)

print("Encoding completed.")