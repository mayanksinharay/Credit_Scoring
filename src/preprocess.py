import pandas as pd

df = pd.read_csv("C:/Users/Rochana/Desktop/CreditScoringProject/data/credit_data.csv")

print(df.info())

df["person_emp_length"] = df["person_emp_length"].fillna(df["person_emp_length"].median())

df["loan_int_rate"] = df["loan_int_rate"].fillna(df["loan_int_rate"].median())

print(df.isnull().sum())

print(df["person_home_ownership"].unique())
print(df["loan_intent"].unique())
print(df["loan_grade"].unique())
print(df["cb_person_default_on_file"].unique())

df.to_csv("data/credit_data_cleaned.csv", index=False)

print("Preprocessing completed.")