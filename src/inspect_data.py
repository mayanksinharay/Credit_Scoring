import pandas as pd 

df = pd.read_csv("C:/Users/Rochana/Desktop/CreditScoringProject/data/credit_data.csv")

print("\nFirst 5 Rows:");
print(df.head())

print("\nDataset Shape")
print(df.shape)

print("\nColumns")
print(df.columns)

print("\nMissing Values:")
print(df.isnull().sum())

print("\nData Types:")
print(df.dtypes)