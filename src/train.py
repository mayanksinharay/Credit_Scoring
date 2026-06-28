import pandas as pd 
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score
from sklearn.metrics import(classification_report , confusion_matrix)
from sklearn.metrics import roc_curve, roc_auc_score
import matplotlib.pyplot as plt
import joblib

df = pd.read_csv("data/credit_data_encoded.csv")

X = df.drop("loan_status",axis=1)
y = df["loan_status"]

X_train , X_test , y_train , y_test = train_test_split(X,y,test_size=0.2,random_state=42)

scaler = StandardScaler()

X_train = scaler.fit_transform(X_train)
X_test = scaler.transform(X_test)

model = LogisticRegression(max_iter=1000,class_weight="balanced")
model.fit(X_train,y_train)

y_prob = model.predict_proba(X_test)[:,1]
y_pred = model.predict(X_test)


fpr , tpr , thresholds = roc_curve(y_test,y_prob)

roc_auc = roc_auc_score(y_test,y_prob)
print(f"ROC-AUC: {roc_auc:.4f}")

accuracy = accuracy_score(y_test,y_pred)

print(f"Accuracy: {accuracy:.4f}")

print("\nConfusion Matrix")
print(confusion_matrix(y_test, y_pred))

print("\nClassification Report")
print(classification_report(y_test, y_pred))

with open("results/metrics.txt", "w") as f:
    f.write(f"Accuracy : {accuracy:.4f}\n")
    f.write(f"ROC-AUC  : {roc_auc:.4f}\n\n")
    f.write(classification_report(y_test, y_pred))

plt.figure(figsize=(7,5))

plt.plot(fpr, tpr, label=f"AUC = {roc_auc:.3f}")

plt.plot([0,1],[0,1],'--')

plt.xlabel("False Positive Rate")

plt.ylabel("True Positive Rate")

plt.title("ROC Curve")

plt.legend()

plt.grid()

plt.savefig("results/roc_curve.png", dpi=300)

plt.show()

joblib.dump(model, "models/logistic_model.pkl")
joblib.dump(scaler, "models/scaler.pkl")

coefficients = pd.DataFrame({"Feature" : X.columns , "Coefficient" : model.coef_[0]})
coefficients["Absolute"] = coefficients["Coefficient"].abs()
coefficients = coefficients.sort_values(by = "Absolute" , ascending = True)

colors = ["green" if x < 0 else "red"
	for x in coefficients["Coefficient"]]

plt.figure(figsize=(10,6))

plt.barh(
    coefficients["Feature"],
    coefficients["Coefficient"],
    color = colors)

plt.xlabel("Coefficient")
plt.title("Feature Importance (Logistic Regression)")
plt.grid(axis="x")
plt.tight_layout()
plt.savefig("results/feature_importance.png", dpi=300)
plt.show()

coefficients.to_csv(
    "results/feature_importance.csv",
    index=False
)

print("\nModel saved successfully.")
print("Scaler saved successfully.")
print("Results saved in results/")