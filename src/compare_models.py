import pandas as pd
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score
)

# ============================
# Load Dataset
# ============================

df = pd.read_csv("data/credit_data_encoded.csv")

X = df.drop("loan_status", axis=1)
y = df["loan_status"]

# ============================
# Train-Test Split
# ============================

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42
)

# ============================
# Feature Scaling
# (Only Logistic Regression)
# ============================

scaler = StandardScaler()

X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

# ============================
# Models
# ============================

models = {

    "Logistic Regression":
        LogisticRegression(
            max_iter=1000,
            class_weight="balanced",
            random_state=42
        ),

    "Decision Tree":
        DecisionTreeClassifier(
            random_state=42
        ),

    "Random Forest":
        RandomForestClassifier(
            n_estimators=100,
            random_state=42
        )
}

# ============================
# Model Comparison
# ============================

results = []

print("=" * 60)
print("MODEL COMPARISON")
print("=" * 60)

for name, model in models.items():

    print(f"\nTraining {name}...")

    # Logistic Regression uses scaled data
    if name == "Logistic Regression":

        model.fit(X_train_scaled, y_train)

        y_pred = model.predict(X_test_scaled)

        y_prob = model.predict_proba(X_test_scaled)[:, 1]

    # Tree-based models use original data
    else:

        model.fit(X_train, y_train)

        y_pred = model.predict(X_test)

        y_prob = model.predict_proba(X_test)[:, 1]

    # Metrics

    accuracy = accuracy_score(y_test, y_pred)

    precision = precision_score(y_test, y_pred)

    recall = recall_score(y_test, y_pred)

    f1 = f1_score(y_test, y_pred)

    auc = roc_auc_score(y_test, y_prob)

    # Store results

    results.append({

        "Model": name,

        "Accuracy": accuracy,

        "Precision": precision,

        "Recall": recall,

        "F1 Score": f1,

        "ROC-AUC": auc

    })

# ============================
# Results Table
# ============================

results_df = pd.DataFrame(results)

results_df = results_df.sort_values(
    by="ROC-AUC",
    ascending=False
)

print("\n")
print(results_df)

# Save results

results_df.to_csv(
    "results/model_comparison.csv",
    index=False
)

# ============================
# Plot Accuracy Comparison
# ============================

plt.figure(figsize=(8,5))

plt.bar(
    results_df["Model"],
    results_df["Accuracy"]
)

plt.title("Model Accuracy Comparison")

plt.ylabel("Accuracy")

plt.ylim(0.70,1.00)

plt.grid(axis="y", alpha=0.3)

plt.tight_layout()

plt.savefig(
    "results/model_accuracy_comparison.png",
    dpi=300
)

plt.show()

# ============================
# Plot ROC-AUC Comparison
# ============================

plt.figure(figsize=(8,5))

plt.bar(
    results_df["Model"],
    results_df["ROC-AUC"]
)

plt.title("Model ROC-AUC Comparison")

plt.ylabel("ROC-AUC")

plt.ylim(0.70,1.00)

plt.grid(axis="y", alpha=0.3)

plt.tight_layout()

plt.savefig(
    "results/model_roc_auc_comparison.png",
    dpi=300
)

plt.show()

# ============================
# Best Model
# ============================

best_model = results_df.iloc[0]

print("\n" + "="*60)

print("BEST MODEL")

print("="*60)

print(f"Model      : {best_model['Model']}")
print(f"Accuracy   : {best_model['Accuracy']:.4f}")
print(f"Precision  : {best_model['Precision']:.4f}")
print(f"Recall     : {best_model['Recall']:.4f}")
print(f"F1 Score   : {best_model['F1 Score']:.4f}")
print(f"ROC-AUC    : {best_model['ROC-AUC']:.4f}")

print("\nComparison completed successfully!")

print("Results saved in results/")