import pandas as pd
import joblib

from sklearn.model_selection import (
    train_test_split,
    GridSearchCV
)

from sklearn.ensemble import RandomForestClassifier

from sklearn.metrics import (
    accuracy_score,
    classification_report,
    roc_auc_score
)

# ===============================
# Load Dataset
# ===============================

df = pd.read_csv("data/credit_data_encoded.csv")

X = df.drop("loan_status", axis=1)
y = df["loan_status"]

# ===============================
# Train-Test Split
# ===============================

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42
)

# ===============================
# Base Model
# ===============================

rf = RandomForestClassifier(random_state=42)

# ===============================
# Parameter Grid
# ===============================

param_grid = {

    "n_estimators": [100, 200],

    "max_depth": [10, 20, None],

    "min_samples_split": [2, 5],

    "min_samples_leaf": [1, 2]
}

# ===============================
# Grid Search
# ===============================

grid = GridSearchCV(

    estimator=rf,

    param_grid=param_grid,

    cv=5,

    scoring="roc_auc",

    n_jobs=-1,

    verbose=2
)

print("Searching for best parameters...\n")

grid.fit(X_train, y_train)

print("\nSearch Completed!")

# ===============================
# Best Parameters
# ===============================

print("\nBest Parameters")

print(grid.best_params_)

print("\nBest Cross Validation ROC-AUC")

print(grid.best_score_)

# ===============================
# Evaluate Best Model
# ===============================

best_model = grid.best_estimator_

prediction = best_model.predict(X_test)

probability = best_model.predict_proba(X_test)[:,1]

accuracy = accuracy_score(y_test, prediction)

auc = roc_auc_score(y_test, probability)

print("\nTest Accuracy :", accuracy)

print("Test ROC-AUC :", auc)

print("\nClassification Report")

print(classification_report(y_test, prediction))

# ===============================
# Save Best Model
# ===============================

joblib.dump(
    best_model,
    "models/best_random_forest.pkl"
)

print("\nBest model saved successfully!")