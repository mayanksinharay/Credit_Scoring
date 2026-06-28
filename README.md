# ��� Credit Scoring Prediction using Machine Learning

> A complete end-to-end Machine Learning project that predicts whether a loan applicant is likely to default based on their financial history.

![Python](https://img.shields.io/badge/Python-3.14-blue?logo=python)
![scikit-learn](https://img.shields.io/badge/scikit--learn-ML-orange?logo=scikitlearn)
![Pandas](https://img.shields.io/badge/Pandas-Data%20Analysis-blue?logo=pandas)
![NumPy](https://img.shields.io/badge/NumPy-Numerical%20Computing-purple?logo=numpy)
![License](https://img.shields.io/badge/License-MIT-green)

---

# ��� Project Overview

Financial institutions evaluate applicants before approving loans.

This project builds a **Credit Scoring Model** that predicts whether an applicant is at **Low Risk** or **High Risk** of default using historical financial data.

The complete pipeline includes:

- Data Inspection
- Data Cleaning
- Feature Engineering
- Data Encoding
- Feature Scaling
- Model Training
- Model Evaluation
- Risk Prediction
- Model Comparison
- Feature Importance Analysis

---

# ��� Objectives

- Predict creditworthiness using historical financial records.
- Compare multiple Machine Learning algorithms.
- Evaluate models using industry-standard metrics.
- Save the trained model for future predictions.
- Build a reusable prediction pipeline.

---

# ��� Project Structure

```
CreditScoringProject/

│
├── data/
│   ├── credit_data.csv
│   └── credit_data_encoded.csv
│
├── models/
│   ├── logistic_model.pkl
│   ├── decision_tree.pkl
│   ├── random_forest.pkl
│   └── scaler.pkl
│
├── results/
│   ├── metrics.txt
│   ├── roc_curve.png
│   ├── feature_importance.png
│   ├── feature_importance.csv
│   └── model_comparison.png
│
├── src/
│   ├── inspect_data.py
│   ├── preprocess.py
│   ├── encode_features.py
│   ├── train.py
│   ├── compare_models.py
│   ├── predict.py
│   └── tune_random_forest.py
│
├── requirements.txt
├── README.md
├── LICENSE
└── .gitignore
```

---

# ��� Dataset Information

The dataset contains applicant financial information including:

| Feature | Description |
|----------|-------------|
| Age | Applicant age |
| Income | Annual income |
| Employment Length | Years employed |
| Home Ownership | RENT / OWN / MORTGAGE / OTHER |
| Loan Intent | Purpose of loan |
| Loan Grade | Risk grade assigned |
| Loan Amount | Requested amount |
| Interest Rate | Loan interest rate |
| Loan Percent Income | Loan amount relative to income |
| Previous Default | Previous loan default |
| Credit History Length | Years of credit history |

Target Variable:

```
loan_status

0 → Low Credit Risk

1 → High Credit Risk
```

---

# ⚙️ Machine Learning Pipeline

```
Raw Dataset
      │
      ▼
Data Inspection
      │
      ▼
Missing Value Handling
      │
      ▼
Feature Encoding
      │
      ▼
Feature Scaling
      │
      ▼
Train/Test Split
      │
      ▼
Model Training
      │
      ▼
Model Evaluation
      │
      ▼
Prediction
```

---

# ��� Models Implemented

- Logistic Regression
- Decision Tree Classifier
- Random Forest Classifier

---

# ��� Evaluation Metrics

The models are evaluated using:

- Accuracy
- Precision
- Recall
- F1 Score
- Confusion Matrix
- ROC Curve
- ROC-AUC Score

---

# ��� Model Performance

| Model | Accuracy |
|--------|----------|
| Logistic Regression | 79.13% |
| Decision Tree | 89% |
| Random Forest | 93% |

Random Forest achieved the best overall performance.

---

# ��� Feature Importance

The project visualizes feature importance using Logistic Regression coefficients.

Important predictors include:

- Loan Percent Income
- Loan Grade
- Loan Amount
- Home Ownership
- Loan Intent

---

# ��� How to Run

### Clone Repository

```bash
git clone https://github.com/YOUR_USERNAME/CreditScoringProject.git
```

```
cd CreditScoringProject
```

---

### Create Virtual Environment

Windows

```
python -m venv venv
```

Activate

```
venv\Scripts\activate
```

---

### Install Dependencies

```
pip install -r requirements.txt
```

---

### Train Model

```
python src/train.py
```

---

### Compare Models

```
python src/compare_models.py
```

---

### Predict Credit Risk

```
python src/predict.py
```

---

# ��� Sample Prediction

```
Age : 28
Income : 60000
Home Ownership : RENT
Employment Length : 4
Loan Intent : EDUCATION
Loan Grade : B
Loan Amount : 10000
Interest Rate : 10.5
Loan Percent Income : 0.17
Previous Default : N
Credit History Length : 5
```

Output

```
Prediction

LOW CREDIT RISK

Probability of Default : 8.6%

Probability of Repayment : 91.4%
```

---

# ��� Technologies Used

- Python
- Pandas
- NumPy
- Matplotlib
- Scikit-Learn
- Joblib

---

# ��� Future Improvements

- Hyperparameter Tuning (GridSearchCV)
- Cross Validation
- XGBoost
- SHAP Explainability
- Streamlit Web Application
- Docker Deployment

---

# ���‍��� Author

**Mayank Sinharay**

B.Tech Computer Science and Engineering

Interested in:

- Machine Learning
- Data Science
- Artificial Intelligence
- Software Development

---

# ⭐ If you found this project useful, consider giving it a Star!
