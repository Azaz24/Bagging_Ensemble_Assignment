# Bagging & Ensemble Methods using Machine Learning

## 📌 Project Overview

This project demonstrates the implementation and comparison of two powerful ensemble Machine Learning algorithms:

- Random Forest Classifier 
- Gradient Boosting Classifier 

The goal of this project is to predict whether a customer is likely to default on a loan using synthetic retail customer data.

The project also explores:

- Model performance comparison
- Feature importance analysis
- Overfitting detection
- Overfitting control techniques

---

# 📊 Dataset Features

The dataset contains the following features:

- `credit_score`
- `annual_income`
- `loan_amount`
- `existing_debts`
- `account_age`
- `noise`

Target Variable:

- `loan_default`

---

# 🛠️ Technologies Used

- Python
- Pandas
- NumPy
- Scikit-learn
- VS Code

---

# 📂 Project Structure

```bash
Bagging_Ensemble_Assignment/
│
├── assignment.py
├── README.md
└── requirements.txt
```

---

# 🚀 Tasks Performed

## Task 1 — Random Forest + Feature Importance

### ✔ Objectives

- Train a `RandomForestClassifier`
- Evaluate training and testing accuracy
- Analyze feature importance

### ✔ Results

| Metric | Value |
|---|---|
| Training Accuracy | 1.00 |
| Testing Accuracy | 0.90 |

### ✔ Key Features

- Credit Score
- Existing Debts

---

## Task 2 — Gradient Boosting Comparison

### ✔ Objectives

- Train a `GradientBoostingClassifier`
- Compare performance with Random Forest

### ✔ Results

| Metric | Value |
|---|---|
| Training Accuracy | 0.99 |
| Testing Accuracy | 0.88 |

### ✔ Observation

The model showed slight overfitting because training accuracy was significantly higher than testing accuracy.

---

## Task 3 — Overfitting Control

### ✔ Objectives

- Reduce model complexity using `max_depth=2`
- Improve generalization

### ✔ Results

| Metric | Value |
|---|---|
| Training Accuracy | 0.95 |
| Testing Accuracy | 0.87 |

### ✔ Observation

Reducing the depth helped control overfitting and improved model generalization.

---

# 🔄 Machine Learning Workflow

1. Dataset creation/loading
2. Data preprocessing
3. Train-test split
4. Random Forest model training
5. Gradient Boosting model training
6. Model comparison
7. Overfitting control
8. Final evaluation

---

# 📈 Final Conclusion

- Random Forest achieved the best overall performance.
- Gradient Boosting performed well but showed slight overfitting.
- Limiting model depth reduced overfitting.
- Ensemble methods are highly effective for predictive analytics tasks.

---

# 🧠 Key Learning Outcomes

- Understanding ensemble learning
- Comparing bagging vs boosting
- Feature importance analysis
- Overfitting detection and control
- Model evaluation techniques

---

# ▶️ How to Run the Project

## Step 1: Clone the Repository

```bash
git clone https://github.com/your-username/Bagging_Ensemble_Assignment.git
```

## Step 2: Open Project Folder

```bash
cd Bagging_Ensemble_Assignment
```

## Step 3: Install Dependencies

```bash
pip install -r requirements.txt
```

## Step 4: Run the Python File

```bash
python assignment.py
```

---

# 📌 Author

** Azaz Ahmed **

Machine Learning Enthusiast 🚀