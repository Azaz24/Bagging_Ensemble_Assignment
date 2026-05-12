
# ============================================
# Bagging & Ensemble Methods Assignment
# ============================================

# Import Required Libraries
import pandas as pd
import numpy as np
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score

# ============================================
# Create Dataset
# ============================================

np.random.seed(42)
n = 700

data = {
    'credit_score': np.random.randint(300, 850, n),
    'annual_income': np.random.randint(20000, 120000, n),
    'loan_amount': np.random.randint(1000, 50000, n),
    'existing_debts': np.random.randint(0, 10, n),
    'account_age': np.random.randint(1, 30, n),
    'noise': np.random.randn(n),
}

df = pd.DataFrame(data)

score = (
    0.004 * df['credit_score']
    + 0.000005 * df['annual_income']
    - 0.3 * df['existing_debts']
    + 0.02 * df['account_age']
    + np.random.randn(n) * 0.5
)

df['default'] = (score < 0.5).astype(int)

# Features and Target Variable
X = df.drop(columns=['default'])
y = df['default']

# Split Dataset into Training and Testing
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

# ============================================
# TASK 1:Random Forest + Feature Importance
# ============================================

print("\n========== TASK 1 ==========\n")

# Create Random Forest Model
rf_model = RandomForestClassifier(
    n_estimators=100,
    random_state=42
)

# Train Model
rf_model.fit(X_train, y_train)

# Predictions
rf_train_pred = rf_model.predict(X_train)
rf_test_pred = rf_model.predict(X_test)

# Accuracy Scores
rf_train_accuracy = accuracy_score(y_train, rf_train_pred)
rf_test_accuracy = accuracy_score(y_test, rf_test_pred)

# Print Accuracy
print("Random Forest Training Accuracy:", rf_train_accuracy)
print("Random Forest Test Accuracy:", rf_test_accuracy)

# Feature Importance
print("\nFeature Importances:")

feature_importance = pd.DataFrame({
    'Feature': X.columns,
    'Importance': rf_model.feature_importances_
})

print(feature_importance)

# Comment:
# The feature with the lowest importance is likely "noise".
# This means that the feature does not contribute much
# to predicting whether a customer will default.

# ============================================
# TASK 2: Gradient Boosting Comparison
# ============================================

print("\n========== TASK 2 ==========\n")

# Create Gradient Boosting Model
gb_model = GradientBoostingClassifier(
    n_estimators=100,
    random_state=42
)

# Train Model
gb_model.fit(X_train, y_train)

# Predictions
gb_train_pred = gb_model.predict(X_train)
gb_test_pred = gb_model.predict(X_test)

# Accuracy Scores
gb_train_accuracy = accuracy_score(y_train, gb_train_pred)
gb_test_accuracy = accuracy_score(y_test, gb_test_pred)

# Print Accuracy
print("Gradient Boosting Training Accuracy:", gb_train_accuracy)
print("Gradient Boosting Test Accuracy:", gb_test_accuracy)

# Comment:
# Compare the training and testing accuracy of both models.
# If training accuracy is much higher than testing accuracy,
# the model may be overfitting.
# Gradient Boosting can overfit because it keeps correcting
# previous mistakes again and again.

# ============================================
# TASK 3: Control Overfitting in Gradient Boosting
# ============================================

print("\n========== TASK 3 ==========\n")

# Create Controlled Gradient Boosting Model
gb_model_control = GradientBoostingClassifier(
    n_estimators=100,
    max_depth=2,
    random_state=42
)

# Train Model
gb_model_control.fit(X_train, y_train)

# Predictions
gb_control_train_pred = gb_model_control.predict(X_train)
gb_control_test_pred = gb_model_control.predict(X_test)

# Accuracy Scores
gb_control_train_accuracy = accuracy_score(y_train, gb_control_train_pred)
gb_control_test_accuracy = accuracy_score(y_test, gb_control_test_pred)

# Print Accuracy
print("Controlled Gradient Boosting Training Accuracy:", gb_control_train_accuracy)
print("Controlled Gradient Boosting Test Accuracy:", gb_control_test_accuracy)

# Comment:
# Reducing max_depth creates smaller and simpler trees.
# Simpler trees help reduce overfitting because the model
# learns general patterns instead of memorizing training data.
# If testing accuracy improves or becomes closer to training accuracy,
# it shows that overfitting has been reduced.
