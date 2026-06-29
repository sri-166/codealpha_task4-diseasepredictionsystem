import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

# Column names for UCI Heart Disease dataset
columns = [
    'age', 'sex', 'cp', 'trestbps', 'chol',
    'fbs', 'restecg', 'thalach', 'exang',
    'oldpeak', 'slope', 'ca', 'thal', 'target'
]

# Load dataset and treat ? as missing values
df = pd.read_csv(
    "data/heart.csv",
    names=columns,
    na_values="?"
)

# Convert all columns to numeric
df = df.apply(pd.to_numeric)

# Fill missing values with median
df.fillna(df.median(), inplace=True)

# Convert target into binary
# 0 = No disease, 1 = Disease
df["target"] = (df["target"] > 0).astype(int)
print("\nTarget Distribution:")
print(df["target"].value_counts())

# Separate features and target
X = df.drop("target", axis=1)
y = df["target"]

print("Features Shape:", X.shape)
print("Target Shape:", y.shape)

# Train-test split
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

print("\nTraining Features Shape:", X_train.shape)
print("Testing Features Shape:", X_test.shape)

print("\nTraining Labels Shape:", y_train.shape)
print("Testing Labels Shape:", y_test.shape)

# Feature scaling
scaler = StandardScaler()

X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

print("\nFirst 5 Rows of Scaled Training Data:")
print(X_train_scaled[:5])

print("\nData Preprocessing Completed Successfully!")


from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC
from sklearn.ensemble import RandomForestClassifier
from xgboost import XGBClassifier

from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix
)

lr = LogisticRegression(max_iter=1000)
lr.fit(X_train_scaled, y_train)

y_pred_lr = lr.predict(X_test_scaled)

print("\nLogistic Regression Accuracy:")
print(accuracy_score(y_test, y_pred_lr))

svm = SVC()
svm.fit(X_train_scaled, y_train)

y_pred_svm = svm.predict(X_test_scaled)

print("\nSVM Accuracy:")
print(accuracy_score(y_test, y_pred_svm))

rf = RandomForestClassifier(random_state=42)
rf.fit(X_train_scaled, y_train)
y_pred_rf = rf.predict(X_test_scaled)

print("\nRandom Forest Accuracy:")
print(accuracy_score(y_test, y_pred_rf))

xgb = XGBClassifier(
    eval_metric='logloss',
    random_state=42
)

xgb.fit(X_train_scaled, y_train)
y_pred_xgb = xgb.predict(X_test_scaled)

print("\nXGBoost Accuracy:")
print(accuracy_score(y_test, y_pred_xgb))

print("\nRandom Forest Classification Report")
print(classification_report(y_test, y_pred_rf))

import joblib

# Dictionary of accuracies
accuracies = {
    "Logistic Regression": accuracy_score(y_test, y_pred_lr),
    "SVM": accuracy_score(y_test, y_pred_svm),
    "Random Forest": accuracy_score(y_test, y_pred_rf),
    "XGBoost": accuracy_score(y_test, y_pred_xgb)
}

# Find best model
best_model_name = max(accuracies, key=accuracies.get)

print("\nBest Model:", best_model_name)
print("Best Accuracy:", accuracies[best_model_name])

# Select best model
if best_model_name == "Logistic Regression":
    best_model = lr
elif best_model_name == "SVM":
    best_model = svm
elif best_model_name == "Random Forest":
    best_model = rf
else:
    best_model = xgb

# Save best model and scaler
joblib.dump(best_model, "models/heart_model.pkl")
joblib.dump(scaler, "models/heart_scaler.pkl")

print("\nHeart Disease Model Saved Successfully!")

print("\nConfusion Matrix:")
print(confusion_matrix(y_test, y_pred_rf))