import pandas as pd
import joblib

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC
from sklearn.ensemble import RandomForestClassifier
from xgboost import XGBClassifier
from sklearn.metrics import accuracy_score, classification_report

# ==========================================
# Load Dataset
# ==========================================
df = pd.read_csv("data/breast_cancer.csv")

print("First 5 rows:")
print(df.head())

print("\nDataset Shape:")
print(df.shape)

print("\nMissing Values:")
print(df.isnull().sum())

# ==========================================
# Drop unnecessary columns
# ==========================================
if 'id' in df.columns:
    df.drop('id', axis=1, inplace=True)

if 'Unnamed: 32' in df.columns:
    df.drop('Unnamed: 32', axis=1, inplace=True)

# ==========================================
# Convert diagnosis column
# M = Malignant = 1
# B = Benign = 0
# ==========================================
df["diagnosis"] = df["diagnosis"].map({'M': 1, 'B': 0})

# ==========================================
# Features and Target
# ==========================================
X = df.drop("diagnosis", axis=1)
y = df["diagnosis"]
print(X.columns)

print("\nFeatures Shape:", X.shape)
print("Target Shape:", y.shape)

# ==========================================
# Train-Test Split
# ==========================================
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

# ==========================================
# Feature Scaling
# ==========================================
scaler = StandardScaler()

X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

print("\nData Preprocessing Completed Successfully!")

# ==========================================
# Logistic Regression
# ==========================================
lr = LogisticRegression(max_iter=1000)

lr.fit(X_train_scaled, y_train)

y_pred_lr = lr.predict(X_test_scaled)

print("\nLogistic Regression Accuracy:")
print(accuracy_score(y_test, y_pred_lr))

# ==========================================
# SVM
# ==========================================
svm = SVC()

svm.fit(X_train_scaled, y_train)

y_pred_svm = svm.predict(X_test_scaled)

print("\nSVM Accuracy:")
print(accuracy_score(y_test, y_pred_svm))

# ==========================================
# Random Forest
# ==========================================
rf = RandomForestClassifier(random_state=42)

rf.fit(X_train_scaled, y_train)
y_pred_rf = rf.predict(X_test_scaled)

print("\nRandom Forest Accuracy:")
print(accuracy_score(y_test, y_pred_rf))

# ==========================================
# XGBoost
# ==========================================
xgb = XGBClassifier(
    eval_metric='logloss',
    random_state=42
)

xgb.fit(X_train_scaled, y_train)
y_pred_xgb = xgb.predict(X_test_scaled)

print("\nXGBoost Accuracy:")
print(accuracy_score(y_test, y_pred_xgb))

# ==========================================
# Classification Report
# ==========================================
print("\nClassification Report (XGBoost):")
print(classification_report(y_test, y_pred_xgb))

# ==========================================
# Find Best Model
# ==========================================
accuracies = {
    "Logistic Regression": accuracy_score(y_test, y_pred_lr),
    "SVM": accuracy_score(y_test, y_pred_svm),
    "Random Forest": accuracy_score(y_test, y_pred_rf),
    "XGBoost": accuracy_score(y_test, y_pred_xgb)
}

best_model_name = max(accuracies, key=accuracies.get)

print("\nBest Model:", best_model_name)
print("Best Accuracy:", accuracies[best_model_name])

# ==========================================
# Save Best Model
# ==========================================
if best_model_name == "Logistic Regression":
    best_model = lr
elif best_model_name == "SVM":
    best_model = svm
elif best_model_name == "Random Forest":
    best_model = rf
else:
    best_model = xgb

joblib.dump(best_model, "models/breast_model.pkl")
joblib.dump(scaler, "models/breast_scaler.pkl")

print("\nBreast Cancer Model Saved Successfully!")