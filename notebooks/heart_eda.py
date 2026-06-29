# ==========================================
# Heart Disease Dataset - Exploratory Data Analysis
# ==========================================

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

sns.set_style("whitegrid")

# Column names for UCI Heart Disease dataset
columns = [
    'age', 'sex', 'cp', 'trestbps', 'chol',
    'fbs', 'restecg', 'thalach', 'exang',
    'oldpeak', 'slope', 'ca', 'thal', 'target'
]

# Load dataset
df = pd.read_csv(
    "data/heart.csv",
    names=columns,
    na_values="?"
)

# Convert all columns to numeric
df = df.apply(pd.to_numeric)

# Display information
print("\nFirst 5 Rows:")
print(df.head())

print("\nDataset Shape:")
print(df.shape)

print("\nColumn Names:")
print(df.columns)

print("\nDataset Information:")
print(df.info())

print("\nStatistical Summary:")
print(df.describe())

# Missing values
print("\nMissing Values:")
print(df.isnull().sum())

# Fill missing values with median
df.fillna(df.median(), inplace=True)

# Duplicate rows
print("\nDuplicate Rows:", df.duplicated().sum())

# Convert target to binary
df["target"] = (df["target"] > 0).astype(int)

# Target distribution
print("\nTarget Value Counts:")
print(df["target"].value_counts())

plt.figure(figsize=(6,4))
sns.countplot(x="target", data=df)
plt.title("Target Distribution")
plt.show()

# Histograms
df.hist(figsize=(15,12))
plt.suptitle("Feature Distributions")
plt.show()

# Correlation Heatmap
plt.figure(figsize=(14,10))
sns.heatmap(df.corr(), annot=True, cmap="coolwarm")
plt.title("Correlation Heatmap")
plt.show()

# Age Distribution
plt.figure(figsize=(7,5))
sns.histplot(df["age"], bins=20, kde=True)
plt.title("Age Distribution")
plt.show()

# Cholesterol Distribution
plt.figure(figsize=(7,5))
sns.histplot(df["chol"], bins=20, kde=True)
plt.title("Cholesterol Distribution")
plt.show()

# Blood Pressure Distribution
plt.figure(figsize=(7,5))
sns.histplot(df["trestbps"], bins=20, kde=True)
plt.title("Resting Blood Pressure Distribution")
plt.show()

# Maximum Heart Rate Distribution
plt.figure(figsize=(7,5))
sns.histplot(df["thalach"], bins=20, kde=True)
plt.title("Maximum Heart Rate Distribution")
plt.show()

# Boxplots
plt.figure(figsize=(8,5))
sns.boxplot(x=df["age"])
plt.title("Age Boxplot")
plt.show()

plt.figure(figsize=(8,5))
sns.boxplot(x=df["chol"])
plt.title("Cholesterol Boxplot")
plt.show()

plt.figure(figsize=(8,5))
sns.boxplot(x=df["trestbps"])
plt.title("Resting Blood Pressure Boxplot")
plt.show()

# Age vs Target
plt.figure(figsize=(8,5))
sns.boxplot(x="target", y="age", data=df)
plt.title("Age vs Target")
plt.show()

# Pairplot
sns.pairplot(
    df[["age", "trestbps", "chol", "thalach", "target"]],
    hue="target"
)
plt.show()

print("\nEDA Completed Successfully!")