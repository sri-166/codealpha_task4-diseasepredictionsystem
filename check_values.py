import pandas as pd

columns = [
    'age', 'sex', 'cp', 'trestbps', 'chol',
    'fbs', 'restecg', 'thalach', 'exang',
    'oldpeak', 'slope', 'ca', 'thal', 'target'
]

df = pd.read_csv(
    "data/heart.csv",
    names=columns,
    na_values="?"
)

df = df.apply(pd.to_numeric)
df.fillna(df.median(), inplace=True)

print("cp values:", sorted(df["cp"].unique()))
print("restecg values:", sorted(df["restecg"].unique()))
print("slope values:", sorted(df["slope"].unique()))
print("thal values:", sorted(df["thal"].unique()))
print("ca values:", sorted(df["ca"].unique()))