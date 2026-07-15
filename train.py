import pandas as pd
from sklearn.tree import DecisionTreeClassifier
import joblib

data = pd.read_csv("crop.csv")

X = data.drop("label", axis=1)
y = data["label"]

model = DecisionTreeClassifier()

model.fit(X, y)

joblib.dump(model, "model.pkl")

print("Model Saved")