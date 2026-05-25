import pandas as pd
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import (
    accuracy_score, confusion_matrix, classification_report,
    recall_score, f1_score, precision_score
)
import joblib
import os

# ── Paths ──────────────────────────────────────────────────────────────────────
DATA_URL = "https://raw.githubusercontent.com/plotly/datasets/master/diabetes.csv"
os.makedirs("model", exist_ok=True)
os.makedirs("data", exist_ok=True)

# ── Load ───────────────────────────────────────────────────────────────────────
df = pd.read_csv(DATA_URL)
print("Dataset shape:", df.shape)

# ── Clean: replace biologically impossible 0s with median ─────────────────────
cols_with_zero = ["Glucose", "BloodPressure", "SkinThickness", "Insulin", "BMI"]
df[cols_with_zero] = df[cols_with_zero].replace(0, df[cols_with_zero].median())

# ── Outlier removal (IQR) ──────────────────────────────────────────────────────
q1, q3 = df.quantile(0.25), df.quantile(0.75)
IQR = q3 - q1
df = df[~((df < q1 - 1.5 * IQR) | (df > q3 + 1.5 * IQR)).any(axis=1)]

# ── Fill remaining NaNs with median ───────────────────────────────────────────
for col in df.columns:
    df[col] = df[col].fillna(df[col].median())

df.to_csv("data/diabetes.csv", index=False)
print("Clean dataset saved → data/diabetes.csv")

# ── Features / Target ─────────────────────────────────────────────────────────
X = df.drop("Outcome", axis=1)
y = df["Outcome"]
feature_columns = list(X.columns)

# ── Scale ─────────────────────────────────────────────────────────────────────
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

# ── Split ─────────────────────────────────────────────────────────────────────
X_train, X_test, y_train, y_test = train_test_split(
    X_scaled, y, test_size=0.2, random_state=42
)

# ── Train ─────────────────────────────────────────────────────────────────────
model = LogisticRegression(max_iter=1000)
model.fit(X_train, y_train)

# ── Evaluate ──────────────────────────────────────────────────────────────────
y_pred       = model.predict(X_test)
y_pred_train = model.predict(X_train)

print("\n── Test Metrics ──────────────────────────────")
print("Test  Accuracy :", accuracy_score(y_test, y_pred))
print("Train Accuracy :", accuracy_score(y_train, y_pred_train))
print("\nConfusion Matrix:\n", confusion_matrix(y_test, y_pred))
print("\nClassification Report:\n", classification_report(y_test, y_pred))
print("Recall    :", recall_score(y_test, y_pred))
print("F1 Score  :", f1_score(y_test, y_pred))
print("Precision :", precision_score(y_test, y_pred))

# ── Save ──────────────────────────────────────────────────────────────────────
joblib.dump(model,          "model/logistic_regression.pkl")
joblib.dump(scaler,         "model/scaler.pkl")
joblib.dump(feature_columns,"model/feature_columns.pkl")
print("\nModels saved → model/")
