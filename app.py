import streamlit as st
import pandas as pd
import numpy as np
import joblib
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import (
    confusion_matrix, classification_report,
    accuracy_score, ConfusionMatrixDisplay
)
from sklearn.model_selection import train_test_split

# ── Page config ───────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="Diabetes Prediction",
    page_icon="🩺",
    layout="wide"
)

# ── Load model artifacts ──────────────────────────────────────────────────────
@st.cache_resource
def load_artifacts():
    model           = joblib.load("model/logistic_regression.pkl")
    scaler          = joblib.load("model/scaler.pkl")
    feature_columns = joblib.load("model/feature_columns.pkl")
    return model, scaler, feature_columns

@st.cache_data
def load_data():
    return pd.read_csv("data/diabetes.csv")

model, scaler, feature_columns = load_artifacts()
df = load_data()

# ── Title ─────────────────────────────────────────────────────────────────────
st.title("🩺 Diabetes Prediction")
st.write("Predict diabetes diagnosis using a trained **Logistic Regression** model on the Pima Indians dataset.")

# ── Sidebar inputs ────────────────────────────────────────────────────────────
st.sidebar.header("Enter Patient Details")

pregnancies  = st.sidebar.slider("Pregnancies",          0,   20,   2)
glucose      = st.sidebar.slider("Glucose (mg/dL)",     40,  200, 120)
blood_pressure = st.sidebar.slider("Blood Pressure (mm Hg)", 40, 130, 70)
skin_thickness = st.sidebar.slider("Skin Thickness (mm)",    10,  99,  23)
insulin      = st.sidebar.slider("Insulin (µU/mL)",      15,  900, 80)
bmi          = st.sidebar.slider("BMI",                 15.0, 70.0, 28.0)
dpf          = st.sidebar.slider("Diabetes Pedigree Function", 0.05, 2.5, 0.47)
age          = st.sidebar.slider("Age",                  21,   90,  33)

# ── Prediction ────────────────────────────────────────────────────────────────
input_data = pd.DataFrame([[
    pregnancies, glucose, blood_pressure, skin_thickness,
    insulin, bmi, dpf, age
]], columns=feature_columns)

input_scaled = scaler.transform(input_data)
prediction   = model.predict(input_scaled)[0]
probability  = model.predict_proba(input_scaled)[0]

st.subheader("Prediction Result")
col_p1, col_p2, col_p3 = st.columns(3)

with col_p1:
    if prediction == 1:
        st.error("⚠️ Diabetic (Positive)")
    else:
        st.success("✅ Non-Diabetic (Negative)")

with col_p2:
    st.metric("Probability: Diabetic",    f"{probability[1]*100:.1f}%")

with col_p3:
    st.metric("Probability: Non-Diabetic", f"{probability[0]*100:.1f}%")

st.markdown("---")

# ── Dataset Preview ───────────────────────────────────────────────────────────
st.subheader("📋 Dataset Preview")
st.dataframe(df.head(10))

st.markdown(f"**Total samples (after cleaning):** {len(df)} &nbsp;|&nbsp; "
            f"**Diabetic:** {df['Outcome'].sum()} &nbsp;|&nbsp; "
            f"**Non-Diabetic:** {(df['Outcome'] == 0).sum()}")

st.markdown("---")

# ── Visualizations ────────────────────────────────────────────────────────────
st.subheader("📊 Data Visualizations")

col1, col2 = st.columns(2)

with col1:
    st.markdown("**Glucose Distribution by Outcome**")
    fig, ax = plt.subplots()
    for outcome, label, color in [(0, "Non-Diabetic", "steelblue"), (1, "Diabetic", "tomato")]:
        ax.hist(df[df["Outcome"] == outcome]["Glucose"],
                bins=25, alpha=0.6, label=label, color=color)
    ax.set_xlabel("Glucose (mg/dL)")
    ax.set_ylabel("Count")
    ax.legend()
    st.pyplot(fig)
    plt.close()

with col2:
    st.markdown("**BMI Distribution by Outcome**")
    fig, ax = plt.subplots()
    for outcome, label, color in [(0, "Non-Diabetic", "steelblue"), (1, "Diabetic", "tomato")]:
        ax.hist(df[df["Outcome"] == outcome]["BMI"],
                bins=25, alpha=0.6, label=label, color=color)
    ax.set_xlabel("BMI")
    ax.set_ylabel("Count")
    ax.legend()
    st.pyplot(fig)
    plt.close()

col3, col4 = st.columns(2)

with col3:
    st.markdown("**Age vs Outcome (Mean & Std)**")
    fig, ax = plt.subplots()
    age_means = df.groupby("Outcome")["Age"].mean()
    age_stds  = df.groupby("Outcome")["Age"].std()
    ax.bar(["Non-Diabetic", "Diabetic"], age_means.values,
           yerr=age_stds.values, color=["steelblue","tomato"],
           capsize=5, alpha=0.8)
    ax.set_ylabel("Age")
    ax.set_title("Mean Age ± Std by Outcome")
    st.pyplot(fig)
    plt.close()

with col4:
    st.markdown("**Outcome Class Balance**")
    fig, ax = plt.subplots()
    counts = df["Outcome"].value_counts()
    ax.pie(counts.values, labels=["Non-Diabetic", "Diabetic"],
           autopct="%1.1f%%", colors=["steelblue", "tomato"],
           startangle=90)
    ax.set_title("Class Distribution")
    st.pyplot(fig)
    plt.close()

st.markdown("---")

# ── Correlation Matrix ────────────────────────────────────────────────────────
st.subheader("🔗 Correlation Matrix")
fig, ax = plt.subplots(figsize=(9, 6))
corr = df.corr()
sns.heatmap(corr, annot=True, fmt=".2f", cmap="coolwarm",
            linewidths=0.5, ax=ax)
st.pyplot(fig)
plt.close()

st.markdown("---")

# ── Model Evaluation ──────────────────────────────────────────────────────────
st.subheader("📈 Model Evaluation")

X = df.drop("Outcome", axis=1)
y = df["Outcome"]
X_scaled_all = scaler.transform(X)
X_train, X_test, y_train, y_test = train_test_split(
    X_scaled_all, y, test_size=0.2, random_state=42
)
y_pred       = model.predict(X_test)
y_pred_train = model.predict(X_train)

col_e1, col_e2, col_e3, col_e4 = st.columns(4)
col_e1.metric("Test Accuracy",  f"{accuracy_score(y_test,  y_pred)*100:.1f}%")
col_e2.metric("Train Accuracy", f"{accuracy_score(y_train, y_pred_train)*100:.1f}%")

from sklearn.metrics import recall_score, f1_score, precision_score
col_e3.metric("Precision", f"{precision_score(y_test, y_pred)*100:.1f}%")
col_e4.metric("Recall",    f"{recall_score(y_test, y_pred)*100:.1f}%")

col_m1, col_m2 = st.columns(2)

with col_m1:
    st.markdown("**Confusion Matrix**")
    fig, ax = plt.subplots()
    cm = confusion_matrix(y_test, y_pred)
    disp = ConfusionMatrixDisplay(cm, display_labels=["Non-Diabetic","Diabetic"])
    disp.plot(ax=ax, colorbar=False, cmap="Blues")
    st.pyplot(fig)
    plt.close()

with col_m2:
    st.markdown("**Classification Report**")
    report = classification_report(
        y_test, y_pred,
        target_names=["Non-Diabetic", "Diabetic"],
        output_dict=True
    )
    report_df = pd.DataFrame(report).T.round(2)
    st.dataframe(report_df)

st.markdown("---")

# ── Feature Importance (coefficients) ────────────────────────────────────────
st.subheader("⚖️ Feature Importance (Model Coefficients)")
coef_df = pd.DataFrame({
    "Feature":     feature_columns,
    "Coefficient": model.coef_[0]
}).sort_values("Coefficient", ascending=False)

fig, ax = plt.subplots(figsize=(8, 4))
colors = ["tomato" if c > 0 else "steelblue" for c in coef_df["Coefficient"]]
ax.barh(coef_df["Feature"], coef_df["Coefficient"], color=colors)
ax.axvline(0, color="black", linewidth=0.8)
ax.set_xlabel("Coefficient Value")
ax.set_title("Logistic Regression Coefficients\n(positive → increases diabetes risk)")
st.pyplot(fig)
plt.close()
