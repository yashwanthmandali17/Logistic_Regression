# Diabetes Prediction — Logistic Regression

## Overview
This project predicts diabetes diagnosis using patient health metrics and a trained **Logistic Regression** model.  
It is structured identically to the [Medical Insurance Cost Prediction](https://github.com/yashwanthmandali17/Linear_Regression) project, adapted for classification instead of regression.

## Features
- Data Cleaning & Preprocessing (IQR outlier removal, zero-replacement with median)
- Feature Scaling (StandardScaler)
- Logistic Regression Model
- Model Evaluation (Accuracy, Precision, Recall, F1, Confusion Matrix)
- Interactive Streamlit Dashboard
- Diabetes Risk Prediction with probability scores
- Data Visualisations (distributions, correlation matrix, feature importance)

## Dataset
**Pima Indians Diabetes Dataset** — sourced from Plotly's public datasets.

| Feature | Description |
|---|---|
| Pregnancies | Number of pregnancies |
| Glucose | Plasma glucose concentration (mg/dL) |
| BloodPressure | Diastolic blood pressure (mm Hg) |
| SkinThickness | Triceps skin fold thickness (mm) |
| Insulin | 2-Hour serum insulin (µU/mL) |
| BMI | Body mass index |
| DiabetesPedigreeFunction | Diabetes pedigree function |
| Age | Age in years |
| **Outcome** | **Target — 1 = Diabetic, 0 = Non-Diabetic** |

## Technologies
- Python · Pandas · NumPy · Scikit-Learn · Matplotlib · Seaborn · Streamlit · Joblib

## Project Structure
```
diabetes-logistic-regression/
│
├── app.py
├── train_model.py
├── requirements.txt
├── README.md
│
├── data/
│   └── diabetes.csv
│
└── model/
    ├── logistic_regression.pkl
    ├── scaler.pkl
    └── feature_columns.pkl
```

## Run the Project

### Install Dependencies
```bash
pip install -r requirements.txt
```

### Train the Model
```bash
python train_model.py
```

### Run Streamlit App
```bash
streamlit run app.py
```

## Dashboard Features
- Patient input sliders (sidebar)
- Prediction result with probability breakdown
- Dataset preview
- Glucose & BMI distributions by outcome
- Age vs Outcome bar chart
- Class balance pie chart
- Correlation heatmap
- Confusion Matrix & Classification Report
- Feature Importance (logistic regression coefficients)

## Model
**Algorithm:** Logistic Regression

**Evaluation Metrics:**
- Accuracy
- Precision
- Recall
- F1 Score
- Confusion Matrix

## Evaluation Metrics Explained
| Metric | Formula |
|---|---|
| Accuracy | (TP + TN) / (TP + TN + FP + FN) |
| Precision | TP / (TP + FP) |
| Recall | TP / (TP + FN) |
| F1 Score | 2 × (Precision × Recall) / (Precision + Recall) |

## Future Improvements
- Random Forest Classifier
- XGBoost Classifier
- Hyperparameter Tuning (GridSearchCV)
- ROC-AUC Curve
- Docker Deployment
- Cloud Deployment
