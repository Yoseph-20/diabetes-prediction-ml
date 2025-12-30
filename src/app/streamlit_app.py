import streamlit as st
import pandas as pd
import numpy as np
import joblib
from pathlib import Path

# -----------------------------
# PAGE CONFIG
# -----------------------------
st.set_page_config(
    page_title="Diabetes Prediction App",
    layout="centered"
)

st.title("Diabetes Prediction System")
st.write("Machine Learning–based clinical decision support tool")

# -----------------------------
# PATHS
# -----------------------------
BASE_DIR = Path(__file__).resolve().parents[2]

MODEL_PATH = BASE_DIR / "src" / "models" / "final_model.pkl"
FIGURES_PATH = BASE_DIR / "reports" / "figures"

# -----------------------------
# LOAD MODEL
# -----------------------------
@st.cache_resource
def load_model():
    return joblib.load(MODEL_PATH)

model = load_model()

# -----------------------------
# SIDEBAR INPUTS
# -----------------------------
st.sidebar.header("Patient Information")

pregnancies = st.sidebar.number_input("Pregnancies", min_value=0, max_value=20, value=1)
glucose = st.sidebar.number_input("Glucose Level", min_value=0, max_value=300, value=120)
blood_pressure = st.sidebar.number_input("Blood Pressure", min_value=0, max_value=200, value=70)
skin_thickness = st.sidebar.number_input("Skin Thickness", min_value=0, max_value=100, value=20)
insulin = st.sidebar.number_input("Insulin", min_value=0, max_value=900, value=80)
bmi = st.sidebar.number_input("BMI", min_value=0.0, max_value=70.0, value=25.0)
dpf = st.sidebar.number_input("Diabetes Pedigree Function", min_value=0.0, max_value=3.0, value=0.5)
age = st.sidebar.number_input("Age", min_value=1, max_value=120, value=33)

# Feature engineering (must match preprocessing)
age_glucose = age * glucose

# -----------------------------
# CREATE INPUT DATAFRAME
# -----------------------------
input_data = pd.DataFrame([[
    pregnancies, glucose, blood_pressure, skin_thickness,
    insulin, bmi, dpf, age, age_glucose
]], columns=[
    "Pregnancies", "Glucose", "BloodPressure", "SkinThickness",
    "Insulin", "BMI", "DiabetesPedigreeFunction", "Age", "Age_Glucose"
])

# -----------------------------
# PREDICTION
# -----------------------------
if st.button("Predict Diabetes"):
    prediction = model.predict(input_data)[0]
    probability = model.predict_proba(input_data)[0][1]

    if prediction == 1:
        st.error(f"Prediction: Diabetic (Probability: {probability:.2f})")
    else:
        st.success(f"Prediction: Non-Diabetic (Probability: {probability:.2f})")

# -----------------------------
# MODEL EVALUATION VISUALS
# -----------------------------
st.markdown("---")
st.header("Model Evaluation Visualizations")
