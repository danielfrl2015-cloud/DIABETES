import streamlit as st
import pandas as pd
import joblib
import numpy as np

# Load the trained model and preprocessor
try:
    model = joblib.load("modelo_diabetes.joblib")
    preprocessor = joblib.load("Artefactos/preprocessor.joblib")
except FileNotFoundError:
    st.error("Model or preprocessor file not found. Please ensure 'modelo_diabetes.joblib' and 'Artefactos/preprocessor.joblib' are in the correct directories.")
    st.stop()

st.title("Diabetes Prediction App")

st.write("""
This app predicts the likelihood of a patient having diabetes based on their health metrics.
Please enter the patient's information below:
""")

# Create input fields for the features
year = st.number_input("Year", min_value=2000, max_value=2025, value=2024)
gender = st.selectbox("Gender", ["Female", "Male", "Other"])
age = st.number_input("Age", min_value=0, max_value=110, value=30)
location = st.text_input("Location", value="Unknown")
race_african_american = st.selectbox("Race: African American", [0, 1])
race_asian = st.selectbox("Race: Asian", [0, 1])
race_caucasian = st.selectbox("Race: Caucasian", [0, 1])
race_hispanic = st.selectbox("Race: Hispanic", [0, 1])
race_other = st.selectbox("Race: Other", [0, 1])
hypertension = st.selectbox("Hypertension", [0, 1])
heart_disease = st.selectbox("Heart Disease", [0, 1])
smoking_history = st.selectbox("Smoking History", ["never", "former", "current", "ever", "not current", "No Info"])
bmi = st.number_input("BMI", min_value=10.0, max_value=70.0, value=25.0)
hba1c_level = st.number_input("HbA1c Level", min_value=3.0, max_value=20.0, value=5.0)
blood_glucose_level = st.number_input("Blood Glucose Level", min_value=40.0, max_value=500.0, value=100.0)

if st.button("Predict Diabetes"):
    # Create a DataFrame from the input data
    input_data = {
        "year": [year],
        "gender": [gender],
        "age": [age],
        "location": [location],
        "race:AfricanAmerican": [race_african_american],
        "race:Asian": [race_asian],
        "race:Caucasian": [race_caucasian],
        "race:Hispanic": [race_hispanic],
        "race:Other": [race_other],
        "hypertension": [hypertension],
        "heart_disease": [heart_disease],
        "smoking_history": [smoking_history],
        "bmi": [bmi],
        "hbA1c_level": [hba1c_level],
        "blood_glucose_level": [blood_glucose_level],
    }
    input_df = pd.DataFrame(input_data)

    # Preprocess the input data
    try:
        input_transformed = preprocessor.transform(input_df)
    except Exception as e:
        st.error(f"Error during preprocessing: {e}")
        st.stop()

    # Make prediction
    prediction = model.predict(input_transformed)
    probability = model.predict_proba(input_transformed)[:, 1] if hasattr(model, "predict_proba") else None

    st.subheader("Prediction Results:")
    if prediction[0] == 1:
        st.write("The model predicts that the patient is likely to have diabetes.")
    else:
        st.write("The model predicts that the patient is unlikely to have diabetes.")

    if probability is not None:
        st.write(f"Probability of Diabetes: {probability[0]:.4f}")
