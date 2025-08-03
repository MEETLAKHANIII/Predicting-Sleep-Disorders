import streamlit as st
import pandas as pd
import numpy as np
import joblib

# Load your trained model (you need to have this saved as 'rf_model.pkl')
rf_model, trained_columns = joblib.load(r"D:\INTERNSHIP\Predicting Sleep Disorders\Predicting_Sleep_Disorders\rf_model.pkl")

st.set_page_config(page_title="Sleep Disorder Predictor", layout="centered")
st.title("😴 Sleep Disorder Prediction App")

st.markdown("""
This app predicts whether a person has:
- **No Sleep Disorder**
- **Insomnia**
- **Sleep Apnea**

Fill in the details below and click Predict.
""")

# Input fields
gender = st.selectbox("Gender", ["Male", "Female"])
age = st.slider("Age", 18, 100, 30)
occupation = st.selectbox("Occupation", ["Nurse", "Doctor", "Engineer", "Lawyer", "Teacher", "Accountant", "Salesperson", "Manager", "Scientist", "Software Engineer"])
sleep_duration = st.slider("Sleep Duration (hours)", 0.0, 12.0, 6.5, step=0.5)
quality_of_sleep = st.slider("Quality of Sleep (1-10)", 1, 10, 5)
physical_activity = st.slider("Physical Activity Level (1-10)", 0, 10, 3)
stress_level = st.slider("Stress Level (1-10)", 1, 10, 5)
bmi_category = st.selectbox("BMI Category", ["Underweight", "Normal", "Overweight", "Obesity"])
systolic_bp = st.slider("Systolic BP", 90, 180, 120)
diastolic_bp = st.slider("Diastolic BP", 60, 120, 80)
heart_rate = st.slider("Heart Rate (bpm)", 50, 120, 75)
daily_steps = st.slider("Daily Steps", 1000, 20000, 5000)

# Encode inputs
input_dict = {
    'Age': age,
    'Sleep Duration': sleep_duration,
    'Quality of Sleep': quality_of_sleep,
    'Physical Activity Level': physical_activity,
    'Stress Level': stress_level,
    'Systolic_BP': systolic_bp,
    'Diastolic_BP': diastolic_bp,
    'Heart Rate': heart_rate,
    'Daily Steps': daily_steps,
    'Gender_Male': 1 if gender == 'Male' else 0,
    'Occupation_' + occupation: 1,
    'BMI Category_' + bmi_category: 1
}

# Create a full input vector based on training data structure
all_features = ['Age', 'Sleep Duration', 'Quality of Sleep', 'Physical Activity Level', 'Stress Level',
                'Systolic_BP', 'Diastolic_BP', 'Heart Rate', 'Daily Steps',
                'Gender_Male',
                'Occupation_Accountant', 'Occupation_Doctor', 'Occupation_Engineer', 'Occupation_Lawyer',
                'Occupation_Manager', 'Occupation_Nurse', 'Occupation_Salesperson', 'Occupation_Scientist',
                'Occupation_Software Engineer', 'Occupation_Teacher',
                'BMI Category_Normal', 'BMI Category_Obesity', 'BMI Category_Overweight', 'BMI Category_Underweight']

# Fill missing features with 0
input_data = []
for feature in all_features:
    input_data.append(input_dict.get(feature, 0))

input_df = pd.DataFrame([input_data], columns=all_features)
input_df = input_df.reindex(columns=trained_columns, fill_value=0)


# Prediction
if st.button("Predict"):
    prediction = rf_model.predict(input_df)[0]
    result_map = {0: "No Sleep Disorder", 1: "Insomnia", 2: "Sleep Apnea"}
    st.success(f"Predicted Sleep Disorder: {result_map[prediction]}")
    
   
