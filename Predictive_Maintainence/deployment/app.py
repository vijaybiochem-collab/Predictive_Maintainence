import os
import streamlit as st
import pandas as pd
import joblib

st.title("Predictive_Maintainence Engine Condition Prediction")
st.write("Enter Prediction Maintainence details to predict if the engine need probable Maintainance.")

# Model Path
model_path = "Predictive_Maintainence/deployment/best_gradient_boosting_model_v1.joblib"

if not os.path.exists(model_path):
    st.warning("Model file not found. Please ensure the pipeline has run and committed the model v1 file.")
else:
    model = joblib.load(model_path)

    # User Inputs corresponding to the training dataset features
    engine_rpm = st.slider("engine RPM", min_value=60, max_value=2400, value=350)
    lub_oil_pressure = st.number_input("Lube Oil Pressure", min_value=0.00, max_value=8.00, value=0)
    fuel_pressure = st.number_input("Fuel Pressure", min_value=0.00, max_value=20.00, value= 2)
    coolant_pressure = st.number_input("Coolant Pressure", min_value=0.00, max_value=8.00, value=2)
    lub_oil_temp = st.number_input("Lubricant Oil Temperature", min_value=71.00, max_value=90.00, value=80 )
    coolant_temp = st.number_input("Coolant Temperature",  min_value=62.00, max_value=90.00, value=75 )


    # Categorical Inputs

    # Gather inputs into DataFrame
    input_data = pd.DataFrame({
        "engine_rpm": [engine_rpm],
        "lub_oil_pressure": [lub_oil_pressure],
        "fuel_pressure": [fuel_pressure],
        "coolant_pressure": [coolant_pressure],
        "lub_oil_temp": [lub_oil_temp],
        "coolant_temp": [coolant_temp],

    })

    if st.button("Predict Engine Condition"):
        prediction_proba = model.predict_proba(input_data)[0][1]
        classification_threshold = 0.45
        prediction = 1 if prediction_proba >= classification_threshold else 0

        st.subheader("Prediction Results")
        if prediction == 1:
            st.success(f"Likely require Maintainance: (Probability: {prediction_proba:.2%})")
        else:
            st.info(f"Not Likely require Maintainance: {prediction_proba:.2%})")
