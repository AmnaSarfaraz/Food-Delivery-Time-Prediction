import streamlit as st
import pandas as pd
import joblib
import numpy as np

model = __import__('tensorflow').keras.models.load_model('model.keras')
scaler = joblib.load('scaler.pkl')

st.title("Food Delivery Time Prediction")

distance = st.number_input("Distance (km)", min_value=0.1)
weather = st.selectbox("Weather", ["Clear", "Rainy", "Cloudy", "Foggy", "Windy", "Snowy"])
traffic = st.selectbox("Traffic Level", ["Low", "Medium", "High"])
time = st.selectbox("Time of Day", ["Morning", "Afternoon", "Evening", "Night"])
vehicle = st.selectbox("Vehicle Type", ["Bike", "Car", "Scooter"])
preparation = st.number_input("Preparation Time (min)", min_value=1)
experience = st.number_input("Courier Experience (years)", min_value=0)

if st.button("Predict"):
    data = pd.DataFrame([{
        "Distance_km": distance,
        "Preparation_Time_min": preparation,
        "Courier_Experience_yrs": experience,
        "Weather": weather,
        "Traffic_Level": traffic,
        "Time_of_Day": time,
        "Vehicle_Type": vehicle
    }])

    data = pd.get_dummies(data)
    data = data.reindex(columns=scaler.feature_names_in_, fill_value=0)
    prediction = model.predict(scaler.transform(data), verbose=0)[0][0]

    st.success(f"Predicted Delivery Time: {prediction:.2f} minutes")