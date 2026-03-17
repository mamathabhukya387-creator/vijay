import streamlit as st
import numpy as np
import joblib

# Load model and imputer
model = joblib.load("model.pkl")
imputer = joblib.load("imputer.pkl")

st.title("💧 Water Quality Prediction App")

st.write("Enter water parameters to check if it is safe for drinking.")

# Input fields
ph = st.number_input("pH value", 0.0, 14.0, 7.0)
Hardness = st.number_input("Hardness", 0.0)
Solids = st.number_input("Solids", 0.0)
Chloramines = st.number_input("Chloramines", 0.0)
Sulfate = st.number_input("Sulfate", 0.0)
Conductivity = st.number_input("Conductivity", 0.0)
Organic_carbon = st.number_input("Organic Carbon", 0.0)
Trihalomethanes = st.number_input("Trihalomethanes", 0.0)
Turbidity = st.number_input("Turbidity", 0.0)

# Prediction
if st.button("Predict"):
    features = np.array([[ph, Hardness, Solids, Chloramines, Sulfate,
                          Conductivity, Organic_carbon, Trihalomethanes, Turbidity]])

    features = imputer.transform(features)
    prediction = model.predict(features)

    if prediction[0] == 1:
        st.success("✅ Water is Safe to Drink")
    else:
        st.error("❌ Water is NOT Safe to Drink")