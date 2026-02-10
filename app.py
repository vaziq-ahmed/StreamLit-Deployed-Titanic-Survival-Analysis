import streamlit as st
import numpy as np
import pickle
import os

# -------------------------------
# App Title
# -------------------------------
st.title("Titanic Survival Prediction")

# -------------------------------
# File paths
# -------------------------------
MODEL_PATH = "logistic_model.pkl"
SCALER_PATH = "scaler.pkl"

# -------------------------------
# Check if files exist
# -------------------------------
if not os.path.exists(MODEL_PATH) or not os.path.exists(SCALER_PATH):
    st.error("❌ Model or scaler file not found. Please train and save the model first.")
    st.stop()

# -------------------------------
# Load model and scaler
# -------------------------------
with open(MODEL_PATH, "rb") as f:
    model = pickle.load(f)

with open(SCALER_PATH, "rb") as f:
    scaler = pickle.load(f)

# -------------------------------
# User Inputs
# -------------------------------
pclass = st.selectbox("Passenger Class", [1, 2, 3])
sex = st.selectbox("Sex", ["Male", "Female"])
age = st.number_input("Age", min_value=1, max_value=100, value=25)
fare = st.number_input("Fare", min_value=0.0, value=30.0)

# Encode sex
sex = 1 if sex == "Female" else 0

# -------------------------------
# Prediction
# -------------------------------
if st.button("Predict Survival"):
    input_data = np.array([[pclass, sex, age, fare]])
    input_scaled = scaler.transform(input_data)
    prediction = model.predict(input_scaled)

    if prediction[0] == 1:
        st.success("✅ Passenger Survived")
    else:
        st.error("❌ Passenger Did Not Survive")
