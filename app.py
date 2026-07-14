import streamlit as st
import pandas as pd
import joblib

# Load model and scaler
model = joblib.load("models/model.pkl")
scaler = joblib.load("models/scaler.pkl")

st.set_page_config(page_title="Predictive Maintenance", page_icon="🔧")

st.title("🔧 Predictive Maintenance for Industrial Equipment")

st.write("Enter the machine sensor values below to predict whether the machine is likely to fail.")

# Input fields
machine_type = st.selectbox("Machine Type", ["L", "M", "H"])

type_mapping = {
    "L": 0,
    "M": 1,
    "H": 2
}

air_temp = st.number_input("Air Temperature (K)", value=300.0)
process_temp = st.number_input("Process Temperature (K)", value=310.0)
rot_speed = st.number_input("Rotational Speed (rpm)", value=1500)
torque = st.number_input("Torque (Nm)", value=40.0)
tool_wear = st.number_input("Tool Wear (min)", value=10)

if st.button("Predict"):

    sample = pd.DataFrame({
        "Type": [type_mapping[machine_type]],
        "Air temperature [K]": [air_temp],
        "Process temperature [K]": [process_temp],
        "Rotational speed [rpm]": [rot_speed],
        "Torque [Nm]": [torque],
        "Tool wear [min]": [tool_wear]
    })

    sample_scaled = scaler.transform(sample)

    prediction = model.predict(sample_scaled)

    if prediction[0] == 0:
        st.success("✅ Machine is Healthy")
    else:
        st.error("⚠️ Machine Failure Likely")