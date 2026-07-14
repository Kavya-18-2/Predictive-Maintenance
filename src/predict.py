import pandas as pd
import joblib

# Load saved files
model = joblib.load("models/model.pkl")
scaler = joblib.load("models/scaler.pkl")

# Example machine data
sample = pd.DataFrame({
    "Type": [1],                     # 0=L, 1=M, 2=H
    "Air temperature [K]": [300.1],
    "Process temperature [K]": [310.5],
    "Rotational speed [rpm]": [1500],
    "Torque [Nm]": [40.0],
    "Tool wear [min]": [10]
})

# Scale data
sample_scaled = scaler.transform(sample)

# Prediction
prediction = model.predict(sample_scaled)

# Output
print("=" * 40)

if prediction[0] == 0:
    print("Machine Status : HEALTHY")
else:
    print("Machine Status : FAILURE LIKELY")

print("=" * 40)