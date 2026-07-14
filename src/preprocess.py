import pandas as pd
from sklearn.preprocessing import LabelEncoder

# Load dataset
df = pd.read_csv("data/predictive_maintenance.csv")

# Display first 5 rows
print("First 5 Rows:")
print(df.head())

# Dataset information
print("\nDataset Information:")
print(df.info())

# Check missing values
print("\nMissing Values:")
print(df.isnull().sum())

# Encode the 'Type' column
encoder = LabelEncoder()
df["Type"] = encoder.fit_transform(df["Type"])

print("\nEncoded 'Type' column successfully!")

# Save the cleaned dataset
df.to_csv("data/cleaned_predictive_maintenance.csv", index=False)

print("\nCleaned dataset saved successfully!")