import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import os

# Create images folder if it doesn't exist
os.makedirs("images", exist_ok=True)

# Load dataset
df = pd.read_csv("data/predictive_maintenance.csv")

# Encode Type column for correlation
df["Type"] = df["Type"].map({"L": 0, "M": 1, "H": 2})

# -----------------------------
# 1. Machine Failure Count
# -----------------------------
plt.figure(figsize=(6, 4))
sns.countplot(x="Machine failure", data=df)
plt.title("Machine Failure Count")
plt.xlabel("Machine Failure")
plt.ylabel("Count")
plt.tight_layout()
plt.savefig("images/failure_count.png")
plt.close()

# -----------------------------
# 2. Correlation Heatmap
# -----------------------------
plt.figure(figsize=(10, 8))
sns.heatmap(df.corr(numeric_only=True), annot=True, cmap="coolwarm")
plt.title("Correlation Heatmap")
plt.tight_layout()
plt.savefig("images/correlation_heatmap.png")
plt.close()

# -----------------------------
# 3. Torque Distribution
# -----------------------------
plt.figure(figsize=(6, 4))
sns.histplot(df["Torque [Nm]"], bins=20, kde=True)
plt.title("Torque Distribution")
plt.tight_layout()
plt.savefig("images/torque_distribution.png")
plt.close()

# -----------------------------
# 4. Tool Wear vs Machine Failure
# -----------------------------
plt.figure(figsize=(6, 4))
sns.boxplot(x="Machine failure", y="Tool wear [min]", data=df)
plt.title("Tool Wear vs Machine Failure")
plt.tight_layout()
plt.savefig("images/toolwear_boxplot.png")
plt.close()

print("All graphs generated successfully!")
print("Check the images folder.")