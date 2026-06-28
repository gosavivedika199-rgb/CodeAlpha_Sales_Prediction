import os
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    r2_score
)

# ------------------------------------
# Create Images Folder
# ------------------------------------
os.makedirs("images", exist_ok=True)

plt.style.use("ggplot")

# ------------------------------------
# Load Dataset
# ------------------------------------
df = pd.read_csv("Advertising.csv")

print("First 5 Records:\n")
print(df.head())

print("\nDataset Information:")
print(df.info())

print("\nMissing Values:")
print(df.isnull().sum())

# ------------------------------------
# Data Cleaning
# ------------------------------------
df = df.dropna()

print("\nDataset Shape:", df.shape)

# ------------------------------------
# Exploratory Data Analysis
# ------------------------------------
print("\nStatistical Summary:")
print(df.describe())

# ------------------------------------
# Graph 1
# ------------------------------------
plt.figure(figsize=(8,6))

plt.scatter(df["TV"], df["Sales"])

plt.title("TV Advertising vs Sales")
plt.xlabel("TV Advertising Budget")
plt.ylabel("Sales")

plt.tight_layout()
plt.savefig("images/tv_vs_sales.png")
plt.show()

# ------------------------------------
# Graph 2
# ------------------------------------
plt.figure(figsize=(8,6))

sns.heatmap(df.corr(), annot=True, cmap="coolwarm")

plt.title("Correlation Heatmap")

plt.tight_layout()
plt.savefig("images/correlation_heatmap.png")
plt.show()

# ------------------------------------
# Graph 3
# ------------------------------------
plt.figure(figsize=(8,6))

sns.pairplot(df)

plt.savefig("images/pairplot.png")
plt.show()

# ------------------------------------
# Prepare Data
# ------------------------------------
X = df[["TV", "Radio", "Newspaper"]]
y = df["Sales"]

# ------------------------------------
# Train Test Split
# ------------------------------------
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42
)

# ------------------------------------
# Train Model
# ------------------------------------
model = LinearRegression()

model.fit(X_train, y_train)

# ------------------------------------
# Prediction
# ------------------------------------
prediction = model.predict(X_test)

# ------------------------------------
# Evaluation
# ------------------------------------
print("\nModel Evaluation")

print("MAE :", mean_absolute_error(y_test, prediction))

print("MSE :", mean_squared_error(y_test, prediction))

print("RMSE :", np.sqrt(mean_squared_error(y_test, prediction)))

print("R2 Score :", r2_score(y_test, prediction))

# ------------------------------------
# Actual vs Predicted Graph
# ------------------------------------
plt.figure(figsize=(8,6))

plt.scatter(y_test, prediction)

plt.xlabel("Actual Sales")

plt.ylabel("Predicted Sales")

plt.title("Actual vs Predicted Sales")

plt.tight_layout()

plt.savefig("images/actual_vs_predicted.png")

plt.show()

# ------------------------------------
# Final Insights
# ------------------------------------
print("\n========== PROJECT INSIGHTS ==========")

print(f"Total Records : {len(df)}")

print(f"Average Sales : {df['Sales'].mean():.2f}")

print(f"Highest Sales : {df['Sales'].max()}")

print(f"Lowest Sales : {df['Sales'].min()}")

print(f"Model Accuracy (R² Score): {r2_score(y_test, prediction):.2f}")

p