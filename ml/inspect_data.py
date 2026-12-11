
import pandas as pd

# Load PaySim dataset
df = pd.read_csv("data/raw/paysim.csv")

# Display first five rows
print("\nFIRST FIVE ROWS")
print(df.head())

# Dataset dimensions
print("\nDATASET SHAPE")
print(df.shape)

# Column information
print("\nDATASET INFORMATION")
print(df.info())

# Missing values
print("\nMISSING VALUES")
print(df.isnull().sum())

# Fraud distribution
print("\nFRAUD DISTRIBUTION")
print(df["isFraud"].value_counts())

# Fraud percentages
print("\nFRAUD PERCENTAGES")
print(df["isFraud"].value_counts(normalize=True) * 100)

# Transaction types
print("\nTRANSACTION TYPES")
print(df["type"].value_counts())

# Unique sender and receiver accounts
print("\nUNIQUE ACCOUNTS")
print("Senders:", df["nameOrig"].nunique())
print("Receivers:", df["nameDest"].nunique())
