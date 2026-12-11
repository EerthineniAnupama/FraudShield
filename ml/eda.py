
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

df = pd.read_csv("data/raw/paysim.csv")

# 1. Basic dataset information
print("Dataset shape:", df.shape)
print("\nDataset information:")
print(df.info())

# 2. Fraud distribution
print("\nFraud distribution:")
print(df["isFraud"].value_counts())

print("\nFraud percentage:")
print(df["isFraud"].value_counts(normalize=True) * 100)

# 3. Fraud by transaction type
print("\nFraud by transaction type:")
print(pd.crosstab(df["type"], df["isFraud"]))

# 4. Average transaction amount
print("\nAverage transaction amount:")
print(df.groupby("isFraud")["amount"].mean())

# 5. Fraud transactions by hour
print("\nFraud transactions by step:")
print(df[df["isFraud"] == 1].groupby("step").size().head(20))

# 6. Visualize fraud distribution
sns.countplot(data=df, x="isFraud")
plt.title("Fraud vs Legitimate Transactions")
plt.show()

# 7. Visualize fraud by transaction type
sns.countplot(data=df, x="type", hue="isFraud")
plt.title("Fraud by Transaction Type")
plt.xticks(rotation=45)
plt.tight_layout()
plt.show()

# 8. Amount distribution
sns.boxplot(data=df, x="isFraud", y="amount")
plt.title("Transaction Amount by Fraud Label")
plt.yscale("log")
plt.show()
