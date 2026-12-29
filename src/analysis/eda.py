
import pandas as pd
import numpy as np

import matplotlib
matplotlib.use("Agg")

import matplotlib.pyplot as plt
import seaborn as sns

from src.config import (
    PROCESSED_DATA_DIR,
    FIGURES_DIR,
    TARGET_COLUMN
)


# 1. Load the training dataset
file_path = PROCESSED_DATA_DIR / "train.csv"

df = pd.read_csv(file_path)

FIGURES_DIR.mkdir(parents=True, exist_ok=True)

print("\nFraudShield AI - Exploratory Data Analysis")
print("-" * 50)

print("\nTraining Dataset Shape:", df.shape)


# 2. Configure visualization style
sns.set_theme(style="whitegrid")

plt.rcParams["figure.figsize"] = (10, 6)
plt.rcParams["figure.dpi"] = 120

colors = ["#2E86AB", "#E74C3C"]


# Function to save charts
def save_chart(filename):

    plt.tight_layout()

    plt.savefig(
        FIGURES_DIR / filename,
        dpi=300,
        bbox_inches="tight"
    )

    plt.close()

    print(f"Saved: {filename}")


# 3. Fraud class distribution
plt.figure()

counts = df[TARGET_COLUMN].value_counts().sort_index()

plt.bar(
    ["Legitimate", "Fraudulent"],
    counts.values,
    color=colors
)

for index, value in enumerate(counts.values):
    plt.text(
        index,
        value,
        str(value),
        ha="center",
        va="bottom"
    )

plt.title("Fraud Class Distribution")
plt.xlabel("Transaction Status")
plt.ylabel("Number of Transactions")

save_chart("01_fraud_distribution.png")


# 4. Transaction amount distribution
plt.figure()

sns.histplot(
    np.log1p(df["Transaction_Amount"]),
    bins=40,
    kde=True,
    color="#2E86AB"
)

plt.title("Transaction Amount Distribution")
plt.xlabel("Log Transformed Transaction Amount")
plt.ylabel("Frequency")

save_chart("02_amount_distribution.png")


# 5. Transaction amount by fraud status
plt.figure()

sns.boxplot(
    data=df,
    x=TARGET_COLUMN,
    y="Transaction_Amount",
    hue=TARGET_COLUMN,
    palette=colors,
    legend=False
)

plt.yscale("log")

plt.xticks(
    [0, 1],
    ["Legitimate", "Fraudulent"]
)

plt.title("Transaction Amount by Fraud Status")
plt.xlabel("Transaction Status")
plt.ylabel("Transaction Amount (INR, Log Scale)")

save_chart("03_amount_by_fraud.png")


# Function to calculate and plot fraud rates
def plot_fraud_rate(column, title, filename):

    fraud_rate = (
        df.groupby(column, observed=True)[TARGET_COLUMN]
        .mean()
        .mul(100)
    )

    plt.figure()

    fraud_rate.plot(
        kind="bar",
        color="#E74C3C"
    )

    plt.title(title)
    plt.xlabel(column.replace("_", " "))
    plt.ylabel("Fraud Rate (%)")
    plt.xticks(rotation=0)

    for index, value in enumerate(fraud_rate.values):
        plt.text(
            index,
            value,
            f"{value:.1f}%",
            ha="center",
            va="bottom"
        )

    plt.ylim(0, max(fraud_rate.max() * 1.2, 1))

    save_chart(filename)

    print(f"\nFraud Rate by {column}:")
    print(fraud_rate.round(2))


# 6. Fraud rate by transaction type
plot_fraud_rate(
    "Transaction_Type",
    "Fraud Rate by Transaction Type",
    "04_fraud_by_transaction_type.png"
)


# 7. Fraud rate by location
plot_fraud_rate(
    "Location_Category",
    "Fraud Rate by Location",
    "05_fraud_by_location.png"
)


# 8. Fraud rate by device
plot_fraud_rate(
    "Device_Type",
    "Fraud Rate by Device Type",
    "06_fraud_by_device.png"
)


# 9. Fraud rate by transaction hour
plt.figure()

hourly_fraud_rate = (
    df.groupby("Transaction_Hour")[TARGET_COLUMN]
    .mean()
    .mul(100)
)

plt.plot(
    hourly_fraud_rate.index,
    hourly_fraud_rate.values,
    marker="o",
    color="#E74C3C",
    linewidth=2
)

plt.title("Fraud Rate by Transaction Hour")
plt.xlabel("Hour of the Day")
plt.ylabel("Fraud Rate (%)")
plt.xticks(range(24))
plt.ylim(bottom=0)

save_chart("07_fraud_by_hour.png")


# 10. Fraud rate by account age
df["Account_Age_Group"] = pd.cut(
    df["Account_Age"],
    bins=[0, 89, 365, 1095, 1825, 3650],
    labels=[
        "Under 90 days",
        "90-365 days",
        "1-3 years",
        "3-5 years",
        "5-10 years"
    ]
)

plot_fraud_rate(
    "Account_Age_Group",
    "Fraud Rate by Account Age",
    "08_fraud_by_account_age.png"
)


# 11. Fraud rate by transaction frequency
df["Frequency_Group"] = pd.cut(
    df["Transaction_Frequency"],
    bins=[-1, 3, 7, 15, 50],
    labels=[
        "0-3",
        "4-7",
        "8-15",
        "16-50"
    ]
)

plot_fraud_rate(
    "Frequency_Group",
    "Fraud Rate by Transaction Frequency",
    "09_fraud_by_frequency.png"
)


# 12. Correlation heatmap
numerical_df = df.select_dtypes(
    include=np.number
)

correlation = numerical_df.corr()

plt.figure(figsize=(14, 10))

sns.heatmap(
    correlation,
    annot=True,
    fmt=".2f",
    cmap="coolwarm",
    center=0,
    linewidths=0.5
)

plt.title("Numerical Feature Correlation Heatmap")

save_chart("10_correlation_heatmap.png")


# 13. Statistical comparison
comparison_columns = [
    "Transaction_Amount",
    "Account_Age",
    "Transaction_Frequency",
    "Previous_Fraud_Count",
    "Is_Weekend",
    "Is_Night_Transaction",
    "Is_New_Account"
]

comparison = (
    df.groupby(TARGET_COLUMN)[comparison_columns]
    .mean()
    .T
)

comparison.columns = [
    "Legitimate",
    "Fraudulent"
]

print("\nLegitimate vs Fraudulent Transactions:")
print(comparison.round(2))


# 14. Correlation with target variable
print("\nFeature Correlation with Fraud:")

print(
    correlation[TARGET_COLUMN]
    .drop(TARGET_COLUMN)
    .sort_values(ascending=False)
    .round(4)
)


# 15. Completion message
print("\n" + "-" * 50)

print("Exploratory Data Analysis completed successfully!")

print("\nTotal visualizations generated: 10")

print("\nVisualizations saved at:")
print(FIGURES_DIR)
