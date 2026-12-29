
import pandas as pd

from src.config import (
    RAW_DATA_DIR,
    MIN_DATASET_SIZE,
    TARGET_COLUMN
)


# 1. Load the dataset
file_path = RAW_DATA_DIR / "financial_transactions.csv"

df = pd.read_csv(file_path)


# 2. Expected columns
expected_columns = [
    "Transaction_ID",
    "Transaction_Amount",
    "Transaction_Type",
    "Transaction_Time",
    "Account_Age",
    "Transaction_Frequency",
    "Location_Category",
    "Device_Type",
    "Previous_Fraud_Count",
    "Is_Fraud"
]


# 3. Validate dataset
checks = {
    "Minimum dataset size":
        len(df) >= MIN_DATASET_SIZE,

    "Expected columns":
        list(df.columns) == expected_columns,

    "Unique transaction IDs":
        df["Transaction_ID"].is_unique,

    "No missing values":
        df.isnull().sum().sum() == 0,

    "No duplicate records":
        df.duplicated().sum() == 0,

    "Valid transaction amounts":
        df["Transaction_Amount"].between(100, 500000).all(),

    "Valid transaction types":
        df["Transaction_Type"].isin(
            ["Payment", "Transfer", "Withdrawal"]
        ).all(),

    "Valid transaction timestamps":
        pd.to_datetime(
            df["Transaction_Time"],
            errors="coerce"
        ).notna().all(),

    "Valid account age":
        df["Account_Age"].between(1, 3650).all(),

    "Valid transaction frequency":
        df["Transaction_Frequency"].between(0, 50).all(),

    "Valid location categories":
        df["Location_Category"].isin(
            ["Domestic", "International"]
        ).all(),

    "Valid device types":
        df["Device_Type"].isin(
            ["Mobile", "Desktop", "ATM"]
        ).all(),

    "Valid previous fraud count":
        df["Previous_Fraud_Count"].between(0, 5).all(),

    "Valid target labels":
        set(df[TARGET_COLUMN].unique()) == {0, 1}
}


# 4. Display validation results
print("\nFraudShield AI - Dataset Validation")
print("-" * 50)

for check, result in checks.items():
    status = "PASSED" if result else "FAILED"
    print(f"{check}: {status}")


# 5. Display dataset information
print("\nDataset Shape:", df.shape)

print("\nData Types:")
print(df.dtypes)

print("\nNumerical Summary:")
print(df.describe().round(2))

print("\nFraud Distribution:")
print(df[TARGET_COLUMN].value_counts())


# 6. Final validation status
print("\n" + "-" * 50)

if all(checks.values()):
    print("All dataset validation checks passed!")
else:
    print("Dataset validation failed. Review the errors.")
    raise SystemExit(1)
