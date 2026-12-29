
import numpy as np
import pandas as pd

from src.config import RAW_DATA_DIR, RANDOM_STATE


# 1. Dataset configuration
NUM_TRANSACTIONS = 10000
rng = np.random.default_rng(RANDOM_STATE)


# 2. Generate unique transaction IDs
transaction_ids = [
    f"TXN{i:05d}"
    for i in range(1, NUM_TRANSACTIONS + 1)
]


# 3. Generate transaction amounts
transaction_amount = np.round(
    np.clip(
        rng.lognormal(
            mean=8.5,
            sigma=1.5,
            size=NUM_TRANSACTIONS
        ),
        100,
        500000
    ),
    2
)


# 4. Generate transaction types
transaction_type = rng.choice(
    ["Payment", "Transfer", "Withdrawal"],
    size=NUM_TRANSACTIONS,
    p=[0.50, 0.35, 0.15]
)


# 5. Generate transaction date and time
start_date = pd.Timestamp("2026-01-01")

random_seconds = rng.integers(
    0,
    365 * 24 * 60 * 60,
    size=NUM_TRANSACTIONS
)

transaction_time = start_date + pd.to_timedelta(
    random_seconds,
    unit="s"
)

transaction_hour = transaction_time.hour.to_numpy()


# 6. Generate account age in days
account_age = rng.integers(
    1,
    3651,
    size=NUM_TRANSACTIONS
)


# 7. Generate transaction frequency
# Number of transactions in the previous 24 hours
transaction_frequency = np.clip(
    rng.negative_binomial(
        n=3,
        p=0.40,
        size=NUM_TRANSACTIONS
    ),
    0,
    50
)


# 8. Generate location categories
location_category = rng.choice(
    ["Domestic", "International"],
    size=NUM_TRANSACTIONS,
    p=[0.90, 0.10]
)


# 9. Generate device types
device_type = rng.choice(
    ["Mobile", "Desktop", "ATM"],
    size=NUM_TRANSACTIONS,
    p=[0.65, 0.25, 0.10]
)


# 10. Generate previous fraud counts
previous_fraud_count = np.clip(
    rng.poisson(
        lam=0.20,
        size=NUM_TRANSACTIONS
    ),
    0,
    5
)


# 11. Calculate simulated fraud risk
risk_score = (
    -3.5
    + 0.65 * np.log1p(transaction_amount / 5000)
    + 0.80 * (transaction_type == "Transfer")
    + 0.70 * (transaction_hour < 5)
    + 1.00 * (account_age < 90)
    + 0.12 * transaction_frequency
    + 0.90 * (location_category == "International")
    + 0.25 * (device_type == "Desktop")
    + 0.80 * previous_fraud_count
    + rng.normal(0, 0.60, NUM_TRANSACTIONS)
)


# 12. Convert risk scores into probabilities
# Adjust baseline to target an average fraud probability of 8%
target_fraud_rate = 0.08

low, high = -20.0, 20.0

for _ in range(60):
    adjustment = (low + high) / 2

    probabilities = 1 / (
        1 + np.exp(-(risk_score + adjustment))
    )

    if probabilities.mean() > target_fraud_rate:
        high = adjustment
    else:
        low = adjustment

fraud_probability = 1 / (
    1 + np.exp(-(risk_score + (low + high) / 2))
)


# 13. Generate fraud labels probabilistically
is_fraud = rng.binomial(
    1,
    fraud_probability
)


# 14. Create the DataFrame
df = pd.DataFrame({
    "Transaction_ID": transaction_ids,
    "Transaction_Amount": transaction_amount,
    "Transaction_Type": transaction_type,
    "Transaction_Time": transaction_time,
    "Account_Age": account_age,
    "Transaction_Frequency": transaction_frequency,
    "Location_Category": location_category,
    "Device_Type": device_type,
    "Previous_Fraud_Count": previous_fraud_count,
    "Is_Fraud": is_fraud
})


# 15. Save the dataset
RAW_DATA_DIR.mkdir(parents=True, exist_ok=True)

file_path = RAW_DATA_DIR / "financial_transactions.csv"

df.to_csv(file_path, index=False)


# 16. Display dataset information
print("\nDataset generated successfully!")
print("-" * 50)

print("\nDataset Shape:", df.shape)

print("\nFirst 5 Records:")
print(df.head().to_string(index=False))

print("\nFraud Distribution:")
print(df["Is_Fraud"].value_counts())

print("\nFraud Percentage:")
print(
    df["Is_Fraud"]
    .value_counts(normalize=True)
    .mul(100)
    .round(2)
)

print("\nMissing Values:", df.isnull().sum().sum())
print("Duplicate Records:", df.duplicated().sum())

print("\nDataset saved at:")
print(file_path)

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
