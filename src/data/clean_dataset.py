
import pandas as pd

from src.config import RAW_DATA_DIR, PROCESSED_DATA_DIR


# 1. Load the raw dataset
file_path = RAW_DATA_DIR / "financial_transactions.csv"

df = pd.read_csv(file_path)


# 2. Inspect the original dataset
print("\nOriginal Dataset Shape:", df.shape)

print("\nDataset Information:")
df.info()

print("\nMissing Values:")
print(df.isnull().sum())

print("\nDuplicate Records:", df.duplicated().sum())


# 3. Remove duplicate records
df = df.drop_duplicates().copy()


# 4. Clean categorical columns
categorical_columns = [
    "Transaction_Type",
    "Location_Category",
    "Device_Type"
]

for column in categorical_columns:
    df[column] = df[column].str.strip().str.title()


# Correct ATM capitalization
df["Device_Type"] = df["Device_Type"].replace({
    "Atm": "ATM"
})


# 5. Convert transaction time into datetime
df["Transaction_Time"] = pd.to_datetime(
    df["Transaction_Time"],
    errors="coerce"
)


# 6. Check for missing or invalid values
if df.isnull().any().any():
    raise ValueError(
        "Missing or invalid values detected."
    )


# 7. Inspect categorical values
print("\nCategorical Values:")

for column in categorical_columns:
    print(f"\n{column}:")
    print(df[column].value_counts())


# 8. Inspect the cleaned dataset
print("\nCleaned Dataset Shape:", df.shape)

print("\nUpdated Data Types:")
print(df.dtypes)

print("\nRemaining Missing Values:")
print(df.isnull().sum().sum())

print("\nRemaining Duplicate Records:")
print(df.duplicated().sum())


# 9. Save the cleaned dataset
PROCESSED_DATA_DIR.mkdir(parents=True, exist_ok=True)

output_path = PROCESSED_DATA_DIR / "cleaned_transactions.csv"

df.to_csv(output_path, index=False)


# 10. Display completion message
print("\nData cleaning completed successfully!")

print("\nCleaned dataset saved at:")
print(output_path)
