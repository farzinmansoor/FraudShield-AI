
import pandas as pd

from src.config import PROCESSED_DATA_DIR


# 1. Load the cleaned dataset
file_path = PROCESSED_DATA_DIR / "cleaned_transactions.csv"

df = pd.read_csv(file_path)

print("\nOriginal Dataset Shape:", df.shape)


# 2. Convert transaction time into datetime
df["Transaction_Time"] = pd.to_datetime(
    df["Transaction_Time"]
)


# 3. Extract transaction hour
df["Transaction_Hour"] = df["Transaction_Time"].dt.hour


# 4. Extract day of the week
# Monday = 0, Sunday = 6
df["Transaction_DayOfWeek"] = (
    df["Transaction_Time"].dt.day_of_week
)


# 5. Identify weekend transactions
df["Is_Weekend"] = (
    df["Transaction_DayOfWeek"] >= 5
).astype(int)


# 6. Identify night transactions
# Midnight to 4:59 AM
df["Is_Night_Transaction"] = (
    df["Transaction_Hour"] < 5
).astype(int)


# 7. Identify newly opened accounts
df["Is_New_Account"] = (
    df["Account_Age"] < 90
).astype(int)


# 8. Display newly created features
new_features = [
    "Transaction_Hour",
    "Transaction_DayOfWeek",
    "Is_Weekend",
    "Is_Night_Transaction",
    "Is_New_Account"
]

print("\nNewly Created Features:")
print(df[new_features].head(10).to_string(index=False))


# 9. Inspect feature distributions
for column in new_features:
    print(f"\n{column}:")
    print(df[column].value_counts().sort_index())


# 10. Validate the engineered dataset
print("\nUpdated Dataset Shape:", df.shape)

print("\nMissing Values:", df.isnull().sum().sum())

print("Duplicate Records:", df.duplicated().sum())


# 11. Save the engineered dataset
output_path = PROCESSED_DATA_DIR / "engineered_transactions.csv"

df.to_csv(output_path, index=False)

print("\nFeature engineering completed successfully!")

print("\nDataset saved at:")
print(output_path)
