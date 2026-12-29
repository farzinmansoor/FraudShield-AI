
import pandas as pd

from sklearn.model_selection import train_test_split

from src.config import (
    PROCESSED_DATA_DIR,
    RANDOM_STATE,
    TARGET_COLUMN
)


# 1. Load the engineered dataset
file_path = PROCESSED_DATA_DIR / "engineered_transactions.csv"

df = pd.read_csv(file_path)

print("\nOriginal Dataset Shape:", df.shape)


# 2. Split into training and temporary datasets
# Training = 70%, Temporary = 30%
train_df, temp_df = train_test_split(
    df,
    test_size=0.30,
    random_state=RANDOM_STATE,
    stratify=df[TARGET_COLUMN]
)


# 3. Split temporary dataset into validation and testing
# Validation = 15%, Testing = 15%
val_df, test_df = train_test_split(
    temp_df,
    test_size=0.50,
    random_state=RANDOM_STATE,
    stratify=temp_df[TARGET_COLUMN]
)


# 4. Reset dataset indexes
train_df = train_df.reset_index(drop=True)
val_df = val_df.reset_index(drop=True)
test_df = test_df.reset_index(drop=True)


# 5. Verify that datasets do not overlap
train_ids = set(train_df["Transaction_ID"])
val_ids = set(val_df["Transaction_ID"])
test_ids = set(test_df["Transaction_ID"])

assert train_ids.isdisjoint(val_ids)
assert train_ids.isdisjoint(test_ids)
assert val_ids.isdisjoint(test_ids)

assert len(train_df) + len(val_df) + len(test_df) == len(df)

print("\nDataset Overlap Check: PASSED")
print("Total Record Count Check: PASSED")


# 6. Display dataset shapes
print("\nDataset Shapes:")

print("Training Dataset:", train_df.shape)
print("Validation Dataset:", val_df.shape)
print("Testing Dataset:", test_df.shape)


# 7. Display class distributions
datasets = {
    "Training": train_df,
    "Validation": val_df,
    "Testing": test_df
}

for name, dataset in datasets.items():

    print(f"\n{name} Dataset - Fraud Distribution:")
    print(dataset[TARGET_COLUMN].value_counts().sort_index())

    print(f"\n{name} Dataset - Fraud Percentage:")
    print(
        dataset[TARGET_COLUMN]
        .value_counts(normalize=True)
        .sort_index()
        .mul(100)
        .round(2)
    )


# 8. Save the three datasets
train_df.to_csv(
    PROCESSED_DATA_DIR / "train.csv",
    index=False
)

val_df.to_csv(
    PROCESSED_DATA_DIR / "validation.csv",
    index=False
)

test_df.to_csv(
    PROCESSED_DATA_DIR / "test.csv",
    index=False
)


# 9. Display completion message
print("\nDataset splitting completed successfully!")

print("\nSaved Files:")
print(PROCESSED_DATA_DIR / "train.csv")
print(PROCESSED_DATA_DIR / "validation.csv")
print(PROCESSED_DATA_DIR / "test.csv")
