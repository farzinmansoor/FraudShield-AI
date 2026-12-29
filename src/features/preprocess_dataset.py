
import pandas as pd
import numpy as np
import joblib

from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from src.config import (
    PROCESSED_DATA_DIR,
    ARTIFACTS_DIR,
    TARGET_COLUMN
)


# 1. Load training, validation and testing datasets
train_df = pd.read_csv(
    PROCESSED_DATA_DIR / "train.csv"
)

val_df = pd.read_csv(
    PROCESSED_DATA_DIR / "validation.csv"
)

test_df = pd.read_csv(
    PROCESSED_DATA_DIR / "test.csv"
)

print("\nFraudShield AI - Data Preprocessing")
print("-" * 50)


# 2. Define numerical features
numerical_features = [
    "Transaction_Amount",
    "Account_Age",
    "Transaction_Frequency",
    "Previous_Fraud_Count",
    "Transaction_Hour",
    "Transaction_DayOfWeek"
]


# 3. Define categorical features
categorical_features = [
    "Transaction_Type",
    "Location_Category",
    "Device_Type"
]


# 4. Define binary features
binary_features = [
    "Is_Weekend",
    "Is_Night_Transaction",
    "Is_New_Account"
]


# 5. Combine all input features
input_features = (
    numerical_features
    + categorical_features
    + binary_features
)


# 6. Separate input features and target
X_train = train_df[input_features]
y_train = train_df[TARGET_COLUMN]

X_val = val_df[input_features]
y_val = val_df[TARGET_COLUMN]

X_test = test_df[input_features]
y_test = test_df[TARGET_COLUMN]


# 7. Display original feature shapes
print("\nBefore Preprocessing:")

print("X_train:", X_train.shape)
print("X_val:", X_val.shape)
print("X_test:", X_test.shape)


# 8. Create preprocessing transformer
preprocessor = ColumnTransformer(
    transformers=[
        (
            "numerical",
            StandardScaler(),
            numerical_features
        ),
        (
            "categorical",
            OneHotEncoder(
                handle_unknown="ignore",
                sparse_output=False
            ),
            categorical_features
        ),
        (
            "binary",
            "passthrough",
            binary_features
        )
    ],
    remainder="drop",
    verbose_feature_names_out=False
)


# 9. Fit preprocessing on training data only
X_train_processed = preprocessor.fit_transform(
    X_train
)


# 10. Transform validation and testing data
X_val_processed = preprocessor.transform(
    X_val
)

X_test_processed = preprocessor.transform(
    X_test
)


# 11. Get final feature names
feature_names = preprocessor.get_feature_names_out()

print("\nFinal Feature Names:")

for index, feature in enumerate(
    feature_names,
    start=1
):
    print(f"{index}. {feature}")


# 12. Convert processed arrays into DataFrames
X_train_processed = pd.DataFrame(
    X_train_processed,
    columns=feature_names
)

X_val_processed = pd.DataFrame(
    X_val_processed,
    columns=feature_names
)

X_test_processed = pd.DataFrame(
    X_test_processed,
    columns=feature_names
)


# 13. Display processed dataset shapes
print("\nAfter Preprocessing:")

print("X_train:", X_train_processed.shape)
print("X_val:", X_val_processed.shape)
print("X_test:", X_test_processed.shape)

print("\ny_train:", y_train.shape)
print("y_val:", y_val.shape)
print("y_test:", y_test.shape)


# 14. Validate processed datasets
for name, dataset in [
    ("Training", X_train_processed),
    ("Validation", X_val_processed),
    ("Testing", X_test_processed)
]:

    if not np.isfinite(dataset.to_numpy()).all():
        raise ValueError(
            f"Invalid values in {name} dataset"
        )

    print(f"\n{name} Data Validation: PASSED")


# 15. Verify numerical scaling
print("\nTraining Numerical Feature Means:")

print(
    X_train_processed[numerical_features]
    .mean()
    .round(4)
)

print("\nTraining Numerical Feature Standard Deviations:")

print(
    X_train_processed[numerical_features]
    .std(ddof=0)
    .round(4)
)


# 16. Save processed input datasets
X_train_processed.to_csv(
    PROCESSED_DATA_DIR / "X_train.csv",
    index=False
)

X_val_processed.to_csv(
    PROCESSED_DATA_DIR / "X_val.csv",
    index=False
)

X_test_processed.to_csv(
    PROCESSED_DATA_DIR / "X_test.csv",
    index=False
)


# 17. Save target datasets
y_train.to_csv(
    PROCESSED_DATA_DIR / "y_train.csv",
    index=False
)

y_val.to_csv(
    PROCESSED_DATA_DIR / "y_val.csv",
    index=False
)

y_test.to_csv(
    PROCESSED_DATA_DIR / "y_test.csv",
    index=False
)


# 18. Save the fitted preprocessor
ARTIFACTS_DIR.mkdir(
    parents=True,
    exist_ok=True
)

preprocessor_path = (
    ARTIFACTS_DIR / "preprocessor.joblib"
)

joblib.dump(
    preprocessor,
    preprocessor_path
)


# 19. Display completion message
print("\n" + "-" * 50)

print("Data preprocessing completed successfully!")

print("\nTotal Input Features:", len(input_features))

print("Total Processed Features:", len(feature_names))

print("\nPreprocessor saved at:")
print(preprocessor_path)

print("\nProcessed datasets saved at:")
print(PROCESSED_DATA_DIR)
