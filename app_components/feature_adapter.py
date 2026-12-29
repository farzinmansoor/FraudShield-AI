
from collections.abc import Mapping
from pathlib import Path
from datetime import datetime

import numpy as np
import pandas as pd


# ============================================================
# 1. Project Configuration
# ============================================================

BASE_DIR = Path(__file__).resolve().parents[1]


# ============================================================
# 2. Required Transaction Input Fields
# ============================================================

REQUIRED_INPUT_FIELDS = [
    "Transaction_Amount",
    "Transaction_Type",
    "Transaction_Time",
    "Account_Age",
    "Transaction_Frequency",
    "Location_Category",
    "Device_Type",
    "Previous_Fraud_Count",
]


# ============================================================
# 3. Frozen Model Input Feature Order
# ============================================================

MODEL_INPUT_FEATURES = [
    "Transaction_Amount",
    "Account_Age",
    "Transaction_Frequency",
    "Previous_Fraud_Count",
    "Transaction_Hour",
    "Transaction_DayOfWeek",
    "Transaction_Type",
    "Location_Category",
    "Device_Type",
    "Is_Weekend",
    "Is_Night_Transaction",
    "Is_New_Account",
]


# ============================================================
# 4. Valid Categorical Values
# ============================================================

VALID_TRANSACTION_TYPES = [
    "Payment",
    "Transfer",
    "Withdrawal",
]

VALID_LOCATION_CATEGORIES = [
    "Domestic",
    "International",
]

VALID_DEVICE_TYPES = [
    "Mobile",
    "Desktop",
    "ATM",
]


# ============================================================
# 5. Numerical Input Validation
# ============================================================

def validate_numeric(
    value,
    field_name,
    minimum=0,
    integer=False,
):
    """Validate a numerical transaction input."""

    if isinstance(value, (bool, np.bool_)):
        raise ValueError(
            f"{field_name} must be numerical."
        )

    try:
        number = float(value)

    except (TypeError, ValueError, OverflowError):
        raise ValueError(
            f"{field_name} must be numerical."
        ) from None

    if not np.isfinite(number):
        raise ValueError(
            f"{field_name} must be finite."
        )

    if number < minimum:
        raise ValueError(
            f"{field_name} must be at least {minimum}."
        )

    if integer:
        if not number.is_integer():
            raise ValueError(
                f"{field_name} must be a whole number."
            )

        if number > 2**53 - 1:
            raise ValueError(
                f"{field_name} is too large."
            )

        return int(number)

    return number


# ============================================================
# 6. Categorical Input Validation
# ============================================================

def validate_category(
    value,
    field_name,
    allowed_values,
):
    """Validate a categorical transaction input."""

    if not isinstance(value, str):
        raise ValueError(
            f"{field_name} must be a string."
        )

    value = value.strip()

    if value not in allowed_values:
        raise ValueError(
            f"Invalid {field_name}: {value}. "
            f"Allowed values: {allowed_values}"
        )

    return value


# ============================================================
# 7. Transaction Timestamp Validation
# ============================================================

def validate_timestamp(value):
    """Convert a local transaction timestamp to datetime."""

    if not isinstance(
        value,
        (str, datetime, pd.Timestamp, np.datetime64),
    ):
        raise ValueError(
            "Transaction_Time must be a valid datetime."
        )

    try:
        timestamp = pd.Timestamp(value)

    except (TypeError, ValueError, OverflowError):
        raise ValueError(
            "Invalid Transaction_Time."
        ) from None

    if pd.isna(timestamp):
        raise ValueError(
            "Transaction_Time cannot be missing."
        )

    if timestamp.tzinfo is not None:
        raise ValueError(
            "Transaction_Time must use local time "
            "without a timezone offset."
        )

    return timestamp


# ============================================================
# 8. Validate a Single Transaction
# ============================================================

def validate_transaction(transaction):
    """Validate and normalize a single raw transaction."""

    if not isinstance(transaction, Mapping):
        raise ValueError(
            "Transaction must be a dictionary."
        )

    missing_fields = [
        field
        for field in REQUIRED_INPUT_FIELDS
        if field not in transaction
    ]

    if missing_fields:
        raise ValueError(
            f"Missing required fields: {missing_fields}"
        )

    amount = validate_numeric(
        transaction["Transaction_Amount"],
        "Transaction_Amount",
        minimum=0,
    )

    if amount <= 0:
        raise ValueError(
            "Transaction_Amount must be greater than zero."
        )

    validated = {
        "Transaction_Amount": amount,

        "Account_Age": validate_numeric(
            transaction["Account_Age"],
            "Account_Age",
            minimum=1,
            integer=True,
        ),

        "Transaction_Frequency": validate_numeric(
            transaction["Transaction_Frequency"],
            "Transaction_Frequency",
            minimum=0,
            integer=True,
        ),

        "Previous_Fraud_Count": validate_numeric(
            transaction["Previous_Fraud_Count"],
            "Previous_Fraud_Count",
            minimum=0,
            integer=True,
        ),

        "Transaction_Type": validate_category(
            transaction["Transaction_Type"],
            "Transaction_Type",
            VALID_TRANSACTION_TYPES,
        ),

        "Location_Category": validate_category(
            transaction["Location_Category"],
            "Location_Category",
            VALID_LOCATION_CATEGORIES,
        ),

        "Device_Type": validate_category(
            transaction["Device_Type"],
            "Device_Type",
            VALID_DEVICE_TYPES,
        ),

        "Transaction_Time": validate_timestamp(
            transaction["Transaction_Time"]
        ),
    }

    return validated


# ============================================================
# 9. Single Transaction Feature Engineering
# ============================================================

def engineer_transaction(transaction):
    """
    Convert a raw transaction into the 12 features
    required by the frozen FraudShield AI model.
    """

    validated = validate_transaction(transaction)

    timestamp = validated["Transaction_Time"]

    transaction_hour = timestamp.hour
    transaction_day = timestamp.day_of_week

    engineered = {
        "Transaction_Amount":
            validated["Transaction_Amount"],

        "Account_Age":
            validated["Account_Age"],

        "Transaction_Frequency":
            validated["Transaction_Frequency"],

        "Previous_Fraud_Count":
            validated["Previous_Fraud_Count"],

        "Transaction_Hour":
            transaction_hour,

        "Transaction_DayOfWeek":
            transaction_day,

        "Transaction_Type":
            validated["Transaction_Type"],

        "Location_Category":
            validated["Location_Category"],

        "Device_Type":
            validated["Device_Type"],

        # Saturday and Sunday
        "Is_Weekend":
            int(transaction_day >= 5),

        # Midnight to 4:59 AM
        "Is_Night_Transaction":
            int(transaction_hour < 5),

        # Accounts younger than 90 days
        "Is_New_Account":
            int(validated["Account_Age"] < 90),
    }

    return {
        feature: engineered[feature]
        for feature in MODEL_INPUT_FEATURES
    }


# ============================================================
# 10. Convert Single Transaction to DataFrame
# ============================================================

def prepare_single_transaction(transaction):
    """Prepare a single transaction for model prediction."""

    engineered = engineer_transaction(transaction)

    return pd.DataFrame(
        [engineered],
        columns=MODEL_INPUT_FEATURES,
    )


# ============================================================
# 11. Batch Transaction Feature Engineering
# ============================================================

def prepare_batch_transactions(transactions):
    """Prepare multiple transactions for model prediction."""

    if not isinstance(transactions, pd.DataFrame):
        raise ValueError(
            "Batch transactions must be a pandas DataFrame."
        )

    if transactions.empty:
        raise ValueError(
            "The transaction dataset is empty."
        )

    if transactions.columns.duplicated().any():
        raise ValueError(
            "Duplicate column names are not allowed."
        )

    missing_fields = [
        field
        for field in REQUIRED_INPUT_FIELDS
        if field not in transactions.columns
    ]

    if missing_fields:
        raise ValueError(
            f"Missing required columns: {missing_fields}"
        )

    engineered_records = []

    records = transactions[
        REQUIRED_INPUT_FIELDS
    ].to_dict(orient="records")

    for row_number, transaction in enumerate(
        records,
        start=1,
    ):
        try:
            engineered = engineer_transaction(
                transaction
            )

            engineered_records.append(engineered)

        except ValueError as error:
            raise ValueError(
                f"Transaction row {row_number}: {error}"
            ) from error

    result = pd.DataFrame(
        engineered_records,
        columns=MODEL_INPUT_FEATURES,
    )

    if result.isnull().any().any():
        raise ValueError(
            "Missing values detected after feature engineering."
        )

    return result


# ============================================================
# 12. Feature Adapter Verification
# ============================================================

def run_verification():

    print(
        "\nFraudShield AI - Feature Adapter Verification"
    )

    print("=" * 70)

    sample_transaction = {
        "Transaction_Amount": 25000.00,
        "Transaction_Type": "Transfer",
        "Transaction_Time": "2026-12-20 02:30:00",
        "Account_Age": 45,
        "Transaction_Frequency": 12,
        "Location_Category": "International",
        "Device_Type": "Mobile",
        "Previous_Fraud_Count": 1,
    }

    # --------------------------------------------------------
    # Single Transaction Test
    # --------------------------------------------------------

    print("\nOriginal Transaction:")

    for key, value in sample_transaction.items():
        print(f"{key:25}: {value}")

    single_result = prepare_single_transaction(
        sample_transaction
    )

    print("\nEngineered Model Features:")

    print(single_result.T.to_string(header=False))

    assert single_result.shape == (1, 12)

    assert list(single_result.columns) == (
        MODEL_INPUT_FEATURES
    )

    assert single_result.iloc[0]["Transaction_Hour"] == 2

    assert (
        single_result.iloc[0]["Transaction_DayOfWeek"]
        == 6
    )

    assert single_result.iloc[0]["Is_Weekend"] == 1

    assert (
        single_result.iloc[0]["Is_Night_Transaction"]
        == 1
    )

    assert single_result.iloc[0]["Is_New_Account"] == 1

    print("\nSingle Transaction Test: PASSED")

    # --------------------------------------------------------
    # Boundary Condition Tests
    # --------------------------------------------------------

    boundary_transaction = sample_transaction.copy()

    boundary_transaction.update({
        "Transaction_Time": "2026-12-21 05:00:00",
        "Account_Age": 90,
    })

    boundary_result = engineer_transaction(
        boundary_transaction
    )

    assert boundary_result["Transaction_Hour"] == 5

    assert boundary_result["Transaction_DayOfWeek"] == 0

    assert boundary_result["Is_Weekend"] == 0

    assert boundary_result["Is_Night_Transaction"] == 0

    assert boundary_result["Is_New_Account"] == 0

    print("Boundary Condition Test: PASSED")

    # --------------------------------------------------------
    # Batch Transaction Test
    # --------------------------------------------------------

    sample_batch = pd.DataFrame([
        sample_transaction,
        boundary_transaction,
    ])

    batch_result = prepare_batch_transactions(
        sample_batch
    )

    assert batch_result.shape == (2, 12)

    print("Batch Transaction Test: PASSED")

    # --------------------------------------------------------
    # Invalid Input Rejection Tests
    # --------------------------------------------------------

    invalid_cases = [
        ("Transaction_Amount", -100),
        ("Transaction_Amount", 0),
        ("Transaction_Amount", np.nan),
        ("Transaction_Amount", np.inf),
        ("Account_Age", 0),
        ("Transaction_Frequency", -1),
        ("Transaction_Frequency", 2.5),
        ("Previous_Fraud_Count", -1),
        ("Transaction_Type", "Invalid"),
        ("Location_Category", "Invalid"),
        ("Device_Type", "Invalid"),
        ("Transaction_Time", "invalid-date"),
    ]

    for field, invalid_value in invalid_cases:

        invalid_transaction = sample_transaction.copy()

        invalid_transaction[field] = invalid_value

        try:
            prepare_single_transaction(
                invalid_transaction
            )

        except ValueError:
            continue

        raise AssertionError(
            f"Invalid input accepted: {field}"
        )

    print(
        f"Invalid Input Rejection: PASSED "
        f"({len(invalid_cases)} cases)"
    )

    # --------------------------------------------------------
    # Missing Input Test
    # --------------------------------------------------------

    missing_transaction = sample_transaction.copy()

    del missing_transaction["Transaction_Amount"]

    try:
        prepare_single_transaction(
            missing_transaction
        )

    except ValueError:
        print("Missing Input Rejection: PASSED")

    else:
        raise AssertionError(
            "Missing input was accepted."
        )

    # --------------------------------------------------------
    # Original Feature Engineering Equivalence
    # --------------------------------------------------------

    train_path = (
        BASE_DIR
        / "data"
        / "processed"
        / "train.csv"
    )

    train_df = pd.read_csv(train_path)

    raw_train = train_df[
        REQUIRED_INPUT_FIELDS
    ].copy()

    recreated_features = prepare_batch_transactions(
        raw_train
    )

    original_features = train_df[
        MODEL_INPUT_FEATURES
    ].reset_index(drop=True)

    pd.testing.assert_frame_equal(
        recreated_features.reset_index(drop=True),
        original_features,
        check_dtype=False,
        check_exact=True,
    )

    print("\nOriginal Feature Engineering Comparison:")

    print(
        f"Transactions Verified: {len(train_df)}"
    )

    print(
        "Feature Engineering Equivalence: PASSED"
    )

    print("Feature Order Verification: PASSED")

    print("Feature Value Verification: PASSED")

    print("\n" + "=" * 70)

    print(
        "FEATURE ADAPTER VERIFICATION "
        "COMPLETED SUCCESSFULLY!"
    )

    print("=" * 70)

    print("\nRequired User Inputs: 8")
    print("Model Input Features: 12")
    print("Single Transaction Support: READY")
    print("Batch Transaction Support: READY")
    print("Input Validation: READY")

    print("\nExisting datasets remain unchanged.")
    print("No models were retrained.")
    print("No frozen artifacts were modified.")
    print("Independent test dataset was not accessed.")

    print("\nReady for Streamlit prediction integration!")


if __name__ == "__main__":
    run_verification()
