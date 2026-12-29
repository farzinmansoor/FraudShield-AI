
import json
import joblib
import numpy as np
import pandas as pd

from sklearn.utils.class_weight import compute_class_weight

from src.config import (
    PROCESSED_DATA_DIR,
    ARTIFACTS_DIR,
    REPORTS_DIR,
    TARGET_COLUMN,
    RANDOM_STATE
)


def main():

    print("\nFraudShield AI - ANN Data Preparation")
    print("=" * 65)


    # 1. Load processed datasets
    X_train_df = pd.read_csv(
        PROCESSED_DATA_DIR / "X_train.csv"
    )

    X_val_df = pd.read_csv(
        PROCESSED_DATA_DIR / "X_val.csv"
    )

    y_train_df = pd.read_csv(
        PROCESSED_DATA_DIR / "y_train.csv"
    )

    y_val_df = pd.read_csv(
        PROCESSED_DATA_DIR / "y_val.csv"
    )

    print("\nOriginal Dataset Shapes:")

    print("X_train:", X_train_df.shape)
    print("X_val:", X_val_df.shape)
    print("y_train:", y_train_df.shape)
    print("y_val:", y_val_df.shape)


    # 2. Load saved preprocessor
    preprocessor = joblib.load(
        ARTIFACTS_DIR / "preprocessor.joblib"
    )

    feature_names = list(
        preprocessor.get_feature_names_out()
    )

    assert list(X_train_df.columns) == feature_names
    assert list(X_val_df.columns) == feature_names

    print("\nFeature order verification passed!")


    # 3. Convert datasets to float32
    X_train = X_train_df.to_numpy(
        dtype=np.float32
    )

    X_val = X_val_df.to_numpy(
        dtype=np.float32
    )

    y_train = y_train_df[
        TARGET_COLUMN
    ].to_numpy(dtype=np.float32)

    y_val = y_val_df[
        TARGET_COLUMN
    ].to_numpy(dtype=np.float32)

    print("\nANN Dataset Shapes:")

    print("X_train:", X_train.shape)
    print("X_val:", X_val.shape)
    print("y_train:", y_train.shape)
    print("y_val:", y_val.shape)


    # 4. Validate dataset shapes
    assert X_train.shape == (7000, 17)
    assert X_val.shape == (1500, 17)

    assert y_train.shape == (7000,)
    assert y_val.shape == (1500,)

    assert X_train.shape[0] == len(y_train)
    assert X_val.shape[0] == len(y_val)

    print("\nDataset shape verification passed!")


    # 5. Validate data types
    arrays = {
        "X_train": X_train,
        "X_val": X_val,
        "y_train": y_train,
        "y_val": y_val
    }

    print("\nDataset Data Types:")

    for name, array in arrays.items():

        print(f"{name}: {array.dtype}")

        assert array.dtype == np.float32

    print("\nData type verification passed!")


    # 6. Check missing and infinite values
    print("\nMissing and Infinite Value Checks:")

    for name, array in arrays.items():

        missing = np.isnan(array).sum()
        infinite = np.isinf(array).sum()

        print(
            f"{name}: "
            f"Missing = {missing}, "
            f"Infinite = {infinite}"
        )

        assert np.isfinite(array).all()

    print("\nData quality verification passed!")


    # 7. Validate target classes
    assert set(np.unique(y_train)) == {0, 1}
    assert set(np.unique(y_val)) == {0, 1}

    print("\nTarget class verification passed!")


    # 8. Display class distributions
    distribution_rows = []

    for dataset_name, labels in [
        ("Training", y_train),
        ("Validation", y_val)
    ]:

        legitimate = int(
            np.sum(labels == 0)
        )

        fraudulent = int(
            np.sum(labels == 1)
        )

        fraud_rate = float(
            np.mean(labels)
        )

        print(f"\n{dataset_name} Class Distribution:")

        print("Legitimate:", legitimate)
        print("Fraudulent:", fraudulent)
        print(f"Fraud Rate: {fraud_rate:.2%}")

        distribution_rows.append({
            "Dataset": dataset_name,
            "Total_Samples": len(labels),
            "Legitimate": legitimate,
            "Fraudulent": fraudulent,
            "Fraud_Rate": fraud_rate
        })


    # 9. Calculate balanced class weights
    classes = np.array([0, 1])

    weights = compute_class_weight(
        class_weight="balanced",
        classes=classes,
        y=y_train.astype(int)
    )

    class_weights = {
        int(label): float(weight)
        for label, weight in zip(
            classes,
            weights
        )
    }

    print("\nCalculated ANN Class Weights:")

    print(
        f"Legitimate (0): "
        f"{class_weights[0]:.6f}"
    )

    print(
        f"Fraudulent (1): "
        f"{class_weights[1]:.6f}"
    )

    weight_ratio = (
        class_weights[1]
        / class_weights[0]
    )

    print(
        f"Fraud-to-Legitimate Weight Ratio: "
        f"{weight_ratio:.4f}"
    )


    # 10. Calculate output bias
    legitimate_count = int(
        np.sum(y_train == 0)
    )

    fraud_count = int(
        np.sum(y_train == 1)
    )

    initial_output_bias = float(
        np.log(
            fraud_count / legitimate_count
        )
    )

    initial_probability = float(
        1 / (
            1 + np.exp(-initial_output_bias)
        )
    )

    print("\nInitial ANN Output Bias:")

    print(
        f"Output Bias: "
        f"{initial_output_bias:.6f}"
    )

    print(
        f"Initial Bias-Only Fraud Probability: "
        f"{initial_probability:.4%}"
    )


    # 11. Define initial ANN configuration
    batch_size = 32

    configuration = {
        "input_dim": int(X_train.shape[1]),
        "output_dim": 1,
        "training_samples": len(X_train),
        "validation_samples": len(X_val),
        "data_type": "float32",
        "batch_size": batch_size,
        "random_state": RANDOM_STATE,
        "training_fraud_rate": (
            fraud_count / len(y_train)
        ),
        "initial_output_bias": initial_output_bias,
        "class_weights": class_weights,
        "feature_names": feature_names,
        "preprocessor": "preprocessor.joblib"
    }

    print("\nANN Configuration:")

    print("Input Neurons:", configuration["input_dim"])
    print("Output Neurons:", configuration["output_dim"])
    print("Batch Size:", batch_size)

    print(
        "Training Batches per Epoch:",
        int(np.ceil(len(X_train) / batch_size))
    )

    print(
        "Validation Batches per Epoch:",
        int(np.ceil(len(X_val) / batch_size))
    )


    # 12. Display input features
    print("\nANN Input Features:")

    for index, feature in enumerate(
        feature_names,
        start=1
    ):

        print(f"{index:2d}. {feature}")


    # 13. Create output directories
    ann_data_dir = (
        PROCESSED_DATA_DIR / "ann"
    )

    ann_artifacts_dir = (
        ARTIFACTS_DIR / "ann"
    )

    ann_metrics_dir = (
        REPORTS_DIR / "metrics" / "ann"
    )

    for directory in [
        ann_data_dir,
        ann_artifacts_dir,
        ann_metrics_dir
    ]:

        directory.mkdir(
            parents=True,
            exist_ok=True
        )


    # 14. Save NumPy datasets
    for name, array in arrays.items():

        path = ann_data_dir / f"{name}.npy"

        np.save(
            path,
            array,
            allow_pickle=False
        )

        print("\nSaved:", path)


    # 15. Save ANN configuration
    config_path = (
        ann_artifacts_dir /
        "ann_data_config.json"
    )

    with open(config_path, "w") as file:

        json.dump(
            configuration,
            file,
            indent=4
        )


    # 16. Save class distribution report
    pd.DataFrame(
        distribution_rows
    ).to_csv(
        ann_metrics_dir /
        "ann_dataset_distribution.csv",
        index=False
    )


    # 17. Save class weight report
    pd.DataFrame([
        {
            "Class": 0,
            "Label": "Legitimate",
            "Class_Weight": class_weights[0]
        },
        {
            "Class": 1,
            "Label": "Fraudulent",
            "Class_Weight": class_weights[1]
        }
    ]).to_csv(
        ann_metrics_dir /
        "ann_class_weights.csv",
        index=False
    )


    # 18. Verify saved NumPy datasets
    print("\nSaved Dataset Verification:")

    for name, original_array in arrays.items():

        loaded_array = np.load(
            ann_data_dir / f"{name}.npy",
            allow_pickle=False
        )

        assert np.array_equal(
            original_array,
            loaded_array
        )

        assert loaded_array.dtype == np.float32

        print(f"PASS: {name}.npy")


    # 19. Verify saved configuration
    with open(config_path, "r") as file:

        loaded_config = json.load(file)

    assert loaded_config["input_dim"] == 17

    assert loaded_config["feature_names"] == feature_names

    assert loaded_config["class_weights"] == {
        str(key): value
        for key, value in class_weights.items()
    }

    print("\nANN configuration verification passed!")


    # 20. Completion summary
    print("\n" + "=" * 65)

    print("ANN data preparation completed successfully!")

    print("\nTraining Samples: 7000")
    print("Validation Samples: 1500")
    print("Input Features: 17")
    print("Output Neurons: 1")
    print("Data Type: float32")

    print("\nNumPy Datasets Saved: 4")
    print("Configuration Files Saved: 1")
    print("CSV Reports Generated: 2")

    print("\nDatasets saved at:")
    print(ann_data_dir)

    print("\nConfiguration saved at:")
    print(config_path)

    print("\nReports saved at:")
    print(ann_metrics_dir)

    print("\nExisting preprocessor reused.")
    print("Class weights calculated from training data only.")
    print("Original datasets remain unchanged.")
    print("Test dataset remains untouched.")

    print("\nReady for baseline ANN development!")


if __name__ == "__main__":
    main()
