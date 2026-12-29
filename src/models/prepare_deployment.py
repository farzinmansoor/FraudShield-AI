import hashlib
import json
import shutil
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd

from src.inference.predictor import (
    FraudShieldPredictor,
)


# --------------------------------------------------
# Project paths
# --------------------------------------------------

BASE_DIR = Path(__file__).resolve().parents[2]

ARTIFACTS_DIR = BASE_DIR / "artifacts"

METRICS_DIR = BASE_DIR / "reports" / "metrics" / "final"

DATA_DIR = BASE_DIR / "data" / "processed"

DEPLOYMENT_DIR = (
    ARTIFACTS_DIR / "deployment"
)

FROZEN_CONFIG_PATH = (
    ARTIFACTS_DIR
    / "final"
    / "frozen_model_config.json"
)

AUDIT_PATH = (
    METRICS_DIR / "final_test_evaluation_audit.json"
)

PREDICTIONS_PATH = (
    METRICS_DIR / "final_test_predictions.csv"
)

TEST_METRICS_PATH = (
    METRICS_DIR / "final_test_metrics.csv"
)

PREDICTOR_SOURCE = (
    BASE_DIR
    / "src"
    / "inference"
    / "predictor.py"
)


# --------------------------------------------------
# Utility functions
# --------------------------------------------------

def load_json(path):

    with open(path, "r", encoding="utf-8") as file:

        return json.load(file)


def save_json(data, path):

    with open(path, "w", encoding="utf-8") as file:

        json.dump(
            data,
            file,
            indent=4,
            allow_nan=False,
        )


def calculate_sha256(path):

    sha256 = hashlib.sha256()

    with open(path, "rb") as file:

        for chunk in iter(
            lambda: file.read(1024 * 1024),
            b"",
        ):

            sha256.update(chunk)

    return sha256.hexdigest()


def verify_hash(path, expected):

    if not path.is_file():

        raise FileNotFoundError(
            f"Missing required file: {path}"
        )

    if calculate_sha256(path) != expected:

        raise ValueError(
            f"Checksum mismatch: {path}"
        )


def copy_verified_artifact(
    source,
    destination,
    expected_hash,
):

    verify_hash(
        source,
        expected_hash,
    )

    shutil.copy2(
        source,
        destination,
    )

    verify_hash(
        destination,
        expected_hash,
    )

    print(f"Copied and verified: {destination.name}")


# --------------------------------------------------
# Main function
# --------------------------------------------------

def main():

    print("\nFraudShield AI - Deployment Preparation")
    print("=" * 75)

    if DEPLOYMENT_DIR.exists():

        raise FileExistsError(
            "Deployment package already exists. "
            "Existing artifacts will not be overwritten."
        )

    config = load_json(
        FROZEN_CONFIG_PATH
    )

    audit = load_json(
        AUDIT_PATH
    )

    if config["status"] != "frozen":

        raise ValueError(
            "Final model is not frozen!"
        )

    if audit[
        "evaluation_status"
    ] != "completed":

        raise ValueError(
            "Independent test evaluation incomplete!"
        )

    if audit["candidate_id"] != (
        config["primary_candidate_id"]
    ):

        raise ValueError(
            "Model selection and test audit mismatch!"
        )

    verify_hash(
        FROZEN_CONFIG_PATH,
        audit["frozen_config_sha256"],
    )

    verify_hash(
        PREDICTIONS_PATH,
        audit["test_predictions_sha256"],
    )

    verify_hash(
        TEST_METRICS_PATH,
        audit["test_metrics_sha256"],
    )

    verify_hash(
        DATA_DIR / "test.csv",
        audit["test_dataset_sha256"],
    )

    for name, entry in (
        config["file_records"].items()
    ):

        verify_hash(
            BASE_DIR / entry["path"],
            entry["sha256"],
        )

        print(f"{name}: PASSED")

    print("\nFrozen Artifact Verification: PASSED")
    print("Independent Test Audit Verification: PASSED")

    selected = config[
        "primary_candidate"
    ]

    # Build deployment package in a temporary directory.
    # Move it into place only after verification succeeds.

    with tempfile.TemporaryDirectory(
        dir=ARTIFACTS_DIR,
        prefix="deployment_build_",
    ) as temporary_dir:

        stage = Path(
            temporary_dir
        ) / "deployment"

        stage.mkdir()

        print("\nCopying Selected Model Artifacts...")

        artifact_mapping = {
            "ann_model": "final_model.keras",
            "preprocessor": "preprocessor.joblib",
            "calibrator": "calibrator.joblib",
        }

        for artifact_name, filename in (
            artifact_mapping.items()
        ):

            record = config["file_records"][
                artifact_name
            ]

            copy_verified_artifact(
                BASE_DIR / record["path"],
                stage / filename,
                record["sha256"],
            )

        # --------------------------------------------------
        # Deployment configuration
        # --------------------------------------------------

        primary_mode = (
            config["primary_strategy"]
            .lower()
            .replace(" ", "_")
        )

        deployment_config = {
            "project": "FraudShield AI",
            "model_version": config["model_version"],
            "model_name": selected["Base_Model"],
            "model_family": selected["Family"],
            "deployment_type": "educational_prototype",
            "calibration": selected["Calibration"],
            "calibration_input": "logit_of_raw_ann_score",
            "epsilon": float(
                config["calibration_metadata"]["epsilon"]
            ),
            "primary_mode": primary_mode,
            "primary_threshold": config[
                "primary_threshold"
            ],
            "operating_modes": config[
                "operating_modes"
            ],
            "raw_input_features": config[
                "raw_input_features"
            ],
            "processed_input_features": config[
                "processed_input_features"
            ],
            "preprocessor_output_names": config[
                "preprocessor_output_names"
            ],
            "raw_feature_count": config[
                "raw_feature_count"
            ],
            "processed_feature_count": config[
                "processed_feature_count"
            ],
            "input_dtype": "float32",
            "positive_class": 1,
            "negative_class": 0,
            "model_parameters": config[
                "model_parameters"
            ],
            "software_versions": config[
                "software_versions"
            ],
            "test_evaluated_mode": primary_mode,
            "selection_policy": config[
                "selection_policy"
            ],
            "limitations": [
                "Synthetic dataset",
                "Hypothetical cost assumptions",
                "High false positive rate",
                "Not validated for real banking use",
                "Alternative modes were not independently tested",
            ],
        }

        save_json(
            deployment_config,
            stage / "deployment_config.json",
        )

        # --------------------------------------------------
        # Independent test metrics
        # --------------------------------------------------

        test_summary = {
            "project": "FraudShield AI",
            "model_version": config[
                "model_version"
            ],
            "model_name": selected["Base_Model"],
            "dataset": "independent_test",
            "samples": audit["samples"],
            "operating_mode": primary_mode,
            "threshold": audit["threshold"],
            "metrics": audit["test_metrics"],
        }

        save_json(
            test_summary,
            stage / "test_metrics.json",
        )

        # --------------------------------------------------
        # Copy reusable prediction engine
        # --------------------------------------------------

        shutil.copy2(
            PREDICTOR_SOURCE,
            stage / "predictor.py",
        )

        # --------------------------------------------------
        # Record direct inference dependencies
        # --------------------------------------------------

        versions = config[
            "software_versions"
        ]

        requirements = [
            f"tensorflow=={versions['tensorflow']}",
            f"keras=={versions['keras']}",
            f"numpy=={versions['numpy']}",
            f"pandas=={versions['pandas']}",
            f"scikit-learn=={versions['scikit_learn']}",
            f"joblib=={versions['joblib']}",
        ]

        (
            stage / "requirements.txt"
        ).write_text(
            "\n".join(requirements) + "\n",
            encoding="utf-8",
        )

        # --------------------------------------------------
        # Build deployment manifest
        # --------------------------------------------------

        manifest = {
            "project": "FraudShield AI",
            "model_version": config[
                "model_version"
            ],
            "frozen_config_sha256": audit[
                "frozen_config_sha256"
            ],
            "files": {},
        }

        for path in sorted(
            stage.iterdir()
        ):

            if not path.is_file():
                continue

            manifest["files"][path.name] = {
                "size_bytes": path.stat().st_size,
                "sha256": calculate_sha256(path),
            }

        save_json(
            manifest,
            stage / "manifest.json",
        )

        # --------------------------------------------------
        # Load and verify deployment predictor
        # --------------------------------------------------

        print("\nLoading Deployment Prediction Engine...")

        predictor = FraudShieldPredictor(stage)

        print("Deployment Artifact Verification: PASSED")
        print("Deployment Model Structure: PASSED")

        # --------------------------------------------------
        # Reproduce existing audited test predictions
        # --------------------------------------------------

        # This is a prediction equivalence check, not a
        # new model selection or threshold optimization.

        test_data = pd.read_csv(
            DATA_DIR / "test.csv"
        )

        reference = pd.read_csv(
            PREDICTIONS_PATH
        )

        if not test_data[
            "Transaction_ID"
        ].is_unique:

            raise ValueError(
                "Duplicate test transaction IDs!"
            )

        if not reference[
            "Transaction_ID"
        ].is_unique:

            raise ValueError(
                "Duplicate reference transaction IDs!"
            )

        aligned = reference[
            ["Transaction_ID"]
        ].merge(
            test_data,
            on="Transaction_ID",
            how="left",
            validate="one_to_one",
        )

        if len(aligned) != audit["samples"]:

            raise ValueError(
                "Prediction equivalence count mismatch!"
            )

        if aligned[
            config["raw_input_features"]
        ].isna().any().any():

            raise ValueError(
                "Missing aligned test records!"
            )

        deployed_predictions = predictor.predict(
            aligned[
                config["raw_input_features"]
            ],
            mode=primary_mode,
        )

        reference_probabilities = reference[
            "Fraud_Probability"
        ].to_numpy()

        deployed_probabilities = (
            deployed_predictions[
                "Fraud_Probability"
            ].to_numpy()
        )

        maximum_probability_difference = float(
            np.max(
                np.abs(
                    reference_probabilities
                    - deployed_probabilities
                )
            )
        )

        probabilities_match = np.allclose(
            reference_probabilities,
            deployed_probabilities,
            atol=1e-6,
            rtol=0,
        )

        predictions_match = np.array_equal(
            reference["Predicted_Class"].to_numpy(),
            deployed_predictions[
                "Predicted_Class"
            ].to_numpy(),
        )

        raw_scores_match = np.allclose(
            reference["Raw_ANN_Score"].to_numpy(),
            deployed_predictions[
                "Raw_ANN_Score"
            ].to_numpy(),
            atol=1e-6,
            rtol=0,
        )

        if not (
            probabilities_match
            and predictions_match
            and raw_scores_match
        ):

            raise ValueError(
                "Deployment predictions differ from "
                "the audited final predictions. "
                "Deployment package will not be published."
            )

        print("\nDeployment Prediction Equivalence:")

        print(
            f"Transactions Verified: "
            f"{len(deployed_predictions)}"
        )

        print("ANN Score Equivalence: PASSED")
        print("Calibrated Probability Equivalence: PASSED")
        print("Classification Equivalence: PASSED")

        print(
            "Maximum Probability Difference: "
            f"{maximum_probability_difference:.10f}"
        )

        # --------------------------------------------------
        # Single and batch prediction verification
        # --------------------------------------------------

        sample = aligned[
            config["raw_input_features"]
        ].iloc[0].to_dict()

        single_result = predictor.predict_one(
            sample
        )

        batch_result = predictor.predict(
            aligned[
                config["raw_input_features"]
            ].head(5)
        )

        if len(batch_result) != 5:

            raise ValueError(
                "Batch prediction verification failed!"
            )

        if not np.isclose(
            single_result["Fraud_Probability"],
            deployed_predictions.iloc[0][
                "Fraud_Probability"
            ],
            atol=1e-6,
            rtol=0,
        ):

            raise ValueError(
                "Single prediction verification failed!"
            )

        print("\nSingle Transaction Prediction: PASSED")
        print("Batch Transaction Prediction: PASSED")

        # Verify invalid input rejection.

        invalid_sample = sample.copy()

        invalid_sample[
            "Transaction_Amount"
        ] = -100

        try:

            predictor.predict_one(
                invalid_sample
            )

        except ValueError:

            print(
                "Invalid Input Rejection: PASSED"
            )

        else:

            raise ValueError(
                "Invalid input was accepted!"
            )

        # --------------------------------------------------
        # Verify existing data was not modified
        # --------------------------------------------------

        verify_hash(
            FROZEN_CONFIG_PATH,
            audit["frozen_config_sha256"],
        )

        verify_hash(
            PREDICTIONS_PATH,
            audit["test_predictions_sha256"],
        )

        verify_hash(
            DATA_DIR / "test.csv",
            audit["test_dataset_sha256"],
        )

        # --------------------------------------------------
        # Publish verified deployment directory
        # --------------------------------------------------

        stage.rename(
            DEPLOYMENT_DIR
        )

    # --------------------------------------------------
    # Save deployment verification results
    # --------------------------------------------------

    verification = pd.DataFrame([
        {
            "Check": "Artifact Integrity",
            "Status": "PASSED",
        },
        {
            "Check": "Model Structure",
            "Status": "PASSED",
        },
        {
            "Check": "Raw ANN Score Equivalence",
            "Status": "PASSED",
        },
        {
            "Check": "Calibrated Probability Equivalence",
            "Status": "PASSED",
        },
        {
            "Check": "Classification Equivalence",
            "Status": "PASSED",
        },
        {
            "Check": "Single Transaction Prediction",
            "Status": "PASSED",
        },
        {
            "Check": "Batch Transaction Prediction",
            "Status": "PASSED",
        },
        {
            "Check": "Invalid Input Rejection",
            "Status": "PASSED",
        },
        {
            "Check": "Frozen Configuration Integrity",
            "Status": "PASSED",
        },
    ])

    verification.to_csv(
        METRICS_DIR
        / "deployment_verification.csv",
        index=False,
    )

    # --------------------------------------------------
    # Calculate deployment size
    # --------------------------------------------------

    files = list(
        DEPLOYMENT_DIR.iterdir()
    )

    total_bytes = sum(
        path.stat().st_size
        for path in files
        if path.is_file()
    )

    print("\n" + "=" * 75)
    print("DEPLOYMENT PACKAGE CONTENTS")
    print("=" * 75)

    for path in sorted(files):

        if path.is_file():

            print(
                f"{path.name:30s} "
                f"{path.stat().st_size / 1024:.2f} KB"
            )

    print(
        f"\nTotal Deployment Package Size: "
        f"{total_bytes / 1024:.2f} KB"
    )

    print("\nSample Prediction:")

    for key, value in (
        single_result.items()
    ):

        print(f"{key:28s}: {value}")

    print("\n" + "=" * 75)
    print("DEPLOYMENT PREPARATION COMPLETED SUCCESSFULLY!")
    print("=" * 75)

    print("\nSelected Model Version: 1.0.0")
    print("Trained Model Artifacts: 3")
    print(f"Deployment Files: {len(files)}")

    print(
        f"Prediction Records Verified: "
        f"{len(reference)}"
    )

    print(
        f"\nDeployment package saved at:"
        f"\n{DEPLOYMENT_DIR}"
    )

    print(
        f"\nVerification report saved at:"
        f"\n{METRICS_DIR / 'deployment_verification.csv'}"
    )

    print("\nNo raw datasets included in deployment.")
    print("No experimental models included in deployment.")
    print("No models were retrained.")
    print("No thresholds were modified.")
    print("Original test results remain unchanged.")

    print("\nReady for final model findings documentation!")


if __name__ == "__main__":

    main()