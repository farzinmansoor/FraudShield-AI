import hashlib
import json
import platform
from datetime import datetime, timezone
from pathlib import Path

import joblib
import keras
import numpy as np
import pandas as pd
import sklearn
import tensorflow as tf


# --------------------------------------------------
# Project paths
# --------------------------------------------------

BASE_DIR = Path(__file__).resolve().parents[2]

ARTIFACTS_DIR = BASE_DIR / "artifacts"

FINAL_ARTIFACTS_DIR = ARTIFACTS_DIR / "final"

METRICS_DIR = BASE_DIR / "reports" / "metrics" / "final"

SELECTION_PATH = (
    FINAL_ARTIFACTS_DIR / "final_model_selection.json"
)

FROZEN_CONFIG_PATH = (
    FINAL_ARTIFACTS_DIR / "frozen_model_config.json"
)

ANN_REGISTRY_PATH = (
    ARTIFACTS_DIR
    / "ann"
    / "ann_calibrated_thresholds.json"
)

EXPECTED_INPUT_FEATURES = 17
EXPECTED_RAW_FEATURES = 12

MODEL_VERSION = "1.0.0"


# --------------------------------------------------
# Utility functions
# --------------------------------------------------

def load_json(path):

    with open(path, "r", encoding="utf-8") as file:

        return json.load(file)


def calculate_sha256(path):

    sha256 = hashlib.sha256()

    with open(path, "rb") as file:

        for chunk in iter(
            lambda: file.read(1024 * 1024),
            b"",
        ):

            sha256.update(chunk)

    return sha256.hexdigest()


def create_file_record(path):

    path = path.resolve()

    if not path.is_file():

        raise FileNotFoundError(
            f"Required file not found: {path}"
        )

    if path.stat().st_size == 0:

        raise ValueError(
            f"Empty file detected: {path}"
        )

    return {
        "path": path.relative_to(
            BASE_DIR
        ).as_posix(),
        "size_bytes": path.stat().st_size,
        "sha256": calculate_sha256(path),
    }


def verify_file_record(record):

    path = BASE_DIR / record["path"]

    if not path.is_file():

        raise FileNotFoundError(
            f"Frozen file not found: {path}"
        )

    if path.stat().st_size != record["size_bytes"]:

        raise ValueError(
            f"File size changed: {path}"
        )

    if calculate_sha256(path) != record["sha256"]:

        raise ValueError(
            f"Artifact checksum mismatch: {path}"
        )


def save_json_exclusive(data, path):

    # Exclusive creation prevents accidental overwrite.

    with open(path, "x", encoding="utf-8") as file:

        json.dump(
            data,
            file,
            indent=4,
            allow_nan=False,
        )


# --------------------------------------------------
# Main function
# --------------------------------------------------

def main():

    print("\nFraudShield AI - Model Configuration Freezing")
    print("=" * 75)

    # Do not overwrite an existing frozen configuration.

    if FROZEN_CONFIG_PATH.exists():

        print("\nFrozen configuration already exists.")

        existing = load_json(
            FROZEN_CONFIG_PATH
        )

        for record in existing["file_records"].values():

            verify_file_record(record)

        print("Existing frozen file verification: PASSED")
        print("No configuration changes were made.")
        print(f"\nConfiguration: {FROZEN_CONFIG_PATH}")

        return

    # --------------------------------------------------
    # Load selected model
    # --------------------------------------------------

    selection = load_json(SELECTION_PATH)

    if selection["selection_status"] != (
        "selected_not_frozen"
    ):

        raise ValueError(
            "Unexpected selection status!"
        )

    if selection["test_dataset_used"]:

        raise ValueError(
            "Test dataset already used for selection!"
        )

    selected = selection["primary_candidate"]

    candidate_id = selection[
        "primary_candidate_id"
    ]

    if candidate_id != selected["Candidate_ID"]:

        raise ValueError(
            "Selected candidate ID mismatch!"
        )

    if selected["Family"] != "ANN":

        raise ValueError(
            "Expected a selected ANN model!"
        )

    if selected["Score_Type"] != (
        "calibrated_probability"
    ):

        raise ValueError(
            "Expected calibrated probability output!"
        )

    threshold = float(selected["Threshold"])

    if not np.isfinite(threshold):

        raise ValueError(
            "Invalid decision threshold!"
        )

    if not 0 <= threshold <= 1:

        raise ValueError(
            "Threshold must be between 0 and 1!"
        )

    print("\nSelected Model:")
    print(f"Family: {selected['Family']}")
    print(f"Architecture: {selected['Base_Model']}")
    print(f"Calibration: {selected['Calibration']}")
    print(f"Strategy: {selected['Strategy']}")
    print(f"Threshold: {threshold:.10f}")

    # --------------------------------------------------
    # Locate existing model artifacts
    # --------------------------------------------------

    model_path = (
        ARTIFACTS_DIR
        / selected["Model_Artifact"]
    )

    preprocessor_path = (
        ARTIFACTS_DIR
        / selected["Preprocessor_Artifact"]
    )

    calibrator_path = (
        ARTIFACTS_DIR
        / selected["Calibrator_Artifact"]
    )

    file_records = {
        "ann_model": create_file_record(
            model_path
        ),
        "preprocessor": create_file_record(
            preprocessor_path
        ),
        "calibrator": create_file_record(
            calibrator_path
        ),
        "selection_config": create_file_record(
            SELECTION_PATH
        ),
        "calibration_registry": create_file_record(
            ANN_REGISTRY_PATH
        ),
    }

    print("\nArtifact Availability Verification: PASSED")

    # --------------------------------------------------
    # Retrieve original ANN calibration metadata
    # --------------------------------------------------

    calibration_registry = load_json(
        ANN_REGISTRY_PATH
    )

    calibration_matches = []

    for key, entry in (
        calibration_registry.items()
    ):

        registered_model = (
            Path("ann")
            / entry["ann_artifact"]
        ).as_posix()

        registered_calibrator = (
            Path("ann")
            / entry["calibrator_artifact"]
        ).as_posix()

        if (
            registered_model
            == selected["Model_Artifact"]
            and registered_calibrator
            == selected["Calibrator_Artifact"]
        ):

            calibration_matches.append(
                (key, entry)
            )

    if len(calibration_matches) != 1:

        raise ValueError(
            "Could not uniquely identify "
            "original ANN calibration configuration!"
        )

    registry_key, calibration_metadata = (
        calibration_matches[0]
    )

    if str(
        calibration_metadata["calibration_method"]
    ).lower() != selected["Calibration"].lower():

        raise ValueError(
            "Calibration method mismatch!"
        )

    # Verify all registered operating thresholds.

    operating_modes = selection[
        "operating_modes"
    ]

    registry_threshold_keys = {
        "default": "default_threshold",
        "f1_optimized": "optimized_threshold",
        "recall_oriented": "recall_threshold",
    }

    if set(operating_modes) != set(
        registry_threshold_keys
    ):

        raise ValueError(
            "Invalid operating mode configuration!"
        )

    for mode, mode_config in (
        operating_modes.items()
    ):

        registered_threshold = float(
            calibration_metadata[
                registry_threshold_keys[mode]
            ]
        )

        if not np.isclose(
            mode_config["threshold"],
            registered_threshold,
            atol=1e-8,
            rtol=0,
        ):

            raise ValueError(
                f"Threshold mismatch: {mode}"
            )

    print("Calibration Registry Verification: PASSED")
    print("Operating Threshold Verification: PASSED")

    # --------------------------------------------------
    # Load trained artifacts without retraining
    # --------------------------------------------------

    print("\nLoading selected ANN model...")

    model = keras.models.load_model(
        model_path,
        compile=False,
    )

    print("ANN model loaded successfully!")

    preprocessor = joblib.load(
        preprocessor_path
    )

    calibrator = joblib.load(
        calibrator_path
    )

    print("Preprocessor loaded successfully!")
    print("Calibrator loaded successfully!")

    # --------------------------------------------------
    # Verify input features
    # --------------------------------------------------

    raw_features = [
        str(name)
        for name in preprocessor.feature_names_in_
    ]

    processed_features = [
        str(name)
        for name in (
            preprocessor.get_feature_names_out()
        )
    ]

    registered_features = [
        str(name)
        for name in (
            calibration_metadata["feature_names"]
        )
    ]

    if len(raw_features) != EXPECTED_RAW_FEATURES:

        raise ValueError(
            "Incorrect raw input feature count!"
        )

    if len(processed_features) != (
        EXPECTED_INPUT_FEATURES
    ):

        raise ValueError(
            "Incorrect processed feature count!"
        )

    # Handle ColumnTransformer naming prefixes.

    normalized_processed_features = [
        name.split("__", 1)[-1]
        for name in processed_features
    ]

    normalized_registered_features = [
        name.split("__", 1)[-1]
        for name in registered_features
    ]

    if (
        normalized_processed_features
        != normalized_registered_features
    ):

        raise ValueError(
            "ANN feature order does not match "
            "the saved preprocessor!"
        )

    if model.input_shape[-1] != (
        EXPECTED_INPUT_FEATURES
    ):

        raise ValueError(
            "ANN input shape mismatch!"
        )

    if model.output_shape[-1] != 1:

        raise ValueError(
            "ANN must have one output neuron!"
        )

    print("\nRaw Input Features:")

    for i, name in enumerate(
        raw_features,
        start=1,
    ):

        print(f"{i:2d}. {name}")

    print("\nFinal ANN Input Features:")

    for i, name in enumerate(
        registered_features,
        start=1,
    ):

        print(f"{i:2d}. {name}")

    print("\nFeature Count Verification: PASSED")
    print("Feature Order Verification: PASSED")
    print("ANN Input Shape Verification: PASSED")
    print("ANN Output Shape Verification: PASSED")

    # --------------------------------------------------
    # Basic ANN inference smoke test
    # --------------------------------------------------

    temporary_input = np.zeros(
        (2, EXPECTED_INPUT_FEATURES),
        dtype=np.float32,
    )

    temporary_output = model.predict(
        temporary_input,
        verbose=0,
    ).reshape(-1)

    if len(temporary_output) != 2:

        raise ValueError(
            "Unexpected ANN prediction shape!"
        )

    if not np.isfinite(
        temporary_output
    ).all():

        raise ValueError(
            "Invalid ANN predictions!"
        )

    if not (
        (temporary_output >= 0)
        & (temporary_output <= 1)
    ).all():

        raise ValueError(
            "ANN scores outside expected range!"
        )

    calibrator_features = getattr(
        calibrator,
        "n_features_in_",
        None,
    )

    if (
        calibrator_features is not None
        and calibrator_features != 1
    ):

        raise ValueError(
            "Expected a single-feature calibrator!"
        )

    print("\nANN Smoke Test Predictions:")

    print(temporary_output)

    print("\nANN Prediction Smoke Test: PASSED")

    print(
        f"Total ANN Parameters: "
        f"{model.count_params()}"
    )

    print(
        f"Preprocessor Type: "
        f"{type(preprocessor).__name__}"
    )

    print(
        f"Calibrator Type: "
        f"{type(calibrator).__name__}"
    )

    # --------------------------------------------------
    # Record software environment
    # --------------------------------------------------

    software_versions = {
        "python": platform.python_version(),
        "platform": platform.system(),
        "architecture": platform.machine(),
        "tensorflow": tf.__version__,
        "keras": keras.__version__,
        "scikit_learn": sklearn.__version__,
        "numpy": np.__version__,
        "pandas": pd.__version__,
        "joblib": joblib.__version__,
    }

    print("\nSoftware Environment:")

    for name, version in software_versions.items():

        print(f"{name:16s}: {version}")

    # Preserve existing calibration-related source files.

    calibration_sources = sorted(
        path
        for path in (
            BASE_DIR / "src" / "models" / "ann"
        ).rglob("*.py")
        if "calibrat" in path.name.lower()
    )

    for i, path in enumerate(
        calibration_sources,
        start=1,
    ):

        file_records[
            f"calibration_source_{i}"
        ] = create_file_record(path)

    # --------------------------------------------------
    # Frozen model configuration
    # --------------------------------------------------

    frozen_config = {
        "project": "FraudShield AI",
        "model_version": MODEL_VERSION,
        "status": "frozen",
        "frozen_at_utc": datetime.now(
            timezone.utc
        ).isoformat(),
        "selection_dataset": "validation",
        "test_evaluation_status": "pending",
        "primary_candidate_id": candidate_id,
        "primary_candidate": selected,
        "primary_threshold": threshold,
        "prediction_rule": (
            "calibrated_probability >= primary_threshold"
        ),
        "positive_class": 1,
        "negative_class": 0,
        "primary_strategy": selected["Strategy"],
        "operating_modes": operating_modes,
        "raw_input_features": raw_features,
        "processed_input_features": registered_features,
        "preprocessor_output_names": processed_features,
        "raw_feature_count": len(raw_features),
        "processed_feature_count": len(
            registered_features
        ),
        "ann_input_dtype": "float32",
        "model_parameters": int(
            model.count_params()
        ),
        "model_input_shape": list(
            model.input_shape
        ),
        "model_output_shape": list(
            model.output_shape
        ),
        "preprocessor_type": (
            type(preprocessor).__name__
        ),
        "calibrator_type": (
            type(calibrator).__name__
        ),
        "calibration_registry_key": registry_key,
        "calibration_metadata": calibration_metadata,
        "calibration_inference_verification": "pending",
        "selection_policy": selection["selection_policy"],
        "validation_metrics": selected[
            "Validation_Metrics"
        ],
        "validation_cost": selection[
            "validation_cost"
        ],
        "validation_cost_reduction_percent": (
            selection[
                "validation_cost_reduction_percent"
            ]
        ),
        "software_versions": software_versions,
        "file_records": file_records,
        "deployment_status": "educational_prototype",
        "limitations": [
            "Synthetic financial transaction dataset",
            "Hypothetical relative cost assumptions",
            "Independent test evaluation pending",
            "End-to-end calibrated prediction verification pending",
        ],
    }

    # --------------------------------------------------
    # Verify file integrity before freezing
    # --------------------------------------------------

    print("\nSHA-256 Integrity Verification:")

    for name, record in file_records.items():

        verify_file_record(record)

        print(
            f"{name}: PASSED"
        )

    # --------------------------------------------------
    # Save artifact manifest
    # --------------------------------------------------

    manifest = pd.DataFrame([
        {
            "Artifact": name,
            "Path": record["path"],
            "Size_Bytes": record["size_bytes"],
            "SHA256": record["sha256"],
        }
        for name, record in file_records.items()
    ])

    manifest_path = (
        METRICS_DIR
        / "frozen_artifact_manifest.csv"
    )

    manifest.to_csv(
        manifest_path,
        index=False,
    )

    # Freeze configuration without overwriting.

    save_json_exclusive(
        frozen_config,
        FROZEN_CONFIG_PATH,
    )

    saved_config = load_json(
        FROZEN_CONFIG_PATH
    )

    if saved_config["status"] != "frozen":

        raise ValueError(
            "Frozen configuration verification failed!"
        )

    if saved_config["primary_threshold"] != threshold:

        raise ValueError(
            "Frozen decision threshold changed!"
        )

    for record in (
        saved_config["file_records"].values()
    ):

        verify_file_record(record)

    # --------------------------------------------------
    # Final summary
    # --------------------------------------------------

    print("\n" + "=" * 75)
    print("MODEL CONFIGURATION FROZEN SUCCESSFULLY!")
    print("=" * 75)

    print(f"\nModel Version: {MODEL_VERSION}")
    print(f"Model: {selected['Base_Model']}")
    print(f"Calibration: {selected['Calibration']}")
    print(f"Primary Threshold: {threshold:.10f}")

    print("\nModel Artifacts Frozen: 3")
    print(
        f"Total File Fingerprints: {len(file_records)}"
    )
    print("Operating Modes Frozen: 3")

    print("\nGenerated JSON Configurations: 1")
    print("Generated CSV Manifests: 1")

    print(
        f"\nFrozen configuration saved at:"
        f"\n{FROZEN_CONFIG_PATH}"
    )

    print(
        f"\nArtifact manifest saved at:"
        f"\n{manifest_path}"
    )

    print("\nAll artifact integrity checks passed!")
    print("No models or calibrators were retrained.")
    print("No existing model artifacts were modified.")
    print("Test dataset remains untouched.")
    print("End-to-end calibration verification remains pending.")

    print("\nReady for independent test evaluation preparation!")


if __name__ == "__main__":
    main()