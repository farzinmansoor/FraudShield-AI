import hashlib
import json
from pathlib import Path

import joblib
import keras
import numpy as np
import pandas as pd


# --------------------------------------------------
# Utility functions
# --------------------------------------------------

def calculate_sha256(path):

    sha256 = hashlib.sha256()

    with open(path, "rb") as file:

        for chunk in iter(
            lambda: file.read(1024 * 1024),
            b"",
        ):

            sha256.update(chunk)

    return sha256.hexdigest()


# --------------------------------------------------
# FraudShield AI Prediction Engine
# --------------------------------------------------

class FraudShieldPredictor:

    def __init__(self, deployment_dir):

        self.deployment_dir = Path(
            deployment_dir
        ).resolve()

        self.config_path = (
            self.deployment_dir
            / "deployment_config.json"
        )

        self.manifest_path = (
            self.deployment_dir
            / "manifest.json"
        )

        self.verify_artifacts()

        with open(
            self.config_path,
            "r",
            encoding="utf-8",
        ) as file:

            self.config = json.load(file)

        self.raw_features = self.config[
            "raw_input_features"
        ]

        self.processed_feature_count = self.config[
            "processed_feature_count"
        ]

        self.epsilon = float(
            self.config["epsilon"]
        )

        self.primary_mode = self.config[
            "primary_mode"
        ]

        # Load existing trained artifacts.

        self.model = keras.models.load_model(
            self.deployment_dir
            / "final_model.keras",
            compile=False,
        )

        self.preprocessor = joblib.load(
            self.deployment_dir
            / "preprocessor.joblib"
        )

        self.calibrator = joblib.load(
            self.deployment_dir
            / "calibrator.joblib"
        )

        self.verify_model_structure()

    # --------------------------------------------------
    # Artifact integrity
    # --------------------------------------------------

    def verify_artifacts(self):

        with open(
            self.manifest_path,
            "r",
            encoding="utf-8",
        ) as file:

            manifest = json.load(file)

        required_files = {
            "final_model.keras",
            "preprocessor.joblib",
            "calibrator.joblib",
            "deployment_config.json",
            "predictor.py",
            "requirements.txt",
            "test_metrics.json",
        }

        if not required_files.issubset(
            manifest["files"]
        ):

            raise ValueError(
                "Incomplete deployment manifest!"
            )

        for filename, record in (
            manifest["files"].items()
        ):

            path = (
                self.deployment_dir / filename
            ).resolve()

            if not path.is_relative_to(
                self.deployment_dir
            ):

                raise ValueError(
                    "Invalid artifact path!"
                )

            if not path.is_file():

                raise FileNotFoundError(
                    f"Missing deployment file: {filename}"
                )

            if path.stat().st_size != (
                record["size_bytes"]
            ):

                raise ValueError(
                    f"Artifact size changed: {filename}"
                )

            if calculate_sha256(path) != (
                record["sha256"]
            ):

                raise ValueError(
                    f"Artifact checksum mismatch: {filename}"
                )

    # --------------------------------------------------
    # Model verification
    # --------------------------------------------------

    def verify_model_structure(self):

        if self.model.input_shape[-1] != (
            self.processed_feature_count
        ):

            raise ValueError(
                "ANN input shape mismatch!"
            )

        if self.model.output_shape[-1] != 1:

            raise ValueError(
                "ANN output shape mismatch!"
            )

        preprocessor_features = [
            str(name)
            for name in (
                self.preprocessor.feature_names_in_
            )
        ]

        if preprocessor_features != (
            self.raw_features
        ):

            raise ValueError(
                "Raw feature order mismatch!"
            )

        processed_features = [
            str(name)
            for name in (
                self.preprocessor.get_feature_names_out()
            )
        ]

        expected_features = self.config[
            "preprocessor_output_names"
        ]

        if processed_features != expected_features:

            raise ValueError(
                "Processed feature order mismatch!"
            )

        if self.config["calibration"].lower() != (
            "sigmoid"
        ):

            raise ValueError(
                "Unsupported calibration method!"
            )

        classes = np.asarray(
            self.calibrator.classes_
        )

        positive_indices = np.where(
            classes == 1
        )[0]

        if len(positive_indices) != 1:

            raise ValueError(
                "Fraud class verification failed!"
            )

        self.positive_index = int(
            positive_indices[0]
        )

    # --------------------------------------------------
    # Input validation
    # --------------------------------------------------

    def prepare_input(self, transactions):

        if isinstance(
            transactions,
            pd.DataFrame,
        ):

            df = transactions.copy()

        elif isinstance(
            transactions,
            dict,
        ):

            df = pd.DataFrame(
                [transactions]
            )

        elif isinstance(
            transactions,
            list,
        ):

            df = pd.DataFrame(
                transactions
            )

        else:

            raise TypeError(
                "Input must be a dictionary, "
                "list of dictionaries or DataFrame."
            )

        if df.empty:

            raise ValueError(
                "No transactions provided!"
            )

        if not df.columns.is_unique:

            raise ValueError(
                "Duplicate input columns!"
            )

        missing = set(
            self.raw_features
        ) - set(df.columns)

        if missing:

            raise ValueError(
                f"Missing input features: {sorted(missing)}"
            )

        df = df[
            self.raw_features
        ].copy()

        if df.isna().any().any():

            raise ValueError(
                "Missing input values detected!"
            )

        categorical_features = {
            "Transaction_Type": [
                "Payment",
                "Transfer",
                "Withdrawal",
            ],
            "Location_Category": [
                "Domestic",
                "International",
            ],
            "Device_Type": [
                "Mobile",
                "Desktop",
                "ATM",
            ],
        }

        for feature, valid_values in (
            categorical_features.items()
        ):

            df[feature] = (
                df[feature]
                .astype(str)
                .str.strip()
            )

            if not df[feature].isin(
                valid_values
            ).all():

                raise ValueError(
                    f"Invalid category for {feature}. "
                    f"Allowed: {valid_values}"
                )

        numeric_features = [
            feature
            for feature in self.raw_features
            if feature not in categorical_features
        ]

        for feature in numeric_features:

            df[feature] = pd.to_numeric(
                df[feature],
                errors="raise",
            )

        if not np.isfinite(
            df[numeric_features].to_numpy(
                dtype=float
            )
        ).all():

            raise ValueError(
                "Non-finite numerical input!"
            )

        if not (
            df["Transaction_Amount"] > 0
        ).all():

            raise ValueError(
                "Transaction amount must be positive!"
            )

        if not (
            df["Account_Age"] >= 1
        ).all():

            raise ValueError(
                "Account age must be at least one day!"
            )

        for feature in [
            "Transaction_Frequency",
            "Previous_Fraud_Count",
        ]:

            if not (
                df[feature] >= 0
            ).all():

                raise ValueError(
                    f"{feature} cannot be negative!"
                )

        integer_features = [
            feature
            for feature in numeric_features
            if feature != "Transaction_Amount"
        ]

        for feature in integer_features:

            values = df[feature].to_numpy(
                dtype=float
            )

            if not np.equal(
                values,
                np.floor(values),
            ).all():

                raise ValueError(
                    f"{feature} must contain integers!"
                )

        if not df["Transaction_Hour"].between(
            0,
            23,
        ).all():

            raise ValueError(
                "Transaction hour must be 0-23!"
            )

        if not df[
            "Transaction_DayOfWeek"
        ].between(
            0,
            6,
        ).all():

            raise ValueError(
                "Day of week must be 0-6!"
            )

        for feature in [
            "Is_Weekend",
            "Is_Night_Transaction",
            "Is_New_Account",
        ]:

            if not df[feature].isin(
                [0, 1]
            ).all():

                raise ValueError(
                    f"{feature} must be 0 or 1!"
                )

        return df

    # --------------------------------------------------
    # Sigmoid calibration
    # --------------------------------------------------

    def calibrate(self, raw_scores):

        scores = np.clip(
            np.asarray(
                raw_scores,
                dtype=float,
            ),
            self.epsilon,
            1 - self.epsilon,
        )

        logits = np.log(
            scores / (1 - scores)
        ).reshape(-1, 1)

        probabilities = (
            self.calibrator.predict_proba(
                logits
            )[:, self.positive_index]
        )

        return probabilities

    # --------------------------------------------------
    # Prediction
    # --------------------------------------------------

    def predict(
        self,
        transactions,
        mode=None,
    ):

        if mode is None:

            mode = self.primary_mode

        if mode not in (
            self.config["operating_modes"]
        ):

            raise ValueError(
                f"Unknown prediction mode: {mode}"
            )

        threshold = float(
            self.config["operating_modes"][
                mode
            ]["threshold"]
        )

        if not np.isfinite(threshold):

            raise ValueError(
                "Invalid operating threshold!"
            )

        if not 0 <= threshold <= 1:

            raise ValueError(
                "Threshold outside expected range!"
            )

        X = self.prepare_input(
            transactions
        )

        # Apply fitted preprocessing.

        transformed = (
            self.preprocessor.transform(X)
        )

        if hasattr(
            transformed,
            "toarray",
        ):

            transformed = (
                transformed.toarray()
            )

        transformed = np.asarray(
            transformed,
            dtype=np.float32,
        )

        if transformed.shape != (
            len(X),
            self.processed_feature_count,
        ):

            raise ValueError(
                "Processed input shape mismatch!"
            )

        if not np.isfinite(
            transformed
        ).all():

            raise ValueError(
                "Invalid transformed input!"
            )

        # Generate ANN scores.

        raw_scores = self.model.predict(
            transformed,
            verbose=0,
        ).reshape(-1)

        if not np.isfinite(
            raw_scores
        ).all():

            raise ValueError(
                "Invalid ANN score!"
            )

        # Generate calibrated probabilities.

        probabilities = self.calibrate(
            raw_scores
        )

        if not np.isfinite(
            probabilities
        ).all():

            raise ValueError(
                "Invalid probability prediction!"
            )

        if not (
            (probabilities >= 0)
            & (probabilities <= 1)
        ).all():

            raise ValueError(
                "Probability range verification failed!"
            )

        predictions = (
            probabilities >= threshold
        ).astype(int)

        results = pd.DataFrame({
            "Raw_ANN_Score": raw_scores,
            "Fraud_Probability": probabilities,
            "Fraud_Probability_Percent": (
                probabilities * 100
            ),
            "Predicted_Class": predictions,
            "Decision_Threshold": threshold,
            "Operating_Mode": mode,
        })

        results["Decision"] = np.where(
            predictions == 1,
            "Flag for Review",
            "Not Flagged",
        )

        results["Model_Version"] = (
            self.config["model_version"]
        )

        return results

    # --------------------------------------------------
    # Single transaction prediction
    # --------------------------------------------------

    def predict_one(
        self,
        transaction,
        mode=None,
    ):

        result = self.predict(
            transaction,
            mode=mode,
        )

        if len(result) != 1:

            raise ValueError(
                "predict_one requires one transaction!"
            )

        return result.iloc[0].to_dict()