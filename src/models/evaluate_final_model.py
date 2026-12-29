import json
import hashlib
import platform
from datetime import datetime, timezone
from pathlib import Path

import joblib
import keras
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import sklearn
import tensorflow as tf

from sklearn.calibration import calibration_curve

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    average_precision_score,
    brier_score_loss,
    log_loss,
    confusion_matrix,
    classification_report,
    roc_curve,
    precision_recall_curve,
    ConfusionMatrixDisplay,
)


# --------------------------------------------------
# Project paths
# --------------------------------------------------

BASE_DIR = Path(__file__).resolve().parents[2]

ARTIFACTS_DIR = BASE_DIR / "artifacts"

DATA_DIR = BASE_DIR / "data" / "processed"

METRICS_DIR = BASE_DIR / "reports" / "metrics" / "final"

FIGURES_DIR = BASE_DIR / "reports" / "figures" / "final"

CONFIG_PATH = (
    ARTIFACTS_DIR
    / "final"
    / "frozen_model_config.json"
)

TEST_METRICS_PATH = (
    METRICS_DIR / "final_test_metrics.csv"
)

TEST_PREDICTIONS_PATH = (
    METRICS_DIR / "final_test_predictions.csv"
)

TARGET_COLUMN = "Is_Fraud"

ID_COLUMN = "Transaction_ID"

FIGURES_DIR.mkdir(parents=True, exist_ok=True)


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


def verify_frozen_files(config):

    for name, record in (
        config["file_records"].items()
    ):

        path = BASE_DIR / record["path"]

        if not path.is_file():

            raise FileNotFoundError(
                f"Frozen file missing: {path}"
            )

        if path.stat().st_size != record["size_bytes"]:

            raise ValueError(
                f"Frozen file size changed: {path}"
            )

        actual_hash = calculate_sha256(path)

        if actual_hash != record["sha256"]:

            raise ValueError(
                f"Artifact checksum mismatch: {path}"
            )

        print(f"{name}: PASSED")


def verify_environment(config):

    current_versions = {
        "python": platform.python_version(),
        "tensorflow": tf.__version__,
        "keras": keras.__version__,
        "scikit_learn": sklearn.__version__,
        "numpy": np.__version__,
        "pandas": pd.__version__,
        "joblib": joblib.__version__,
    }

    for name, version in (
        current_versions.items()
    ):

        expected = config[
            "software_versions"
        ][name]

        if version != expected:

            raise ValueError(
                f"Environment mismatch for {name}: "
                f"{version} != {expected}"
            )

    print("\nSoftware Environment Verification: PASSED")


def save_plot(fig, filename):

    fig.tight_layout()

    fig.savefig(
        FIGURES_DIR / filename,
        dpi=200,
        bbox_inches="tight",
    )

    plt.close(fig)

    print(f"Saved: {filename}")


# --------------------------------------------------
# Dataset loading and verification
# --------------------------------------------------

def prepare_dataset(path, config):

    df = pd.read_csv(path)

    feature_names = config[
        "raw_input_features"
    ]

    required_columns = (
        feature_names
        + [TARGET_COLUMN, ID_COLUMN]
    )

    missing = set(required_columns) - set(
        df.columns
    )

    if missing:

        raise ValueError(
            f"Missing dataset columns: {missing}"
        )

    if len(df) != 1500:

        raise ValueError(
            f"Unexpected dataset size: {len(df)}"
        )

    if df[required_columns].isna().any().any():

        raise ValueError(
            "Missing values detected!"
        )

    if not df[ID_COLUMN].is_unique:

        raise ValueError(
            "Duplicate transaction IDs!"
        )

    if not df[TARGET_COLUMN].isin([0, 1]).all():

        raise ValueError(
            "Invalid target labels!"
        )

    X = df[feature_names].copy()

    y = df[TARGET_COLUMN].to_numpy(
        dtype=int
    )

    if np.sum(y == 1) != 117:

        raise ValueError(
            "Unexpected fraud record count!"
        )

    if np.sum(y == 0) != 1383:

        raise ValueError(
            "Unexpected legitimate record count!"
        )

    return df, X, y


# --------------------------------------------------
# Frozen inference pipeline
# --------------------------------------------------

def predict_probabilities(
    X,
    preprocessor,
    model,
    calibrator,
    config,
    score_to_logit,
):

    # Apply the existing fitted preprocessor.

    X_processed = preprocessor.transform(X)

    if hasattr(X_processed, "toarray"):

        X_processed = X_processed.toarray()

    X_processed = np.asarray(
        X_processed,
        dtype=np.float32,
    )

    expected_shape = (
        len(X),
        config["processed_feature_count"],
    )

    if X_processed.shape != expected_shape:

        raise ValueError(
            f"Unexpected processed shape: "
            f"{X_processed.shape}"
        )

    if not np.isfinite(X_processed).all():

        raise ValueError(
            "Invalid transformed input values!"
        )

    # Generate original ANN scores.

    raw_scores = model.predict(
        X_processed,
        verbose=0,
    ).reshape(-1)

    if not np.isfinite(raw_scores).all():

        raise ValueError(
            "Non-finite ANN scores!"
        )

    if not (
        (raw_scores >= 0)
        & (raw_scores <= 1)
    ).all():

        raise ValueError(
            "Invalid ANN score range!"
        )

    # Apply the same logit transformation
    # used during sigmoid calibration development.

    logits = np.asarray(
        score_to_logit(raw_scores)
    ).reshape(-1, 1)

    if not np.isfinite(logits).all():

        raise ValueError(
            "Invalid logit values!"
        )

    classes = np.asarray(
        calibrator.classes_
    )

    positive_index = np.where(
        classes == config["positive_class"]
    )[0]

    if len(positive_index) != 1:

        raise ValueError(
            "Could not identify fraud probability column!"
        )

    probabilities = calibrator.predict_proba(
        logits
    )[:, positive_index[0]]

    if not np.isfinite(probabilities).all():

        raise ValueError(
            "Invalid calibrated probabilities!"
        )

    if not (
        (probabilities >= 0)
        & (probabilities <= 1)
    ).all():

        raise ValueError(
            "Calibrated probability range error!"
        )

    return raw_scores, probabilities


# --------------------------------------------------
# Expected Calibration Error
# --------------------------------------------------

def calculate_ece(
    y_true,
    probabilities,
    n_bins=10,
):

    bins = np.linspace(
        0,
        1,
        n_bins + 1,
    )

    ece = 0.0

    for i in range(n_bins):

        lower = bins[i]
        upper = bins[i + 1]

        if i == n_bins - 1:

            mask = (
                (probabilities >= lower)
                & (probabilities <= upper)
            )

        else:

            mask = (
                (probabilities >= lower)
                & (probabilities < upper)
            )

        count = int(np.sum(mask))

        if count == 0:
            continue

        mean_probability = probabilities[
            mask
        ].mean()

        actual_fraud_rate = y_true[
            mask
        ].mean()

        ece += (
            count / len(y_true)
        ) * abs(
            mean_probability
            - actual_fraud_rate
        )

    return float(ece)


# --------------------------------------------------
# Evaluation metrics
# --------------------------------------------------

def evaluate(
    y_true,
    probabilities,
    threshold,
    config,
):

    predictions = (
        probabilities >= threshold
    ).astype(int)

    tn, fp, fn, tp = confusion_matrix(
        y_true,
        predictions,
        labels=[0, 1],
    ).ravel()

    fn_cost = config[
        "selection_policy"
    ]["false_negative_cost"]

    fp_cost = config[
        "selection_policy"
    ]["false_positive_cost"]

    total_cost = (
        fn * fn_cost
        + fp * fp_cost
    )

    baseline_cost = min(
        (tp + fn) * fn_cost,
        (tn + fp) * fp_cost,
    )

    recall = recall_score(
        y_true,
        predictions,
        zero_division=0,
    )

    specificity = tn / (tn + fp)

    metrics = {
        "Accuracy": float(
            accuracy_score(
                y_true,
                predictions,
            )
        ),
        "Precision": float(
            precision_score(
                y_true,
                predictions,
                zero_division=0,
            )
        ),
        "Recall": float(recall),
        "F1_Score": float(
            f1_score(
                y_true,
                predictions,
                zero_division=0,
            )
        ),
        "ROC_AUC": float(
            roc_auc_score(
                y_true,
                probabilities,
            )
        ),
        "Average_Precision": float(
            average_precision_score(
                y_true,
                probabilities,
            )
        ),
        "Brier_Score": float(
            brier_score_loss(
                y_true,
                probabilities,
            )
        ),
        "Log_Loss": float(
            log_loss(
                y_true,
                probabilities,
                labels=[0, 1],
            )
        ),
        "ECE": calculate_ece(
            y_true,
            probabilities,
        ),
        "True_Negatives": int(tn),
        "False_Positives": int(fp),
        "False_Negatives": int(fn),
        "True_Positives": int(tp),
        "Specificity": float(specificity),
        "Balanced_Accuracy": float(
            (recall + specificity) / 2
        ),
        "False_Positive_Rate": float(
            1 - specificity
        ),
        "False_Negative_Rate": float(
            1 - recall
        ),
        "Alert_Count": int(tp + fp),
        "Alert_Rate": float(
            (tp + fp) / len(y_true)
        ),
        "Total_Cost": float(total_cost),
        "Baseline_Cost": float(baseline_cost),
        "Cost_Savings": float(
            baseline_cost - total_cost
        ),
        "Cost_Reduction_Percent": float(
            100
            * (baseline_cost - total_cost)
            / baseline_cost
        ),
    }

    return metrics, predictions


# --------------------------------------------------
# Validation reproduction
# --------------------------------------------------

def verify_validation_reproduction(
    actual,
    expected,
):

    exact_metrics = [
        "True_Negatives",
        "False_Positives",
        "False_Negatives",
        "True_Positives",
    ]

    continuous_metrics = [
        "Accuracy",
        "Precision",
        "Recall",
        "F1_Score",
        "ROC_AUC",
        "Average_Precision",
        "Brier_Score",
        "Log_Loss",
    ]

    verification_rows = []

    for metric in (
        exact_metrics + continuous_metrics
    ):

        previous = expected[metric]
        reproduced = actual[metric]

        difference = (
            reproduced - previous
        )

        tolerance = (
            0
            if metric in exact_metrics
            else 0.00002
        )

        passed = np.isclose(
            previous,
            reproduced,
            atol=tolerance,
            rtol=0,
        )

        verification_rows.append({
            "Metric": metric,
            "Previous": previous,
            "Reproduced": reproduced,
            "Difference": difference,
            "Status": "PASSED" if passed else "FAILED",
        })

    report = pd.DataFrame(
        verification_rows
    )

    report.to_csv(
        METRICS_DIR
        / "final_validation_reproduction.csv",
        index=False,
    )

    print("\nValidation Reproduction Results:")

    print(
        report.round(8).to_string(
            index=False
        )
    )

    if not report["Status"].eq("PASSED").all():

        raise ValueError(
            "Validation reproduction failed. "
            "Test dataset will NOT be loaded."
        )

    print("\nEnd-to-end Validation Reproduction: PASSED")

    print("\n10-bin ECE Diagnostic:")

    print(
        f"Previous ECE: "
        f"{expected['ECE']:.6f}"
    )

    print(
        f"Reproduced ECE: "
        f"{actual['ECE']:.6f}"
    )

    if not np.isclose(
        expected["ECE"],
        actual["ECE"],
        atol=0.00002,
        rtol=0,
    ):

        print(
            "Note: ECE may differ because of "
            "calibration binning conventions."
        )


# --------------------------------------------------
# Generate evaluation charts
# --------------------------------------------------

def generate_charts(
    y_test,
    probabilities,
    predictions,
    validation_metrics,
    test_metrics,
):

    # Chart 20 - Independent test confusion matrix

    fig, ax = plt.subplots(
        figsize=(7, 6)
    )

    ConfusionMatrixDisplay.from_predictions(
        y_test,
        predictions,
        labels=[0, 1],
        display_labels=[
            "Legitimate",
            "Fraudulent",
        ],
        cmap="Blues",
        values_format="d",
        ax=ax,
        colorbar=False,
    )

    ax.set_title(
        "FraudShield AI - Test Confusion Matrix"
    )

    save_plot(
        fig,
        "20_final_test_confusion_matrix.png",
    )

    # Chart 21 - Test ROC curve

    fpr, tpr, _ = roc_curve(
        y_test,
        probabilities,
    )

    fig, ax = plt.subplots(
        figsize=(8, 6)
    )

    ax.plot(
        fpr,
        tpr,
        color="#2563EB",
        linewidth=2,
        label=(
            f"ROC-AUC = "
            f"{test_metrics['ROC_AUC']:.4f}"
        ),
    )

    ax.plot(
        [0, 1],
        [0, 1],
        linestyle="--",
        color="gray",
        label="Random Ranking",
    )

    ax.scatter(
        test_metrics["False_Positive_Rate"],
        test_metrics["Recall"],
        color="#DC2626",
        marker="o",
        label="Frozen Threshold",
        zorder=5,
    )

    ax.set_xlabel("False Positive Rate")
    ax.set_ylabel("True Positive Rate")
    ax.set_title("Independent Test ROC Curve")

    ax.legend()

    save_plot(
        fig,
        "21_final_test_roc_curve.png",
    )

    # Chart 22 - Test precision-recall curve

    precision, recall, _ = precision_recall_curve(
        y_test,
        probabilities,
    )

    fig, ax = plt.subplots(
        figsize=(8, 6)
    )

    ax.plot(
        recall,
        precision,
        color="#0D9488",
        linewidth=2,
        label=(
            f"AP = "
            f"{test_metrics['Average_Precision']:.4f}"
        ),
    )

    ax.axhline(
        y_test.mean(),
        linestyle="--",
        color="gray",
        label="Fraud Prevalence",
    )

    ax.scatter(
        test_metrics["Recall"],
        test_metrics["Precision"],
        color="#DC2626",
        label="Frozen Threshold",
        zorder=5,
    )

    ax.set_xlabel("Recall")
    ax.set_ylabel("Precision")

    ax.set_title(
        "Independent Test Precision-Recall Curve"
    )

    ax.legend()

    save_plot(
        fig,
        "22_final_test_precision_recall_curve.png",
    )

    # Chart 23 - Test calibration curve

    observed, predicted = calibration_curve(
        y_test,
        probabilities,
        n_bins=10,
        strategy="uniform",
    )

    fig, ax = plt.subplots(
        figsize=(7, 6)
    )

    ax.plot(
        [0, 1],
        [0, 1],
        linestyle="--",
        color="gray",
        label="Perfect Calibration",
    )

    ax.plot(
        predicted,
        observed,
        marker="o",
        color="#0D9488",
        label="FraudShield AI",
    )

    ax.set_xlabel("Mean Predicted Probability")
    ax.set_ylabel("Observed Fraud Frequency")

    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)

    ax.set_title(
        "Independent Test Calibration Curve"
    )

    ax.legend()

    save_plot(
        fig,
        "23_final_test_calibration_curve.png",
    )

    # Chart 24 - Validation vs test performance

    metric_names = [
        "Accuracy",
        "Precision",
        "Recall",
        "F1_Score",
        "ROC_AUC",
        "Average_Precision",
    ]

    comparison = pd.DataFrame({
        "Validation": [
            validation_metrics[metric]
            for metric in metric_names
        ],
        "Test": [
            test_metrics[metric]
            for metric in metric_names
        ],
    }, index=metric_names)

    ax = comparison.plot(
        kind="bar",
        figsize=(12, 6),
        color=[
            "#2563EB",
            "#0D9488",
        ],
    )

    ax.set_title(
        "Validation vs Independent Test Performance"
    )

    ax.set_ylabel("Performance Score")
    ax.set_ylim(0, 1)

    ax.tick_params(
        axis="x",
        rotation=15,
    )

    for container in ax.containers:

        ax.bar_label(
            container,
            fmt="%.3f",
            fontsize=8,
        )

    save_plot(
        ax.get_figure(),
        "24_final_validation_test_comparison.png",
    )


# --------------------------------------------------
# Main function
# --------------------------------------------------

def main():

    print("\nFraudShield AI - Independent Test Evaluation")
    print("=" * 75)

    # Protect existing independent test results.

    if (
        TEST_METRICS_PATH.exists()
        or TEST_PREDICTIONS_PATH.exists()
    ):

        raise FileExistsError(
            "Independent test results already exist. "
            "Existing results will not be overwritten."
        )

    config = load_json(CONFIG_PATH)

    if config["status"] != "frozen":

        raise ValueError(
            "Model configuration is not frozen!"
        )

    frozen_config_hash = calculate_sha256(
        CONFIG_PATH
    )

    print("\nFrozen Artifact Integrity Verification:")

    verify_frozen_files(config)

    verify_environment(config)

    # Import the original calibration transformation
    # after verifying the frozen calibration source.

    from src.models.ann.calibrate_ann import (
        score_to_logit,
        EPSILON,
    )

    expected_epsilon = float(
        config["calibration_metadata"]["epsilon"]
    )

    if not np.isclose(
        EPSILON,
        expected_epsilon,
        atol=0,
        rtol=0,
    ):

        raise ValueError(
            "Calibration epsilon mismatch!"
        )

    selected = config[
        "primary_candidate"
    ]

    threshold = float(
        config["primary_threshold"]
    )

    print("\nSelected Frozen Model:")

    print(f"Version: {config['model_version']}")
    print(f"Architecture: {selected['Base_Model']}")
    print(f"Calibration: {selected['Calibration']}")
    print(f"Threshold: {threshold:.10f}")

    # Load existing trained artifacts.

    model = keras.models.load_model(
        ARTIFACTS_DIR
        / selected["Model_Artifact"],
        compile=False,
    )

    preprocessor = joblib.load(
        ARTIFACTS_DIR
        / selected["Preprocessor_Artifact"]
    )

    calibrator = joblib.load(
        ARTIFACTS_DIR
        / selected["Calibrator_Artifact"]
    )

    print("\nFrozen Model Artifacts Loaded Successfully!")

    # --------------------------------------------------
    # Stage 1 - Reproduce validation results
    # --------------------------------------------------

    print("\n" + "=" * 75)
    print("STAGE 1 - VALIDATION PIPELINE VERIFICATION")
    print("=" * 75)

    validation_df, X_val, y_val = prepare_dataset(
        DATA_DIR / "validation.csv",
        config,
    )

    print(f"\nValidation Input Shape: {X_val.shape}")

    _, validation_probabilities = (
        predict_probabilities(
            X_val,
            preprocessor,
            model,
            calibrator,
            config,
            score_to_logit,
        )
    )

    validation_metrics, _ = evaluate(
        y_val,
        validation_probabilities,
        threshold,
        config,
    )

    verify_validation_reproduction(
        validation_metrics,
        config["validation_metrics"],
    )

    # Confirm the frozen files still match.

    verify_frozen_files(config)

    print("\nValidation verification completed.")
    print("Test evaluation is now authorized by the checks.")

    # --------------------------------------------------
    # Stage 2 - Independent test evaluation
    # --------------------------------------------------

    print("\n" + "=" * 75)
    print("STAGE 2 - INDEPENDENT TEST EVALUATION")
    print("=" * 75)

    # Test dataset is loaded only after validation passes.

    test_path = DATA_DIR / "test.csv"

    test_data_hash = calculate_sha256(test_path)

    test_df, X_test, y_test = prepare_dataset(
        test_path,
        config,
    )

    # Check dataset separation using transaction IDs.

    training_ids = set(
        pd.read_csv(
            DATA_DIR / "train.csv",
            usecols=[ID_COLUMN],
        )[ID_COLUMN]
    )

    validation_ids = set(
        validation_df[ID_COLUMN]
    )

    test_ids = set(
        test_df[ID_COLUMN]
    )

    if (
        training_ids & test_ids
        or validation_ids & test_ids
        or training_ids & validation_ids
    ):

        raise ValueError(
            "Dataset overlap detected!"
        )

    print("\nDataset Overlap Verification: PASSED")

    print(f"Test Input Shape: {X_test.shape}")
    print(f"Legitimate Transactions: {np.sum(y_test == 0)}")
    print(f"Fraudulent Transactions: {np.sum(y_test == 1)}")

    raw_scores, test_probabilities = (
        predict_probabilities(
            X_test,
            preprocessor,
            model,
            calibrator,
            config,
            score_to_logit,
        )
    )

    test_metrics, predictions = evaluate(
        y_test,
        test_probabilities,
        threshold,
        config,
    )

    print("\n" + "=" * 75)
    print("FINAL INDEPENDENT TEST PERFORMANCE")
    print("=" * 75)

    for metric in [
        "Accuracy",
        "Precision",
        "Recall",
        "F1_Score",
        "ROC_AUC",
        "Average_Precision",
        "Brier_Score",
        "Log_Loss",
        "ECE",
        "Specificity",
        "Balanced_Accuracy",
        "Alert_Rate",
    ]:

        print(
            f"{metric:22s}: "
            f"{test_metrics[metric]:.6f}"
        )

    print("\nClassification Report:")

    print(
        classification_report(
            y_test,
            predictions,
            labels=[0, 1],
            target_names=[
                "Legitimate",
                "Fraudulent",
            ],
            zero_division=0,
        )
    )

    matrix = confusion_matrix(
        y_test,
        predictions,
        labels=[0, 1],
    )

    print("\nTest Confusion Matrix:")

    print(matrix)

    print("\nFraud Detection Summary:")

    print(
        f"Fraud Detected: "
        f"{test_metrics['True_Positives']} / 117"
    )

    print(
        f"Fraud Missed: "
        f"{test_metrics['False_Negatives']}"
    )

    print(
        f"False Alerts: "
        f"{test_metrics['False_Positives']}"
    )

    print(
        f"Alert Rate: "
        f"{test_metrics['Alert_Rate'] * 100:.2f}%"
    )

    print("\nHypothetical Cost Analysis:")

    print(
        f"Total Cost: "
        f"{test_metrics['Total_Cost']:.0f} units"
    )

    print(
        f"Baseline Cost: "
        f"{test_metrics['Baseline_Cost']:.0f} units"
    )

    print(
        f"Cost Reduction: "
        f"{test_metrics['Cost_Reduction_Percent']:.2f}%"
    )

    # --------------------------------------------------
    # Stage 3 - Save independent test results
    # --------------------------------------------------

    test_summary = {
        "Model": selected["Base_Model"],
        "Family": selected["Family"],
        "Calibration": selected["Calibration"],
        "Strategy": selected["Strategy"],
        "Dataset": "test",
        "Model_Version": config["model_version"],
        "Threshold": threshold,
        "Samples": len(y_test),
        "ECE_Bins": 10,
        **test_metrics,
    }

    pd.DataFrame(
        [test_summary]
    ).to_csv(
        TEST_METRICS_PATH,
        index=False,
    )

    # Save individual predictions for error analysis.

    prediction_report = pd.DataFrame({
        "Transaction_ID": test_df[ID_COLUMN],
        "Actual_Class": y_test,
        "Raw_ANN_Score": raw_scores,
        "Fraud_Probability": test_probabilities,
        "Predicted_Class": predictions,
        "Decision_Threshold": threshold,
        "Correct_Prediction": (
            y_test == predictions
        ),
    })

    prediction_report["Prediction_Outcome"] = np.select(
        [
            (y_test == 0) & (predictions == 0),
            (y_test == 0) & (predictions == 1),
            (y_test == 1) & (predictions == 0),
            (y_test == 1) & (predictions == 1),
        ],
        [
            "True Negative",
            "False Positive",
            "False Negative",
            "True Positive",
        ],
        default="Unknown",
    )

    prediction_report.to_csv(
        TEST_PREDICTIONS_PATH,
        index=False,
    )

    # --------------------------------------------------
    # Validation vs test comparison
    # --------------------------------------------------

    comparison_rows = []

    for metric in [
        "Accuracy",
        "Precision",
        "Recall",
        "F1_Score",
        "ROC_AUC",
        "Average_Precision",
        "Brier_Score",
        "Log_Loss",
        "ECE",
        "Total_Cost",
        "Cost_Reduction_Percent",
    ]:

        validation_value = validation_metrics[
            metric
        ]

        test_value = test_metrics[metric]

        comparison_rows.append({
            "Metric": metric,
            "Validation": validation_value,
            "Test": test_value,
            "Difference_Test_Minus_Validation": (
                test_value - validation_value
            ),
        })

    comparison = pd.DataFrame(
        comparison_rows
    )

    comparison.to_csv(
        METRICS_DIR
        / "final_validation_test_comparison.csv",
        index=False,
    )

    print("\n" + "=" * 75)
    print("VALIDATION VS TEST COMPARISON")
    print("=" * 75)

    print(
        comparison.round(6)
        .to_string(index=False)
    )

    # --------------------------------------------------
    # Generate evaluation charts
    # --------------------------------------------------

    print("\nGenerating Final Test Charts...")

    generate_charts(
        y_test,
        test_probabilities,
        predictions,
        validation_metrics,
        test_metrics,
    )

    # --------------------------------------------------
    # Final integrity verification
    # --------------------------------------------------

    print("\nPost-Evaluation Integrity Verification:")

    verify_frozen_files(config)

    if calculate_sha256(
        CONFIG_PATH
    ) != frozen_config_hash:

        raise ValueError(
            "Frozen configuration changed!"
        )

    if calculate_sha256(
        test_path
    ) != test_data_hash:

        raise ValueError(
            "Test dataset changed during evaluation!"
        )

    if len(prediction_report) != 1500:

        raise ValueError(
            "Incorrect prediction count!"
        )

    # Save evaluation audit record.

    audit_record = {
        "project": "FraudShield AI",
        "model_version": config["model_version"],
        "candidate_id": config[
            "primary_candidate_id"
        ],
        "evaluation_status": "completed",
        "evaluated_at_utc": datetime.now(
            timezone.utc
        ).isoformat(),
        "dataset": "test",
        "test_dataset_sha256": test_data_hash,
        "frozen_config_sha256": frozen_config_hash,
        "threshold": threshold,
        "samples": len(y_test),
        "validation_reproduction": "passed",
        "artifact_integrity": "passed",
        "models_retrained": False,
        "threshold_modified": False,
        "test_metrics": test_metrics,
        "test_metrics_sha256": calculate_sha256(
            TEST_METRICS_PATH
        ),
        "test_predictions_sha256": calculate_sha256(
            TEST_PREDICTIONS_PATH
        ),
    }

    audit_path = (
        METRICS_DIR
        / "final_test_evaluation_audit.json"
    )

    with open(
        audit_path,
        "w",
        encoding="utf-8",
    ) as file:

        json.dump(
            audit_record,
            file,
            indent=4,
            allow_nan=False,
        )

    print("\n" + "=" * 75)
    print("INDEPENDENT TEST EVALUATION COMPLETED SUCCESSFULLY!")
    print("=" * 75)

    print("\nFinal Model Version: 1.0.0")
    print(f"Test Transactions Evaluated: {len(y_test)}")
    print(f"Predictions Saved: {len(prediction_report)}")

    print("\nGenerated CSV Reports: 4")
    print("Generated Charts: 5")
    print("Generated Audit JSON Reports: 1")

    print(f"\nReports saved at:\n{METRICS_DIR}")
    print(f"\nCharts saved at:\n{FIGURES_DIR}")

    print("\nValidation Reproduction: PASSED")
    print("Frozen Artifact Integrity: PASSED")
    print("Dataset Separation Verification: PASSED")

    print("\nNo models were retrained.")
    print("No thresholds were modified.")
    print("No frozen artifacts were changed.")
    print("Independent test results are finalized.")

    print("\nReady for final error analysis!")


if __name__ == "__main__":

    main()
    