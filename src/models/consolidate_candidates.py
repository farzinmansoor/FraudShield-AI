import json
from pathlib import Path

import numpy as np
import pandas as pd


# --------------------------------------------------
# Project paths
# --------------------------------------------------

BASE_DIR = Path(__file__).resolve().parents[2]

ARTIFACTS_DIR = BASE_DIR / "artifacts"
METRICS_DIR = BASE_DIR / "reports" / "metrics"

ML_DIR = METRICS_DIR / "optimization"
ANN_DIR = METRICS_DIR / "ann"

FINAL_METRICS_DIR = METRICS_DIR / "final"
FINAL_ARTIFACTS_DIR = ARTIFACTS_DIR / "final"

FINAL_METRICS_DIR.mkdir(parents=True, exist_ok=True)
FINAL_ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)


METRIC_COLUMNS = [
    "Accuracy",
    "Precision",
    "Recall",
    "F1_Score",
    "ROC_AUC",
    "Average_Precision",
    "True_Negatives",
    "False_Positives",
    "False_Negatives",
    "True_Positives",
]

CALIBRATION_METRICS = [
    "Brier_Score",
    "Log_Loss",
    "ECE",
]

STRATEGIES = {
    "default": ("Default", "default_threshold"),
    "optimized": ("F1 Optimized", "optimized_threshold"),
    "f1 optimized": ("F1 Optimized", "optimized_threshold"),
    "recall": ("Recall Oriented", "recall_threshold"),
    "recall oriented": ("Recall Oriented", "recall_threshold"),
}


# --------------------------------------------------
# Utility functions
# --------------------------------------------------

def load_json(path):
    with open(path, "r", encoding="utf-8") as file:
        return json.load(file)


def save_json(data, path):
    with open(path, "w", encoding="utf-8") as file:
        json.dump(data, file, indent=4, allow_nan=False)


def verify_artifact(relative_path):

    path = ARTIFACTS_DIR / relative_path

    if not path.is_file():
        raise FileNotFoundError(
            f"Artifact not found: {path}"
        )

    if path.stat().st_size == 0:
        raise ValueError(f"Empty artifact: {path}")

    return relative_path


def normalize_strategy(strategy):

    key = str(strategy).strip().lower()

    if key not in STRATEGIES:
        raise ValueError(
            f"Unknown threshold strategy: {strategy}"
        )

    return STRATEGIES[key]


def verify_threshold(csv_threshold, registry_threshold):

    if not np.isclose(
        float(csv_threshold),
        float(registry_threshold),
        atol=1e-6,
        rtol=0,
    ):
        raise ValueError(
            "CSV and registry thresholds do not match: "
            f"{csv_threshold} vs {registry_threshold}"
        )


def verify_validation_results(df):

    if "Dataset" in df.columns:
        if not df["Dataset"].str.lower().eq("validation").all():
            raise ValueError(
                "Non-validation records detected!"
            )

    required = METRIC_COLUMNS + CALIBRATION_METRICS

    missing = set(required) - set(df.columns)

    if missing:
        raise ValueError(f"Missing columns: {missing}")

    values = df[required].to_numpy(dtype=float)

    if not np.isfinite(values).all():
        raise ValueError("Invalid metric values detected!")

    legitimate = (
        df["True_Negatives"] + df["False_Positives"]
    )

    fraudulent = (
        df["True_Positives"] + df["False_Negatives"]
    )

    if not legitimate.eq(1383).all():
        raise ValueError("Incorrect legitimate sample count!")

    if not fraudulent.eq(117).all():
        raise ValueError("Incorrect fraud sample count!")

    bounded_metrics = [
        "Accuracy",
        "Precision",
        "Recall",
        "F1_Score",
        "ROC_AUC",
        "Average_Precision",
        "Brier_Score",
        "ECE",
    ]

    for metric in bounded_metrics:
        if not df[metric].between(0, 1).all():
            raise ValueError(f"Invalid {metric} values!")

    if (df["Log_Loss"] < 0).any():
        raise ValueError("Invalid Log Loss values!")


# --------------------------------------------------
# Consolidation
# --------------------------------------------------

def main():

    print("\nFraudShield AI - Candidate Consolidation")
    print("=" * 70)

    # Load validation reports

    ml_results = pd.read_csv(
        ML_DIR / "calibrated_threshold_comparison.csv"
    )

    ann_results = pd.read_csv(
        ANN_DIR / "ann_calibrated_threshold_comparison.csv"
    )

    # Load existing threshold registries

    ml_registry = load_json(
        ARTIFACTS_DIR / "calibrated_thresholds.json"
    )

    ann_registry = load_json(
        ARTIFACTS_DIR
        / "ann"
        / "ann_calibrated_thresholds.json"
    )

    print("\nTraditional ML:")
    print(f"Validation configurations: {len(ml_results)}")
    print(f"Registered models: {len(ml_registry)}")

    print("\nArtificial Neural Networks:")
    print(f"Validation configurations: {len(ann_results)}")
    print(f"Registered models: {len(ann_registry)}")

    # Validate input reports

    verify_validation_results(ml_results)
    verify_validation_results(ann_results)

    print("\nInput report validation: PASSED")

    unified_rows = []
    unified_registry = {}

    # --------------------------------------------------
    # Register a unified candidate
    # --------------------------------------------------

    def register_candidate(
        candidate_id,
        family,
        base_model,
        calibration,
        strategy,
        threshold,
        model_artifact,
        row,
        preprocessor=None,
        calibrator=None,
        epsilon=None,
    ):

        if candidate_id in unified_registry:
            raise ValueError(
                f"Duplicate candidate: {candidate_id}"
            )

        verify_artifact(model_artifact)

        if preprocessor:
            verify_artifact(preprocessor)

        if calibrator:
            verify_artifact(calibrator)

        threshold = float(threshold)

        if not np.isfinite(threshold):
            raise ValueError("Non-finite threshold!")

        if not 0 <= threshold <= 1:
            raise ValueError("Invalid probability threshold!")

        metrics = {
            metric: float(row[metric])
            for metric in METRIC_COLUMNS
            + CALIBRATION_METRICS
        }

        metadata = {
            "Candidate_ID": candidate_id,
            "Model": str(row["Model"]),
            "Family": family,
            "Base_Model": str(base_model),
            "Calibration": calibration,
            "Strategy": strategy,
            "Threshold": threshold,
            "Model_Artifact": model_artifact,
            "Preprocessor_Artifact": preprocessor,
            "Calibrator_Artifact": calibrator,
            "Score_Type": "calibrated_probability",
        }

        unified_rows.append({
            **metadata,
            "Dataset": "validation",
            **metrics,
        })

        unified_registry[candidate_id] = {
            **metadata,
            "Preprocessing": (
                "embedded_pipeline"
                if family == "Traditional ML"
                else "external_preprocessor"
            ),
            "Calibration_Implementation": (
                "embedded"
                if family == "Traditional ML"
                else "external_calibrator"
            ),
            "Epsilon": epsilon,
            "Prediction_Rule": "score >= threshold",
            "Validation_Metrics": metrics,
        }

    # --------------------------------------------------
    # Traditional ML candidates
    # --------------------------------------------------

    ml_artifact_lookup = {
        Path(entry["artifact"]).name: (key, entry)
        for key, entry in ml_registry.items()
    }

    for _, row in ml_results.iterrows():

        artifact_name = Path(row["Artifact"]).name

        if artifact_name not in ml_artifact_lookup:
            raise KeyError(
                f"Unregistered ML artifact: {artifact_name}"
            )

        registry_key, entry = ml_artifact_lookup[
            artifact_name
        ]

        strategy, threshold_key = normalize_strategy(
            row["Strategy"]
        )

        threshold = entry[threshold_key]

        verify_threshold(row["Threshold"], threshold)

        strategy_slug = strategy.lower().replace(" ", "_")

        candidate_id = (
            f"ml__{registry_key}__{strategy_slug}"
        )

        register_candidate(
            candidate_id=candidate_id,
            family="Traditional ML",
            base_model=entry["model_name"],
            calibration=str(
                entry["calibration_method"]
            ).title(),
            strategy=strategy,
            threshold=threshold,
            model_artifact=artifact_name,
            row=row,
        )

    print("\nTraditional ML consolidation: PASSED")

    # --------------------------------------------------
    # ANN candidates
    # --------------------------------------------------

    for _, row in ann_results.iterrows():

        registry_key = row["Registry_Key"]

        if registry_key not in ann_registry:
            raise KeyError(
                f"Unregistered ANN candidate: {registry_key}"
            )

        entry = ann_registry[registry_key]

        strategy, threshold_key = normalize_strategy(
            row["Strategy"]
        )

        threshold = entry[threshold_key]

        verify_threshold(row["Threshold"], threshold)

        strategy_slug = strategy.lower().replace(" ", "_")

        candidate_id = (
            f"ann__{registry_key}__{strategy_slug}"
        )

        model_artifact = (
            Path("ann") / entry["ann_artifact"]
        ).as_posix()

        calibrator_artifact = (
            Path("ann") / entry["calibrator_artifact"]
        ).as_posix()

        register_candidate(
            candidate_id=candidate_id,
            family="ANN",
            base_model=entry["model_name"],
            calibration=str(
                entry["calibration_method"]
            ).title(),
            strategy=strategy,
            threshold=threshold,
            model_artifact=model_artifact,
            preprocessor=entry["preprocessor"],
            calibrator=calibrator_artifact,
            epsilon=float(entry.get("epsilon", 1e-7)),
            row=row,
        )

    print("ANN consolidation: PASSED")

    # --------------------------------------------------
    # Unified deployment-candidate dataset
    # --------------------------------------------------

    comparison = pd.DataFrame(unified_rows)

    expected_count = len(ml_results) + len(ann_results)

    if len(comparison) != expected_count:
        raise ValueError("Incorrect candidate count!")

    if not comparison["Candidate_ID"].is_unique:
        raise ValueError("Duplicate candidate IDs!")

    if len(unified_registry) != expected_count:
        raise ValueError("Registry count mismatch!")

    strategy_counts = comparison.groupby(
        [
            "Family",
            "Model_Artifact",
            "Calibrator_Artifact",
        ],
        dropna=False,
    )["Strategy"].nunique()

    if not strategy_counts.eq(3).all():
        raise ValueError(
            "Incomplete threshold strategies detected!"
        )

    verify_validation_results(comparison)

    comparison = comparison.sort_values(
        ["Family", "Base_Model", "Calibration", "Strategy"]
    ).reset_index(drop=True)

    comparison_path = (
        FINAL_METRICS_DIR
        / "unified_candidate_comparison.csv"
    )

    comparison.to_csv(comparison_path, index=False)

    # Save candidate registry

    registry_path = (
        FINAL_ARTIFACTS_DIR
        / "unified_candidate_registry.json"
    )

    save_json(
        {
            "project": "FraudShield AI",
            "selection_status": "pending",
            "evaluation_dataset": "validation",
            "validation_samples": 1500,
            "total_candidates": len(comparison),
            "candidates": unified_registry,
        },
        registry_path,
    )

    # --------------------------------------------------
    # Preserve historical experimental results
    # --------------------------------------------------

    ml_history = pd.read_csv(
        ML_DIR / "complete_optimized_model_comparison.csv"
    )

    ann_history = pd.read_csv(
        ANN_DIR / "complete_ann_model_comparison.csv"
    )

    ml_history["Family"] = "Traditional ML"
    ann_history["Family"] = "ANN"

    historical_results = pd.concat(
        [ml_history, ann_history],
        ignore_index=True,
        sort=False,
    )

    history_path = (
        FINAL_METRICS_DIR
        / "all_experimental_validation_results.csv"
    )

    historical_results.to_csv(
        history_path,
        index=False,
    )

    # --------------------------------------------------
    # Candidate summary
    # --------------------------------------------------

    summary = comparison.groupby("Family").agg(
        Candidates=("Candidate_ID", "count"),
        Best_Accuracy=("Accuracy", "max"),
        Best_Precision=("Precision", "max"),
        Best_Recall=("Recall", "max"),
        Best_F1=("F1_Score", "max"),
        Best_ROC_AUC=("ROC_AUC", "max"),
        Best_AP=("Average_Precision", "max"),
        Lowest_Brier=("Brier_Score", "min"),
        Lowest_Log_Loss=("Log_Loss", "min"),
        Lowest_ECE=("ECE", "min"),
    ).reset_index()

    summary.to_csv(
        FINAL_METRICS_DIR / "candidate_family_summary.csv",
        index=False,
    )

    print("\n" + "=" * 70)
    print("UNIFIED CANDIDATE SUMMARY")
    print("=" * 70)

    print(summary.round(4).to_string(index=False))

    print("\nCandidate Distribution:")
    print(
        comparison.groupby(
            ["Family", "Calibration"]
        ).size()
    )

    print("\nThreshold Strategy Distribution:")
    print(
        comparison.groupby(
            ["Family", "Strategy"]
        ).size()
    )

    print("\nHistorical Experiment Records:")
    print(f"Traditional ML: {len(ml_history)}")
    print(f"ANN: {len(ann_history)}")
    print(f"Combined: {len(historical_results)}")

    print("\nArtifact Availability Checks: PASSED")
    print("Candidate ID Validation: PASSED")
    print("Threshold Consistency Checks: PASSED")
    print("Validation Sample Count Checks: PASSED")

    print("\n" + "=" * 70)
    print("Candidate consolidation completed successfully!")
    print("=" * 70)

    print(f"\nTotal Deployment Candidates: {len(comparison)}")
    print(f"Historical Records: {len(historical_results)}")

    print("\nGenerated CSV Reports: 3")
    print("Generated JSON Registries: 1")

    print(f"\nReports saved at:\n{FINAL_METRICS_DIR}")
    print(f"\nRegistry saved at:\n{registry_path}")

    print("\nExisting model artifacts remain unchanged.")
    print("No models were retrained.")
    print("Test dataset remains untouched.")
    print("Final model selection remains pending.")

    print("\nReady for final classification comparison!")


if __name__ == "__main__":
    main()