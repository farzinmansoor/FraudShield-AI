import json
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt


# --------------------------------------------------
# Project paths
# --------------------------------------------------

BASE_DIR = Path(__file__).resolve().parents[2]

ARTIFACTS_DIR = BASE_DIR / "artifacts"

FINAL_ARTIFACTS_DIR = ARTIFACTS_DIR / "final"

METRICS_DIR = BASE_DIR / "reports" / "metrics" / "final"

FIGURES_DIR = BASE_DIR / "reports" / "figures" / "final"

FIGURES_DIR.mkdir(parents=True, exist_ok=True)

FN_COST = 10
FP_COST = 1

VALIDATION_SAMPLES = 1500
VALIDATION_FRAUD = 117
VALIDATION_LEGITIMATE = 1383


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


def verify_artifact(relative_path):

    if relative_path is None:
        return

    path = ARTIFACTS_DIR / relative_path

    if not path.is_file():
        raise FileNotFoundError(
            f"Artifact not found: {path}"
        )

    if path.stat().st_size == 0:
        raise ValueError(
            f"Empty artifact: {path}"
        )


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
# Candidate verification
# --------------------------------------------------

def verify_selected_candidate(row, registry_entry):

    if row["Candidate_ID"] != (
        registry_entry["Candidate_ID"]
    ):

        raise ValueError(
            "Candidate ID mismatch!"
        )

    if not np.isclose(
        row["Threshold"],
        registry_entry["Threshold"],
        atol=1e-8,
        rtol=0,
    ):

        raise ValueError(
            "Threshold mismatch!"
        )

    for field in [
        "Family",
        "Base_Model",
        "Calibration",
        "Strategy",
        "Model_Artifact",
        "Preprocessor_Artifact",
        "Calibrator_Artifact",
    ]:

        csv_value = row[field]

        if pd.isna(csv_value):
            csv_value = None

        if csv_value != registry_entry[field]:

            raise ValueError(
                f"Registry mismatch: {field}"
            )

    for metric, value in (
        registry_entry["Validation_Metrics"].items()
    ):

        if not np.isclose(
            float(row[metric]),
            float(value),
            atol=1e-8,
            rtol=0,
        ):

            raise ValueError(
                f"Metric mismatch: {metric}"
            )

    if (
        row["True_Positives"]
        + row["False_Negatives"]
        != VALIDATION_FRAUD
    ):

        raise ValueError(
            "Incorrect fraud sample count!"
        )

    if (
        row["True_Negatives"]
        + row["False_Positives"]
        != VALIDATION_LEGITIMATE
    ):

        raise ValueError(
            "Incorrect legitimate sample count!"
        )

    for key in [
        "Model_Artifact",
        "Preprocessor_Artifact",
        "Calibrator_Artifact",
    ]:

        verify_artifact(
            registry_entry[key]
        )


# --------------------------------------------------
# Main function
# --------------------------------------------------

def main():

    print("\nFraudShield AI - Final Model Selection")
    print("=" * 75)

    # Load previous validation results

    candidates = pd.read_csv(
        METRICS_DIR
        / "unified_candidate_comparison.csv"
    )

    classification = pd.read_csv(
        METRICS_DIR
        / "final_classification_leaderboard.csv"
    )

    calibration = pd.read_csv(
        METRICS_DIR
        / "final_calibration_leaderboard.csv"
    )

    cost = pd.read_csv(
        METRICS_DIR
        / "final_moderate_cost_leaderboard.csv"
    )

    registry = load_json(
        FINAL_ARTIFACTS_DIR
        / "unified_candidate_registry.json"
    )["candidates"]

    print(f"\nDeployment Candidates: {len(candidates)}")

    print(
        f"Calibrated Probability Models: "
        f"{len(calibration)}"
    )

    print(f"Registered Candidates: {len(registry)}")

    # --------------------------------------------------
    # Validate selection inputs
    # --------------------------------------------------

    expected_ids = set(
        candidates["Candidate_ID"]
    )

    if not candidates["Candidate_ID"].is_unique:
        raise ValueError(
            "Duplicate deployment candidates!"
        )

    if set(registry.keys()) != expected_ids:
        raise ValueError(
            "Candidate registry mismatch!"
        )

    if not classification[
        "Candidate_ID"
    ].is_unique:

        raise ValueError(
            "Duplicate classification candidates!"
        )

    if set(
        classification["Candidate_ID"]
    ) != expected_ids:

        raise ValueError(
            "Classification report mismatch!"
        )

    if not calibration[
        "Probability_Model_ID"
    ].is_unique:

        raise ValueError(
            "Duplicate calibrated models!"
        )

    if not cost["Candidate_ID"].is_unique:
        raise ValueError(
            "Duplicate cost report candidates!"
        )

    if set(
        cost["Candidate_ID"]
    ) != expected_ids:

        raise ValueError(
            "Cost analysis candidate mismatch!"
        )

    if not cost[
        "False_Negative_Cost"
    ].eq(FN_COST).all():

        raise ValueError(
            "Incorrect false-negative cost!"
        )

    if not cost[
        "False_Positive_Cost"
    ].eq(FP_COST).all():

        raise ValueError(
            "Incorrect false-positive cost!"
        )

    for table in [
        candidates,
        classification,
        calibration,
        cost,
    ]:

        if not table["Dataset"].eq(
            "validation"
        ).all():

            raise ValueError(
                "Non-validation records detected!"
            )

    print("\nInput Verification: PASSED")

    # --------------------------------------------------
    # Recalculate and verify costs
    # --------------------------------------------------

    cost["Verified_Total_Cost"] = (
        cost["False_Negatives"] * FN_COST
        + cost["False_Positives"] * FP_COST
    )

    if not np.allclose(
        cost["Total_Cost"],
        cost["Verified_Total_Cost"],
        atol=1e-8,
        rtol=0,
    ):

        raise ValueError(
            "Cost verification failed!"
        )

    print("Cost Verification: PASSED")

    # --------------------------------------------------
    # Final selection policy
    # --------------------------------------------------

    print("\nSelection Policy:")
    print("Primary Criterion: Lowest 10:1 Cost")
    print("Tie-breaker 1: Highest F1-Score")
    print("Tie-breaker 2: Lowest Log Loss")
    print("Tie-breaker 3: Candidate ID")

    ranked = cost.sort_values(
        [
            "Total_Cost",
            "F1_Score",
            "Log_Loss",
            "Candidate_ID",
        ],
        ascending=[
            True,
            False,
            True,
            True,
        ],
    ).reset_index(drop=True)

    selected = ranked.iloc[0]

    selected_id = selected["Candidate_ID"]

    selected_entry = registry[selected_id]

    best_constant_cost = min(
        VALIDATION_FRAUD * FN_COST,
        VALIDATION_LEGITIMATE * FP_COST,
    )

    if selected["Total_Cost"] >= best_constant_cost:

        raise ValueError(
            "Selected model does not beat "
            "the constant baseline!"
        )

    # Verify selected candidate and artifacts

    verify_selected_candidate(
        selected,
        selected_entry,
    )

    print("\nSelected Candidate Verification: PASSED")
    print("Artifact Availability Verification: PASSED")

    # --------------------------------------------------
    # Equal-cost candidate comparison
    # --------------------------------------------------

    tied = ranked[
        np.isclose(
            ranked["Total_Cost"],
            selected["Total_Cost"],
            atol=1e-8,
            rtol=0,
        )
    ].copy()

    print("\nMinimum-Cost Candidates:")

    print(
        tied[
            [
                "Family",
                "Base_Model",
                "Calibration",
                "Strategy",
                "Total_Cost",
                "F1_Score",
                "Log_Loss",
            ]
        ]
        .round(6)
        .to_string(index=False)
    )

    print(
        f"\nCandidates Tied on Minimum Cost: "
        f"{len(tied)}"
    )

    # --------------------------------------------------
    # Retrieve available operating modes
    # --------------------------------------------------

    same_model = candidates[
        (
            candidates["Family"]
            == selected["Family"]
        )
        & (
            candidates["Model_Artifact"]
            == selected["Model_Artifact"]
        )
        & (
            candidates["Calibrator_Artifact"]
            .fillna("")
            == (
                selected_entry[
                    "Calibrator_Artifact"
                ] or ""
            )
        )
    ].copy()

    expected_modes = {
        "Default",
        "F1 Optimized",
        "Recall Oriented",
    }

    if len(same_model) != len(expected_modes):
        raise ValueError(
            "Unexpected operating mode count!"
        )

    if set(same_model["Strategy"]) != expected_modes:
        raise ValueError(
            "Missing operating modes!"
        )

    for _, row in same_model.iterrows():

        entry = registry[row["Candidate_ID"]]

        verify_selected_candidate(
            row,
            entry,
        )

    same_model["Total_Cost"] = (
        same_model["False_Negatives"] * FN_COST
        + same_model["False_Positives"] * FP_COST
    )

    same_model["Cost_Reduction_Percent"] = (
        100
        * (
            best_constant_cost
            - same_model["Total_Cost"]
        )
        / best_constant_cost
    )

    same_model["Alert_Rate"] = (
        same_model["True_Positives"]
        + same_model["False_Positives"]
    ) / VALIDATION_SAMPLES

    same_model["Selected_Primary_Mode"] = (
        same_model["Candidate_ID"] == selected_id
    )

    mode_order = {
        "Default": 0,
        "F1 Optimized": 1,
        "Recall Oriented": 2,
    }

    same_model["Mode_Order"] = (
        same_model["Strategy"].map(mode_order)
    )

    same_model = same_model.sort_values(
        "Mode_Order"
    ).drop(columns="Mode_Order")

    same_model.to_csv(
        METRICS_DIR
        / "final_selected_model_operating_modes.csv",
        index=False,
    )

    print("\n" + "=" * 75)
    print("SELECTED MODEL OPERATING MODES")
    print("=" * 75)

    print(
        same_model[
            [
                "Strategy",
                "Threshold",
                "Accuracy",
                "Precision",
                "Recall",
                "F1_Score",
                "True_Positives",
                "False_Negatives",
                "False_Positives",
                "Total_Cost",
                "Alert_Rate",
            ]
        ]
        .round(4)
        .to_string(index=False)
    )

    # --------------------------------------------------
    # Compare with other model leaders
    # --------------------------------------------------

    classification_leader = classification.sort_values(
        [
            "F1_Score",
            "Average_Precision",
            "ROC_AUC",
        ],
        ascending=False,
    ).iloc[0]

    calibration_leader = calibration.sort_values(
        [
            "Log_Loss",
            "Brier_Score",
            "ECE",
        ]
    ).iloc[0]

    comparison_rows = []

    comparison_rows.append({
        "Category": "Classification Leader",
        "Family": classification_leader["Family"],
        "Base_Model": classification_leader["Base_Model"],
        "Calibration": classification_leader["Calibration"],
        "Strategy": classification_leader["Strategy"],
        "F1_Score": classification_leader["F1_Score"],
        "Recall": classification_leader["Recall"],
        "Log_Loss": classification_leader["Log_Loss"],
        "ROC_AUC": classification_leader["ROC_AUC"],
        "Total_Cost": (
            classification_leader["False_Negatives"]
            * FN_COST
            + classification_leader["False_Positives"]
            * FP_COST
        ),
    })

    comparison_rows.append({
        "Category": "Calibration Leader",
        "Family": calibration_leader["Family"],
        "Base_Model": calibration_leader["Base_Model"],
        "Calibration": calibration_leader["Calibration"],
        "Strategy": "Threshold Independent",
        "F1_Score": np.nan,
        "Recall": np.nan,
        "Log_Loss": calibration_leader["Log_Loss"],
        "ROC_AUC": calibration_leader["ROC_AUC"],
        "Total_Cost": np.nan,
    })

    comparison_rows.append({
        "Category": "Selected Final Model",
        "Family": selected["Family"],
        "Base_Model": selected["Base_Model"],
        "Calibration": selected["Calibration"],
        "Strategy": selected["Strategy"],
        "F1_Score": selected["F1_Score"],
        "Recall": selected["Recall"],
        "Log_Loss": selected["Log_Loss"],
        "ROC_AUC": selected["ROC_AUC"],
        "Total_Cost": selected["Total_Cost"],
    })

    comparison = pd.DataFrame(
        comparison_rows
    )

    comparison.to_csv(
        METRICS_DIR
        / "final_model_selection_comparison.csv",
        index=False,
    )

    print("\nSelection Comparison:")

    print(
        comparison.round(5).to_string(index=False)
    )

    # --------------------------------------------------
    # Generate selection configuration
    # --------------------------------------------------

    operating_modes = {}

    for _, row in same_model.iterrows():

        mode_key = (
            row["Strategy"]
            .lower()
            .replace(" ", "_")
        )

        operating_modes[mode_key] = {
            "candidate_id": row["Candidate_ID"],
            "threshold": float(row["Threshold"]),
            "validation_precision": (
                float(row["Precision"])
            ),
            "validation_recall": (
                float(row["Recall"])
            ),
            "validation_f1": (
                float(row["F1_Score"])
            ),
            "validation_alert_rate": (
                float(row["Alert_Rate"])
            ),
            "validation_cost": (
                float(row["Total_Cost"])
            ),
        }

    selection_config = {
        "project": "FraudShield AI",
        "selection_status": "selected_not_frozen",
        "selection_dataset": "validation",
        "test_dataset_used": False,
        "selection_policy": {
            "primary_criterion": "minimum_cost",
            "false_negative_cost": FN_COST,
            "false_positive_cost": FP_COST,
            "cost_type": "hypothetical_relative_units",
            "tie_breakers": [
                "highest_f1",
                "lowest_log_loss",
                "candidate_id",
            ],
        },
        "primary_candidate_id": selected_id,
        "primary_candidate": selected_entry,
        "operating_modes": operating_modes,
        "validation_cost": float(
            selected["Total_Cost"]
        ),
        "baseline_cost": float(
            best_constant_cost
        ),
        "validation_cost_reduction_percent": float(
            selected["Cost_Reduction_Percent"]
        ),
        "deployment_status": "educational_prototype",
        "independent_test_evaluation": "pending",
    }

    selection_path = (
        FINAL_ARTIFACTS_DIR
        / "final_model_selection.json"
    )

    save_json(
        selection_config,
        selection_path,
    )

    # Verify saved selection

    verified = load_json(selection_path)

    if verified[
        "primary_candidate_id"
    ] != selected_id:

        raise ValueError(
            "Saved selection verification failed!"
        )

    print("\nSaved Selection Verification: PASSED")

    # --------------------------------------------------
    # Selected model summary
    # --------------------------------------------------

    print("\n" + "=" * 75)
    print("SELECTED FRAUDSHIELD AI MODEL")
    print("=" * 75)

    print(f"\nFamily: {selected['Family']}")
    print(f"Model: {selected['Base_Model']}")

    print(
        f"Calibration: {selected['Calibration']}"
    )

    print(
        f"Primary Strategy: {selected['Strategy']}"
    )

    print(
        f"Decision Threshold: "
        f"{selected_entry['Threshold']:.10f}"
    )

    print("\nValidation Performance:")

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
    ]:

        print(
            f"{metric:20s}: "
            f"{selected[metric]:.6f}"
        )

    print("\nConfusion Matrix:")

    matrix = np.array([
        [
            selected["True_Negatives"],
            selected["False_Positives"],
        ],
        [
            selected["False_Negatives"],
            selected["True_Positives"],
        ],
    ], dtype=int)

    print(matrix)

    print(
        f"\nDetected Fraud: "
        f"{selected['True_Positives']:.0f}"
        f" / {VALIDATION_FRAUD}"
    )

    print(
        f"Missed Fraud: "
        f"{selected['False_Negatives']:.0f}"
    )

    print(
        f"False Alerts: "
        f"{selected['False_Positives']:.0f}"
    )

    print(
        f"\nSelected Model Cost: "
        f"{selected['Total_Cost']:.0f} units"
    )

    print(
        f"Cost Reduction: "
        f"{selected['Cost_Reduction_Percent']:.2f}%"
    )

    print("\nSelected Model Artifacts:")

    print(
        "Model:",
        selected_entry["Model_Artifact"],
    )

    print(
        "Preprocessor:",
        selected_entry["Preprocessor_Artifact"],
    )

    print(
        "Calibrator:",
        selected_entry["Calibrator_Artifact"],
    )

    # --------------------------------------------------
    # Visualization 18 - Operating mode performance
    # --------------------------------------------------

    fig, ax = plt.subplots(
        figsize=(11, 6)
    )

    performance = same_model.set_index(
        "Strategy"
    )[
        [
            "Precision",
            "Recall",
            "F1_Score",
        ]
    ]

    performance.plot(
        kind="bar",
        ax=ax,
        color=[
            "#2563EB",
            "#0D9488",
            "#F59E0B",
        ],
    )

    ax.set_title(
        "Selected Model Operating Mode Comparison"
    )

    ax.set_ylabel("Validation Score")

    ax.set_xlabel("")
    ax.set_ylim(0, 1)

    ax.tick_params(
        axis="x",
        rotation=0,
    )

    for container in ax.containers:

        ax.bar_label(
            container,
            fmt="%.3f",
            fontsize=8,
        )

    save_plot(
        fig,
        "18_final_selected_model_operating_modes.png",
    )

    # --------------------------------------------------
    # Visualization 19 - Operating mode cost
    # --------------------------------------------------

    fig, ax = plt.subplots(
        figsize=(10, 6)
    )

    colors = [
        "#16A34A"
        if primary
        else "#64748B"
        for primary
        in same_model["Selected_Primary_Mode"]
    ]

    bars = ax.bar(
        same_model["Strategy"],
        same_model["Total_Cost"],
        color=colors,
    )

    ax.bar_label(
        bars,
        fmt="%.0f",
    )

    ax.axhline(
        best_constant_cost,
        color="#DC2626",
        linestyle="--",
        label="Best Constant Baseline",
    )

    ax.set_title(
        "Selected Model Cost by Operating Mode"
    )

    ax.set_ylabel(
        "Hypothetical Cost Units"
    )

    ax.legend()
    ax.margins(y=0.15)

    save_plot(
        fig,
        "19_final_selected_model_cost_comparison.png",
    )

    print("\n" + "=" * 75)
    print("Final model selection completed successfully!")
    print("=" * 75)

    print("\nSelected Models: 1")
    print("Available Operating Modes: 3")
    print("Primary Operating Modes: 1")

    print("\nGenerated CSV Reports: 2")
    print("Generated Charts: 2")
    print("Generated Selection JSON Files: 1")

    print(
        f"\nSelection saved at:\n{selection_path}"
    )

    print("\nExisting artifacts remain unchanged.")
    print("No models were retrained.")
    print("Test dataset remains untouched.")
    print("Model configuration freezing remains pending.")

    print("\nReady for model configuration freezing!")


if __name__ == "__main__":
    main()