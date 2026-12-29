from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt


# --------------------------------------------------
# Project paths
# --------------------------------------------------

BASE_DIR = Path(__file__).resolve().parents[2]

METRICS_DIR = BASE_DIR / "reports" / "metrics" / "final"

FIGURES_DIR = BASE_DIR / "reports" / "figures" / "final"

FIGURES_DIR.mkdir(parents=True, exist_ok=True)

INPUT_PATH = (
    METRICS_DIR / "unified_candidate_comparison.csv"
)

TOTAL_SAMPLES = 1500
TOTAL_FRAUD = 117
TOTAL_LEGITIMATE = 1383

# Hypothetical relative cost scenarios

COST_SCENARIOS = {
    "Equal Cost": 1,
    "Low Fraud Cost": 5,
    "Moderate Fraud Cost": 10,
    "High Fraud Cost": 20,
    "Critical Fraud Cost": 50,
}

FALSE_POSITIVE_COST = 1

FAMILY_COLORS = {
    "Traditional ML": "#2563EB",
    "ANN": "#0D9488",
}

plt.rcParams.update({
    "figure.dpi": 120,
    "font.size": 10,
    "axes.spines.top": False,
    "axes.spines.right": False,
})


# --------------------------------------------------
# Utility functions
# --------------------------------------------------

def save_plot(fig, filename):

    path = FIGURES_DIR / filename

    fig.tight_layout()

    fig.savefig(
        path,
        dpi=200,
        bbox_inches="tight",
    )

    plt.close(fig)

    print(f"Saved: {filename}")


def validate_input(df):

    required = [
        "Candidate_ID",
        "Family",
        "Base_Model",
        "Calibration",
        "Strategy",
        "Threshold",
        "Dataset",
        "Precision",
        "Recall",
        "F1_Score",
        "ROC_AUC",
        "Average_Precision",
        "Log_Loss",
        "True_Positives",
        "True_Negatives",
        "False_Positives",
        "False_Negatives",
    ]

    missing = set(required) - set(df.columns)

    if missing:
        raise ValueError(
            f"Missing required columns: {missing}"
        )

    if not df["Candidate_ID"].is_unique:
        raise ValueError("Duplicate candidate IDs!")

    if not df["Dataset"].eq("validation").all():
        raise ValueError(
            "Non-validation dataset detected!"
        )

    counts = df[
        [
            "True_Positives",
            "True_Negatives",
            "False_Positives",
            "False_Negatives",
        ]
    ].to_numpy(dtype=float)

    if not np.isfinite(counts).all():
        raise ValueError(
            "Invalid confusion matrix values!"
        )

    if (counts < 0).any():
        raise ValueError(
            "Negative confusion matrix counts!"
        )

    if not np.equal(
        counts,
        np.floor(counts),
    ).all():

        raise ValueError(
            "Non-integer confusion matrix counts!"
        )

    positives = (
        df["True_Positives"]
        + df["False_Negatives"]
    )

    negatives = (
        df["True_Negatives"]
        + df["False_Positives"]
    )

    if not positives.eq(TOTAL_FRAUD).all():
        raise ValueError("Incorrect fraud count!")

    if not negatives.eq(TOTAL_LEGITIMATE).all():
        raise ValueError(
            "Incorrect legitimate count!"
        )

    print("\nInput Validation: PASSED")
    print("Confusion Matrix Validation: PASSED")
    print("Validation Dataset Verification: PASSED")


# --------------------------------------------------
# Cost calculation
# --------------------------------------------------

def calculate_cost(
    df,
    false_negative_cost,
    false_positive_cost,
):

    result = df.copy()

    result["False_Negative_Cost"] = (
        false_negative_cost
    )

    result["False_Positive_Cost"] = (
        false_positive_cost
    )

    result["Missed_Fraud_Cost"] = (
        result["False_Negatives"]
        * false_negative_cost
    )

    result["False_Alert_Cost"] = (
        result["False_Positives"]
        * false_positive_cost
    )

    result["Total_Cost"] = (
        result["Missed_Fraud_Cost"]
        + result["False_Alert_Cost"]
    )

    result["Cost_Per_Transaction"] = (
        result["Total_Cost"] / TOTAL_SAMPLES
    )

    # Baseline: classify everything as legitimate

    legitimate_baseline = (
        TOTAL_FRAUD * false_negative_cost
    )

    # Baseline: flag every transaction

    fraud_baseline = (
        TOTAL_LEGITIMATE * false_positive_cost
    )

    best_constant_baseline = min(
        legitimate_baseline,
        fraud_baseline,
    )

    result["All_Legitimate_Baseline_Cost"] = (
        legitimate_baseline
    )

    result["All_Fraud_Baseline_Cost"] = (
        fraud_baseline
    )

    result["Best_Constant_Baseline_Cost"] = (
        best_constant_baseline
    )

    result["Cost_Savings"] = (
        best_constant_baseline
        - result["Total_Cost"]
    )

    result["Cost_Reduction_Percent"] = (
        100
        * result["Cost_Savings"]
        / best_constant_baseline
    )

    result["Alert_Count"] = (
        result["True_Positives"]
        + result["False_Positives"]
    )

    result["Alert_Rate"] = (
        result["Alert_Count"] / TOTAL_SAMPLES
    )

    result["Beats_Best_Constant_Baseline"] = (
        result["Total_Cost"]
        < best_constant_baseline
    )

    result = result.sort_values(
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

    result["Cost_Rank"] = result[
        "Total_Cost"
    ].rank(
        method="min",
        ascending=True,
    ).astype(int)

    return result


# --------------------------------------------------
# Charts
# --------------------------------------------------

def generate_charts(
    scenario_summary,
    moderate_results,
    sensitivity,
    strategy_summary,
):

    # Chart 13 - Best family cost per scenario

    pivot = scenario_summary.pivot(
        index="Scenario",
        columns="Family",
        values="Total_Cost",
    )

    pivot = pivot.reindex(
        list(COST_SCENARIOS.keys())
    )

    ax = pivot.plot(
        kind="bar",
        figsize=(12, 6),
        color=[
            FAMILY_COLORS[col]
            for col in pivot.columns
        ],
    )

    baseline_costs = [
        min(
            TOTAL_FRAUD * ratio,
            TOTAL_LEGITIMATE * FALSE_POSITIVE_COST,
        )
        for ratio in COST_SCENARIOS.values()
    ]

    ax.plot(
        range(len(baseline_costs)),
        baseline_costs,
        color="#DC2626",
        marker="o",
        linestyle="--",
        label="Best Constant Baseline",
    )

    ax.set_title(
        "Minimum Candidate Cost by Scenario"
    )

    ax.set_ylabel("Hypothetical Cost Units")
    ax.set_xlabel("Cost Scenario")

    ax.tick_params(
        axis="x",
        rotation=15,
    )

    ax.legend()

    save_plot(
        ax.get_figure(),
        "13_final_cost_scenario_comparison.png",
    )

    # Chart 14 - Top 15 moderate cost candidates

    top_15 = moderate_results.head(
        15
    ).iloc[::-1].copy()

    top_15["Display_Name"] = (
        top_15["Base_Model"].astype(str)
        + " | "
        + top_15["Calibration"].astype(str)
        + " | "
        + top_15["Strategy"].astype(str)
    )

    fig, ax = plt.subplots(
        figsize=(15, 9)
    )

    ax.barh(
        top_15["Display_Name"],
        top_15["Total_Cost"],
        color=top_15["Family"].map(
            FAMILY_COLORS
        ),
    )

    ax.set_title(
        "Top 15 Candidates — 10:1 Cost Scenario"
    )

    ax.set_xlabel("Total Cost Units")

    maximum = top_15["Total_Cost"].max()

    ax.set_xlim(0, maximum * 1.2)

    for i, value in enumerate(
        top_15["Total_Cost"]
    ):

        ax.text(
            value + maximum * 0.015,
            i,
            f"{value:.0f}",
            va="center",
        )

    save_plot(
        fig,
        "14_final_moderate_cost_leaderboard.png",
    )

    # Chart 15 - Sensitivity to cost ratio

    fig, ax = plt.subplots(
        figsize=(12, 6)
    )

    for family, color in FAMILY_COLORS.items():

        subset = sensitivity[
            sensitivity["Family"] == family
        ].sort_values("Cost_Ratio")

        ax.plot(
            subset["Cost_Ratio"],
            subset["Minimum_Cost"],
            color=color,
            linewidth=2,
            label=family,
        )

    baseline = sensitivity.drop_duplicates(
        "Cost_Ratio"
    ).sort_values("Cost_Ratio")

    ax.plot(
        baseline["Cost_Ratio"],
        baseline["Best_Constant_Baseline_Cost"],
        linestyle="--",
        color="#DC2626",
        label="Best Constant Baseline",
    )

    ax.set_title(
        "Cost Sensitivity Analysis"
    )

    ax.set_xlabel(
        "Missed Fraud Cost / False Alert Cost"
    )

    ax.set_ylabel("Minimum Cost Units")

    ax.legend()
    ax.grid(alpha=0.2)

    save_plot(
        fig,
        "15_final_cost_sensitivity.png",
    )

    # Chart 16 - Fraud cost and false alert cost

    family_best = moderate_results.groupby(
        "Family",
        sort=False,
    ).head(1)

    composition = family_best.set_index(
        "Family"
    )[
        [
            "Missed_Fraud_Cost",
            "False_Alert_Cost",
        ]
    ]

    ax = composition.plot(
        kind="bar",
        stacked=True,
        figsize=(9, 6),
        color=["#DC2626", "#F59E0B"],
    )

    ax.set_title(
        "Cost Composition — 10:1 Scenario"
    )

    ax.set_ylabel("Hypothetical Cost Units")
    ax.set_xlabel("")

    ax.tick_params(
        axis="x",
        rotation=0,
    )

    ax.legend(
        [
            "Missed Fraud Cost",
            "False Alert Cost",
        ]
    )

    for container in ax.containers:

        ax.bar_label(
            container,
            fmt="%.0f",
            label_type="center",
            color="white",
        )

    save_plot(
        ax.get_figure(),
        "16_final_cost_composition.png",
    )

    # Chart 17 - Threshold strategy costs

    selected = strategy_summary[
        strategy_summary["Scenario"]
        == "Moderate Fraud Cost"
    ]

    pivot = selected.pivot(
        index="Strategy",
        columns="Family",
        values="Minimum_Cost",
    )

    ax = pivot.plot(
        kind="bar",
        figsize=(10, 6),
        color=[
            FAMILY_COLORS[col]
            for col in pivot.columns
        ],
    )

    ax.set_title(
        "Threshold Strategy Cost — 10:1 Scenario"
    )

    ax.set_ylabel("Minimum Cost Units")
    ax.set_xlabel("Threshold Strategy")

    ax.tick_params(
        axis="x",
        rotation=0,
    )

    ax.margins(y=0.15)

    for container in ax.containers:

        ax.bar_label(
            container,
            fmt="%.0f",
        )

    save_plot(
        ax.get_figure(),
        "17_final_threshold_cost_comparison.png",
    )


# --------------------------------------------------
# Main function
# --------------------------------------------------

def main():

    print("\nFraudShield AI - Fraud Detection Cost Analysis")
    print("=" * 75)

    df = pd.read_csv(INPUT_PATH)

    print(f"\nTotal Candidates: {len(df)}")
    print(f"Validation Samples: {TOTAL_SAMPLES}")
    print(f"Fraudulent Transactions: {TOTAL_FRAUD}")
    print(f"Legitimate Transactions: {TOTAL_LEGITIMATE}")

    validate_input(df)

    print("\nCost Scenarios:")

    for name, ratio in COST_SCENARIOS.items():

        print(
            f"{name}: FN = {ratio}, "
            f"FP = {FALSE_POSITIVE_COST}"
        )

    all_results = []

    # Evaluate all candidate configurations

    for scenario, ratio in COST_SCENARIOS.items():

        results = calculate_cost(
            df,
            false_negative_cost=ratio,
            false_positive_cost=FALSE_POSITIVE_COST,
        )

        results["Scenario"] = scenario

        all_results.append(results)

    cost_results = pd.concat(
        all_results,
        ignore_index=True,
    )

    expected_count = (
        len(df) * len(COST_SCENARIOS)
    )

    if len(cost_results) != expected_count:
        raise ValueError(
            "Incorrect cost evaluation count!"
        )

    cost_results.to_csv(
        METRICS_DIR
        / "final_cost_analysis_results.csv",
        index=False,
    )

    # --------------------------------------------------
    # Scenario winners
    # --------------------------------------------------

    scenario_winners = cost_results.groupby(
        "Scenario",
        sort=False,
    ).head(1).copy()

    scenario_winners.to_csv(
        METRICS_DIR
        / "final_cost_scenario_winners.csv",
        index=False,
    )

    print("\n" + "=" * 75)
    print("BEST CANDIDATE PER COST SCENARIO")
    print("=" * 75)

    display_columns = [
        "Scenario",
        "Family",
        "Base_Model",
        "Calibration",
        "Strategy",
        "Recall",
        "F1_Score",
        "Total_Cost",
        "Cost_Reduction_Percent",
    ]

    print(
        scenario_winners[display_columns]
        .round(4)
        .to_string(index=False)
    )

    # --------------------------------------------------
    # Best family per scenario
    # --------------------------------------------------

    scenario_summary = cost_results.groupby(
        [
            "Scenario",
            "Family",
        ],
        sort=False,
    ).head(1).copy()

    scenario_summary.to_csv(
        METRICS_DIR
        / "final_cost_family_comparison.csv",
        index=False,
    )

    print("\nBest Traditional ML and ANN by Scenario:")

    print(
        scenario_summary[display_columns]
        .round(4)
        .to_string(index=False)
    )

    # --------------------------------------------------
    # Main illustrative 10:1 scenario
    # --------------------------------------------------

    moderate_results = cost_results[
        cost_results["Scenario"]
        == "Moderate Fraud Cost"
    ].copy()

    moderate_results.to_csv(
        METRICS_DIR
        / "final_moderate_cost_leaderboard.csv",
        index=False,
    )

    print("\n" + "=" * 75)
    print("TOP 10 CANDIDATES - 10:1 COST SCENARIO")
    print("=" * 75)

    moderate_columns = [
        "Cost_Rank",
        "Family",
        "Base_Model",
        "Calibration",
        "Strategy",
        "True_Positives",
        "False_Negatives",
        "False_Positives",
        "Total_Cost",
        "Recall",
        "F1_Score",
    ]

    print(
        moderate_results[moderate_columns]
        .head(10)
        .round(4)
        .to_string(index=False)
    )

    best = moderate_results.iloc[0]

    print("\nCurrent Moderate Cost Leader:")

    print(f"Family: {best['Family']}")
    print(f"Model: {best['Base_Model']}")
    print(f"Calibration: {best['Calibration']}")
    print(f"Strategy: {best['Strategy']}")
    print(f"Threshold: {best['Threshold']:.8f}")

    print(f"\nPrecision: {best['Precision']:.4f}")
    print(f"Recall: {best['Recall']:.4f}")
    print(f"F1-Score: {best['F1_Score']:.4f}")

    print(
        f"\nFraud Detected: "
        f"{best['True_Positives']:.0f}"
    )

    print(
        f"Fraud Missed: "
        f"{best['False_Negatives']:.0f}"
    )

    print(
        f"False Alerts: "
        f"{best['False_Positives']:.0f}"
    )

    print(
        f"Alert Rate: "
        f"{best['Alert_Rate'] * 100:.2f}%"
    )

    print(
        f"\nTotal Cost: "
        f"{best['Total_Cost']:.0f} units"
    )

    print(
        f"Best Constant Baseline Cost: "
        f"{best['Best_Constant_Baseline_Cost']:.0f} units"
    )

    print(
        f"Cost Savings: "
        f"{best['Cost_Savings']:.0f} units"
    )

    print(
        f"Cost Reduction: "
        f"{best['Cost_Reduction_Percent']:.2f}%"
    )

    # --------------------------------------------------
    # Threshold strategy comparison
    # --------------------------------------------------

    strategy_summary = cost_results.groupby(
        [
            "Scenario",
            "Family",
            "Strategy",
        ]
    ).agg(
        Minimum_Cost=("Total_Cost", "min"),
        Mean_Cost=("Total_Cost", "mean"),
        Mean_Recall=("Recall", "mean"),
        Mean_F1=("F1_Score", "mean"),
        Mean_Alert_Rate=("Alert_Rate", "mean"),
    ).reset_index()

    strategy_summary.to_csv(
        METRICS_DIR
        / "final_threshold_cost_summary.csv",
        index=False,
    )

    print("\nThreshold Costs - Moderate Scenario:")

    print(
        strategy_summary[
            strategy_summary["Scenario"]
            == "Moderate Fraud Cost"
        ]
        .round(4)
        .to_string(index=False)
    )

    # --------------------------------------------------
    # Cost sensitivity - ratios from 1 to 50
    # --------------------------------------------------

    sensitivity_rows = []

    for ratio in range(1, 51):

        results = calculate_cost(
            df,
            false_negative_cost=ratio,
            false_positive_cost=FALSE_POSITIVE_COST,
        )

        best_per_family = results.groupby(
            "Family",
            sort=False,
        ).head(1)

        for _, row in best_per_family.iterrows():

            sensitivity_rows.append({
                "Cost_Ratio": ratio,
                "Family": row["Family"],
                "Candidate_ID": row["Candidate_ID"],
                "Base_Model": row["Base_Model"],
                "Calibration": row["Calibration"],
                "Strategy": row["Strategy"],
                "Threshold": row["Threshold"],
                "Minimum_Cost": row["Total_Cost"],
                "Recall": row["Recall"],
                "F1_Score": row["F1_Score"],
                "Alert_Rate": row["Alert_Rate"],
                "Best_Constant_Baseline_Cost": (
                    row["Best_Constant_Baseline_Cost"]
                ),
                "Cost_Reduction_Percent": (
                    row["Cost_Reduction_Percent"]
                ),
            })

    sensitivity = pd.DataFrame(
        sensitivity_rows
    )

    sensitivity.to_csv(
        METRICS_DIR
        / "final_cost_sensitivity_analysis.csv",
        index=False,
    )

    # --------------------------------------------------
    # Verification
    # --------------------------------------------------

    calculated_costs = (
        cost_results["False_Negatives"]
        * cost_results["False_Negative_Cost"]
        + cost_results["False_Positives"]
        * cost_results["False_Positive_Cost"]
    )

    if not np.allclose(
        calculated_costs,
        cost_results["Total_Cost"],
    ):

        raise ValueError(
            "Cost calculation verification failed!"
        )

    if len(sensitivity) != (
        50 * df["Family"].nunique()
    ):

        raise ValueError(
            "Sensitivity analysis count mismatch!"
        )

    print("\nSensitivity Analysis:")

    print("Cost Ratios Evaluated: 50")
    print(f"Family-Level Results: {len(sensitivity)}")

    print("\nCost Calculation Verification: PASSED")
    print("Sensitivity Analysis Verification: PASSED")

    # --------------------------------------------------
    # Generate charts
    # --------------------------------------------------

    print("\nGenerating Cost Analysis Charts...")

    generate_charts(
        scenario_summary,
        moderate_results,
        sensitivity,
        strategy_summary,
    )

    print("\n" + "=" * 75)
    print("Fraud detection cost analysis completed successfully!")
    print("=" * 75)

    print(f"\nCandidates Evaluated: {len(df)}")
    print(f"Cost Scenarios: {len(COST_SCENARIOS)}")
    print(f"Scenario Evaluations: {len(cost_results)}")
    print("Sensitivity Cost Ratios: 50")

    print("\nGenerated CSV Reports: 6")
    print("Generated Charts: 5")

    print(f"\nReports saved at:\n{METRICS_DIR}")
    print(f"\nCharts saved at:\n{FIGURES_DIR}")

    print("\nCost assumptions are hypothetical.")
    print("Existing thresholds were not modified.")
    print("No models were retrained.")
    print("Test dataset remains untouched.")
    print("Final model selection remains pending.")

    print("\nReady for final model selection!")


if __name__ == "__main__":
    main()