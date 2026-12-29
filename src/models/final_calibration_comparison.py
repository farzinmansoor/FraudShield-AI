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

FAMILY_COLORS = {
    "Traditional ML": "#2563EB",
    "ANN": "#0D9488",
}

CALIBRATION_METRICS = [
    "Brier_Score",
    "Log_Loss",
    "ECE",
]

RANKING_METRICS = [
    "ROC_AUC",
    "Average_Precision",
]

PROBABILITY_METRICS = (
    CALIBRATION_METRICS + RANKING_METRICS
)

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
        "Dataset",
        "Model_Artifact",
        "Calibrator_Artifact",
        "Score_Type",
    ] + PROBABILITY_METRICS

    missing = set(required) - set(df.columns)

    if missing:
        raise ValueError(
            f"Missing required columns: {missing}"
        )

    if not df["Candidate_ID"].is_unique:
        raise ValueError("Duplicate candidate IDs!")

    if not df["Dataset"].eq("validation").all():
        raise ValueError("Non-validation records detected!")

    if not df["Score_Type"].eq(
        "calibrated_probability"
    ).all():
        raise ValueError(
            "Uncalibrated score detected!"
        )

    values = df[PROBABILITY_METRICS].to_numpy(
        dtype=float
    )

    if not np.isfinite(values).all():
        raise ValueError(
            "Non-finite probability metrics detected!"
        )

    for metric in [
        "Brier_Score",
        "ECE",
        "ROC_AUC",
        "Average_Precision",
    ]:

        if not df[metric].between(0, 1).all():
            raise ValueError(f"Invalid {metric} values!")

    if (df["Log_Loss"] < 0).any():
        raise ValueError("Invalid Log Loss values!")

    print("\nInput validation checks passed!")


# --------------------------------------------------
# Remove repeated threshold configurations
# --------------------------------------------------

def unique_probability_models(df):

    group_columns = [
        "Family",
        "Model_Artifact",
        "Calibrator_Artifact",
    ]

    unique_rows = []

    for _, group in df.groupby(
        group_columns,
        dropna=False,
        sort=False,
    ):

        if len(group) != 3:
            raise ValueError(
                "Expected three threshold configurations!"
            )

        expected_strategies = {
            "Default",
            "F1 Optimized",
            "Recall Oriented",
        }

        if set(group["Strategy"]) != expected_strategies:
            raise ValueError(
                "Incomplete threshold strategy group!"
            )

        # Probability metrics must remain identical
        # across different classification thresholds.

        for metric in PROBABILITY_METRICS:

            values = group[metric].to_numpy(
                dtype=float
            )

            if not np.allclose(
                values,
                values[0],
                atol=1e-8,
                rtol=0,
            ):

                raise ValueError(
                    f"Threshold-dependent probability "
                    f"metric detected: {metric}"
                )

        default = group[
            group["Strategy"] == "Default"
        ].iloc[0]

        unique_rows.append(default.to_dict())

    result = pd.DataFrame(unique_rows)

    # Remove classification-threshold information

    result = result[
        [
            "Family",
            "Base_Model",
            "Calibration",
            "Model_Artifact",
            "Calibrator_Artifact",
            "Preprocessor_Artifact",
            "Score_Type",
            "Dataset",
        ] + PROBABILITY_METRICS
    ].copy()

    result["Probability_Model_ID"] = (
        result["Family"].astype(str)
        + "__"
        + result["Model_Artifact"].astype(str)
        + "__"
        + result["Calibrator_Artifact"].fillna(
            "embedded"
        ).astype(str)
    )

    if not result[
        "Probability_Model_ID"
    ].is_unique:

        raise ValueError(
            "Duplicate probability model IDs!"
        )

    return result


# --------------------------------------------------
# Visualizations
# --------------------------------------------------

def generate_charts(
    ranked,
    baseline_brier,
    baseline_log_loss,
    calibration_summary,
):

    plot_configurations = [
        (
            "Brier_Score",
            "Brier Score",
            "08_final_brier_score_comparison.png",
            baseline_brier,
        ),
        (
            "Log_Loss",
            "Log Loss",
            "09_final_log_loss_comparison.png",
            baseline_log_loss,
        ),
        (
            "ECE",
            "Expected Calibration Error",
            "10_final_ece_comparison.png",
            None,
        ),
    ]

    # Charts 8, 9 and 10

    for metric, label, filename, reference in (
        plot_configurations
    ):

        selected = (
            ranked.sort_values(metric)
            .head(15)
            .iloc[::-1]
        )

        fig, ax = plt.subplots(
            figsize=(13, 8)
        )

        ax.barh(
            selected["Display_Name"],
            selected[metric],
            color=selected["Family"].map(
                FAMILY_COLORS
            ),
        )

        ax.set_xlabel(label)
        ax.set_title(
            f"Top 15 Candidates by {label}"
        )

        right_limit = selected[metric].max()

        if reference is not None:

            ax.axvline(
                reference,
                linestyle="--",
                color="#DC2626",
                label="Constant probability baseline",
            )

            ax.legend()

            right_limit = max(
                right_limit,
                reference,
            )

        right_limit = max(
            float(right_limit),
            0.001,
        )

        ax.set_xlim(0, right_limit * 1.25)

        for i, value in enumerate(selected[metric]):

            ax.text(
                value + right_limit * 0.015,
                i,
                f"{value:.5f}",
                va="center",
            )

        save_plot(fig, filename)

    # Chart 11 - Calibration method comparison

    fig, axes = plt.subplots(
        1, 3,
        figsize=(15, 5),
    )

    for ax, metric in zip(
        axes,
        CALIBRATION_METRICS,
    ):

        pivot = calibration_summary.pivot(
            index="Calibration",
            columns="Family",
            values=f"Mean_{metric}",
        )

        pivot.plot(
            kind="bar",
            ax=ax,
            color=[
                FAMILY_COLORS[col]
                for col in pivot.columns
            ],
            legend=False,
        )

        ax.set_title(metric.replace("_", " "))
        ax.set_xlabel("")
        ax.tick_params(
            axis="x",
            rotation=0,
        )

        ax.margins(y=0.2)

        for container in ax.containers:

            ax.bar_label(
                container,
                fmt="%.4f",
                fontsize=8,
            )

    handles, labels = (
        axes[0].get_legend_handles_labels()
    )

    fig.legend(
        handles,
        labels,
        loc="upper center",
        ncol=2,
    )

    fig.suptitle(
        "Mean Calibration Error by Method and Family",
        y=1.08,
    )

    save_plot(
        fig,
        "11_final_calibration_method_comparison.png",
    )

    # Chart 12 - Calibration vs discrimination

    fig, ax = plt.subplots(
        figsize=(10, 7)
    )

    for family, color in FAMILY_COLORS.items():

        subset = ranked[
            ranked["Family"] == family
        ]

        ax.scatter(
            subset["Log_Loss"],
            subset["ROC_AUC"],
            color=color,
            s=70,
            alpha=0.75,
            label=family,
        )

    best = ranked.iloc[0]

    ax.scatter(
        best["Log_Loss"],
        best["ROC_AUC"],
        s=220,
        marker="*",
        color="#F59E0B",
        edgecolor="black",
        label="Lowest Log Loss",
        zorder=5,
    )

    ax.set_xlabel("Log Loss — Lower is Better")
    ax.set_ylabel("ROC-AUC — Higher is Better")

    ax.set_title(
        "Calibration vs Discrimination Performance"
    )

    ax.legend()
    ax.grid(alpha=0.2)

    save_plot(
        fig,
        "12_final_calibration_discrimination.png",
    )


# --------------------------------------------------
# Main function
# --------------------------------------------------

def main():

    print(
        "\nFraudShield AI - Final Calibration Comparison"
    )

    print("=" * 75)

    df = pd.read_csv(INPUT_PATH)

    print(
        f"\nOriginal Threshold Configurations: {len(df)}"
    )

    validate_input(df)

    models = unique_probability_models(df)

    print(
        f"\nUnique Calibrated Models: {len(models)}"
    )

    print(
        "Repeated Threshold Configurations Removed: "
        f"{len(df) - len(models)}"
    )

    print("\nModel Family Distribution:")
    print(models["Family"].value_counts())

    print("\nCalibration Method Distribution:")
    print(models["Calibration"].value_counts())

    print("\nThreshold Independence Checks: PASSED")

    # --------------------------------------------------
    # Constant probability baseline
    # --------------------------------------------------

    training_fraud_rate = 546 / 7000

    validation_fraud_rate = 117 / 1500

    p = training_fraud_rate
    q = validation_fraud_rate

    baseline_brier = (
        q * (1 - p) ** 2
        + (1 - q) * p ** 2
    )

    baseline_log_loss = -(
        q * np.log(p)
        + (1 - q) * np.log(1 - p)
    )

    print("\nConstant Probability Baseline:")

    print(f"Training Fraud Rate: {p:.4f}")
    print(f"Brier Score: {baseline_brier:.6f}")
    print(f"Log Loss: {baseline_log_loss:.6f}")

    # Brier skill score

    models["Brier_Skill_Score"] = (
        1
        - models["Brier_Score"] / baseline_brier
    )

    models["Log_Loss_Improvement_Percent"] = (
        100
        * (
            baseline_log_loss
            - models["Log_Loss"]
        )
        / baseline_log_loss
    )

    # --------------------------------------------------
    # Calibration leaderboard
    # --------------------------------------------------

    ranked = models.sort_values(
        [
            "Log_Loss",
            "Brier_Score",
            "ECE",
            "Average_Precision",
            "Probability_Model_ID",
        ],
        ascending=[
            True,
            True,
            True,
            False,
            True,
        ],
    ).reset_index(drop=True)

    ranked.insert(
        0,
        "Calibration_Rank",
        np.arange(1, len(ranked) + 1),
    )

    ranked["Brier_Rank"] = ranked[
        "Brier_Score"
    ].rank(
        method="min",
        ascending=True,
    ).astype(int)

    ranked["ECE_Rank"] = ranked[
        "ECE"
    ].rank(
        method="min",
        ascending=True,
    ).astype(int)

    ranked["Display_Name"] = (
        ranked["Base_Model"].astype(str)
        + " | "
        + ranked["Calibration"].astype(str)
    )

    ranked.to_csv(
        METRICS_DIR
        / "final_calibration_leaderboard.csv",
        index=False,
    )

    print("\n" + "=" * 75)
    print("TOP 15 CALIBRATED MODELS")
    print("=" * 75)

    display_cols = [
        "Calibration_Rank",
        "Family",
        "Base_Model",
        "Calibration",
        "Brier_Score",
        "Log_Loss",
        "ECE",
        "ROC_AUC",
        "Average_Precision",
        "Brier_Skill_Score",
    ]

    print(
        ranked[display_cols]
        .head(15)
        .round(5)
        .to_string(index=False)
    )

    # --------------------------------------------------
    # Best calibrated model per family
    # --------------------------------------------------

    family_best = ranked.groupby(
        "Family",
        sort=False,
    ).head(1)

    family_best.to_csv(
        METRICS_DIR
        / "final_best_calibration_per_family.csv",
        index=False,
    )

    print("\nBest Calibration per Model Family:")

    print(
        family_best[display_cols]
        .round(5)
        .to_string(index=False)
    )

    # --------------------------------------------------
    # Calibration method comparison
    # --------------------------------------------------

    calibration_summary = ranked.groupby(
        ["Family", "Calibration"]
    ).agg(
        Models=("Probability_Model_ID", "count"),
        Mean_Brier_Score=("Brier_Score", "mean"),
        Best_Brier_Score=("Brier_Score", "min"),
        Mean_Log_Loss=("Log_Loss", "mean"),
        Best_Log_Loss=("Log_Loss", "min"),
        Mean_ECE=("ECE", "mean"),
        Best_ECE=("ECE", "min"),
        Mean_ROC_AUC=("ROC_AUC", "mean"),
        Mean_AP=("Average_Precision", "mean"),
    ).reset_index()

    calibration_summary.to_csv(
        METRICS_DIR
        / "final_calibration_method_summary.csv",
        index=False,
    )

    print("\nSigmoid vs Isotonic Comparison:")

    print(
        calibration_summary.round(5)
        .to_string(index=False)
    )

    # --------------------------------------------------
    # Individual calibration metric leaders
    # --------------------------------------------------

    leaders = []

    for family, group in ranked.groupby("Family"):

        for metric in CALIBRATION_METRICS:

            best = group.loc[
                group[metric].idxmin()
            ]

            leaders.append({
                "Family": family,
                "Metric": metric,
                "Value": float(best[metric]),
                "Base_Model": best["Base_Model"],
                "Calibration": best["Calibration"],
                "Probability_Model_ID": (
                    best["Probability_Model_ID"]
                ),
            })

    leader_df = pd.DataFrame(leaders)

    leader_df.to_csv(
        METRICS_DIR
        / "final_calibration_metric_leaders.csv",
        index=False,
    )

    print("\nBest Individual Calibration Metrics:")

    print(
        leader_df[
            [
                "Family",
                "Metric",
                "Value",
                "Base_Model",
                "Calibration",
            ]
        ]
        .round(6)
        .to_string(index=False)
    )

    # --------------------------------------------------
    # Baseline comparison
    # --------------------------------------------------

    baseline_comparison = ranked[
        [
            "Probability_Model_ID",
            "Family",
            "Base_Model",
            "Calibration",
            "Brier_Score",
            "Log_Loss",
            "Brier_Skill_Score",
            "Log_Loss_Improvement_Percent",
        ]
    ].copy()

    baseline_comparison[
        "Baseline_Brier"
    ] = baseline_brier

    baseline_comparison[
        "Baseline_Log_Loss"
    ] = baseline_log_loss

    baseline_comparison[
        "Beats_Brier_Baseline"
    ] = (
        baseline_comparison["Brier_Score"]
        < baseline_brier
    )

    baseline_comparison[
        "Beats_Log_Loss_Baseline"
    ] = (
        baseline_comparison["Log_Loss"]
        < baseline_log_loss
    )

    baseline_comparison.to_csv(
        METRICS_DIR
        / "final_calibration_baseline_comparison.csv",
        index=False,
    )

    # --------------------------------------------------
    # Overall calibration leader
    # --------------------------------------------------

    best = ranked.iloc[0]

    print("\n" + "=" * 75)
    print("CURRENT CALIBRATION LEADER")
    print("=" * 75)

    print(f"\nFamily: {best['Family']}")
    print(f"Model: {best['Base_Model']}")
    print(f"Calibration: {best['Calibration']}")

    print(
        f"Brier Score: {best['Brier_Score']:.6f}"
    )

    print(
        f"Log Loss: {best['Log_Loss']:.6f}"
    )

    print(f"ECE: {best['ECE']:.6f}")

    print(f"ROC-AUC: {best['ROC_AUC']:.6f}")

    print(
        f"Average Precision: "
        f"{best['Average_Precision']:.6f}"
    )

    print(
        f"Brier Skill Score: "
        f"{best['Brier_Skill_Score']:.6f}"
    )

    print(
        f"Log Loss Improvement: "
        f"{best['Log_Loss_Improvement_Percent']:.2f}%"
    )

    print("\nModels Beating Baselines:")

    print(
        "Brier Score: "
        f"{baseline_comparison['Beats_Brier_Baseline'].sum()}"
        f" / {len(ranked)}"
    )

    print(
        "Log Loss: "
        f"{baseline_comparison['Beats_Log_Loss_Baseline'].sum()}"
        f" / {len(ranked)}"
    )

    # --------------------------------------------------
    # Generate charts
    # --------------------------------------------------

    print("\nGenerating Calibration Charts...")

    generate_charts(
        ranked,
        baseline_brier,
        baseline_log_loss,
        calibration_summary,
    )

    if len(ranked) * 3 != len(df):
        raise ValueError(
            "Probability model count verification failed!"
        )

    print("\n" + "=" * 75)
    print("Final probability calibration comparison completed!")
    print("=" * 75)

    print("\nAll model count verification checks passed!")

    print(
        f"Threshold Configurations: {len(df)}"
    )

    print(
        f"Unique Probability Models: {len(ranked)}"
    )

    print("\nGenerated CSV Reports: 5")
    print("Generated Charts: 5")

    print(f"\nReports saved at:\n{METRICS_DIR}")
    print(f"\nCharts saved at:\n{FIGURES_DIR}")

    print("\nExisting calibration artifacts remain unchanged.")
    print("No models or calibrators were retrained.")
    print("Test dataset remains untouched.")
    print("Final model selection remains pending.")

    print("\nReady for fraud detection cost analysis!")


if __name__ == "__main__":
    main()