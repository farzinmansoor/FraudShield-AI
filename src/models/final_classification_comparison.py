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

METRICS = [
    "Accuracy",
    "Precision",
    "Recall",
    "F1_Score",
    "ROC_AUC",
    "Average_Precision",
]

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


def rank_candidates(df):

    ranked = df.sort_values(
        [
            "F1_Score",
            "Average_Precision",
            "ROC_AUC",
            "Recall",
            "Candidate_ID",
        ],
        ascending=[
            False,
            False,
            False,
            False,
            True,
        ],
    ).reset_index(drop=True)

    ranked.insert(
        0,
        "F1_Rank",
        ranked["F1_Score"].rank(
            method="min",
            ascending=False,
        ).astype(int),
    )

    return ranked


def validate_results(df):

    required_columns = [
        "Candidate_ID",
        "Family",
        "Base_Model",
        "Calibration",
        "Strategy",
        "Threshold",
        "Dataset",
        "True_Positives",
        "True_Negatives",
        "False_Positives",
        "False_Negatives",
    ] + METRICS

    missing = set(required_columns) - set(df.columns)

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

    if not np.isfinite(
        df[METRICS].to_numpy(dtype=float)
    ).all():

        raise ValueError(
            "Invalid classification metric values!"
        )

    for metric in METRICS:
        if not df[metric].between(0, 1).all():
            raise ValueError(f"Invalid metric: {metric}")

    tp = df["True_Positives"].to_numpy()
    tn = df["True_Negatives"].to_numpy()
    fp = df["False_Positives"].to_numpy()
    fn = df["False_Negatives"].to_numpy()

    if not np.all(tp + fn == 117):
        raise ValueError("Incorrect fraud sample count!")

    if not np.all(tn + fp == 1383):
        raise ValueError(
            "Incorrect legitimate sample count!"
        )

    # Recalculate metrics from confusion matrices

    accuracy = (tp + tn) / (tp + tn + fp + fn)

    precision = np.divide(
        tp,
        tp + fp,
        out=np.zeros_like(tp, dtype=float),
        where=(tp + fp) != 0,
    )

    recall = tp / (tp + fn)

    f1 = np.divide(
        2 * tp,
        2 * tp + fp + fn,
        out=np.zeros_like(tp, dtype=float),
        where=(2 * tp + fp + fn) != 0,
    )

    calculated_metrics = {
        "Accuracy": accuracy,
        "Precision": precision,
        "Recall": recall,
        "F1_Score": f1,
    }

    for metric, calculated in calculated_metrics.items():

        if not np.allclose(
            df[metric].to_numpy(),
            calculated,
            atol=0.0001,
            rtol=0,
        ):
            raise ValueError(
                f"Metric verification failed: {metric}"
            )

    print("\nAll input validation checks passed!")
    print("Confusion matrix verification: PASSED")
    print("Classification metric verification: PASSED")


# --------------------------------------------------
# Pareto frontier
# --------------------------------------------------

def find_pareto_candidates(df):

    values = df[
        ["Precision", "Recall"]
    ].to_numpy()

    pareto_mask = np.ones(
        len(df),
        dtype=bool,
    )

    for i, current in enumerate(values):

        greater_or_equal = np.all(
            values >= current,
            axis=1,
        )

        strictly_greater = np.any(
            values > current,
            axis=1,
        )

        dominated = np.any(
            greater_or_equal & strictly_greater
        )

        pareto_mask[i] = not dominated

    return df.loc[pareto_mask].copy()


# --------------------------------------------------
# Visualization functions
# --------------------------------------------------

def generate_visualizations(
    ranked,
    family_best,
    family_metrics,
    strategy_summary,
    pareto,
):

    top_15 = ranked.head(15).iloc[::-1].copy()

    # Chart 1 - Top 15 candidates

    fig, ax = plt.subplots(figsize=(15, 9))

    ax.barh(
        top_15["Display_Name"],
        top_15["F1_Score"],
        color=top_15["Family"].map(FAMILY_COLORS),
    )

    ax.set_xlabel("Validation F1-Score")
    ax.set_title("Top 15 FraudShield AI Candidates")

    ax.set_xlim(0, 1)

    for i, value in enumerate(top_15["F1_Score"]):
        ax.text(value + 0.01, i, f"{value:.4f}", va="center")

    save_plot(fig, "01_final_top_15_f1.png")

    # Chart 2 - Best individual family metrics

    metrics = [
        "Accuracy",
        "Precision",
        "Recall",
        "F1_Score",
        "ROC_AUC",
        "Average_Precision",
    ]

    fig, ax = plt.subplots(figsize=(12, 6))

    x = np.arange(len(metrics))
    width = 0.35

    for i, family in enumerate(FAMILY_COLORS):

        values = (
            family_metrics[
                family_metrics["Family"] == family
            ]
            .set_index("Metric")
            .loc[metrics, "Value"]
            .to_numpy()
        )

        bars = ax.bar(
            x + (i - 0.5) * width,
            values,
            width,
            label=family,
            color=FAMILY_COLORS[family],
        )

        ax.bar_label(
            bars,
            fmt="%.3f",
            fontsize=8,
        )

    ax.set_xticks(x)
    ax.set_xticklabels(metrics, rotation=15)

    ax.set_ylim(0, 1.1)
    ax.set_ylabel("Validation score")

    ax.set_title(
        "Best Individual Metrics by Model Family"
    )

    ax.legend()

    save_plot(
        fig,
        "02_final_family_metric_comparison.png",
    )

    # Chart 3 - Precision/recall Pareto frontier

    fig, ax = plt.subplots(figsize=(10, 7))

    for family, color in FAMILY_COLORS.items():

        subset = ranked[ranked["Family"] == family]

        ax.scatter(
            subset["Recall"],
            subset["Precision"],
            color=color,
            alpha=0.65,
            label=family,
            s=45,
        )

    frontier = (
        pareto[["Recall", "Precision"]]
        .drop_duplicates()
        .sort_values("Recall")
    )

    ax.plot(
        frontier["Recall"],
        frontier["Precision"],
        color="#DC2626",
        linestyle="--",
        marker="o",
        label="Pareto frontier",
    )

    ax.set_xlabel("Fraud Recall")
    ax.set_ylabel("Fraud Precision")

    ax.set_title("Precision-Recall Trade-off")

    ax.set_xlim(0, 1.02)
    ax.set_ylim(0, 1.02)

    ax.legend()
    ax.grid(alpha=0.2)

    save_plot(
        fig,
        "03_final_precision_recall_tradeoff.png",
    )

    # Chart 4 - Best threshold strategy F1

    pivot = strategy_summary.pivot(
        index="Strategy",
        columns="Family",
        values="Best_F1",
    )

    ax = pivot.plot(
        kind="bar",
        figsize=(10, 6),
        color=[
            FAMILY_COLORS[column]
            for column in pivot.columns
        ],
    )

    ax.set_ylabel("Best F1-Score")
    ax.set_xlabel("Threshold Strategy")

    ax.set_title("Threshold Strategy Comparison")

    ax.set_ylim(0, 1)
    ax.tick_params(axis="x", rotation=0)

    for container in ax.containers:
        ax.bar_label(container, fmt="%.4f")

    save_plot(
        ax.get_figure(),
        "04_final_threshold_strategy_comparison.png",
    )

    # Chart 5 - Detected fraud vs missed fraud

    fraud = family_best.set_index("Family")[
        ["True_Positives", "False_Negatives"]
    ]

    ax = fraud.plot(
        kind="bar",
        stacked=True,
        figsize=(9, 6),
        color=["#16A34A", "#DC2626"],
    )

    ax.set_title(
        "Fraud Detection - Best F1 Candidate per Family"
    )

    ax.set_ylabel("Fraudulent Transactions")
    ax.set_xlabel("")
    ax.tick_params(axis="x", rotation=0)

    ax.legend(["Fraud Detected", "Fraud Missed"])

    for container in ax.containers:
        ax.bar_label(
            container,
            fmt="%.0f",
            label_type="center",
            color="white",
        )

    save_plot(
        ax.get_figure(),
        "05_final_fraud_detection_comparison.png",
    )

    # Chart 6 - False alert comparison

    fig, ax = plt.subplots(figsize=(9, 6))

    bars = ax.bar(
        family_best["Family"],
        family_best["False_Positives"],
        color=family_best["Family"].map(
            FAMILY_COLORS
        ),
    )

    ax.bar_label(bars, fmt="%.0f")

    ax.set_ylabel("Legitimate Transactions Flagged")

    ax.set_title(
        "False Positives - Best F1 Candidate per Family"
    )

    ax.margins(y=0.15)

    save_plot(
        fig,
        "06_final_false_positive_comparison.png",
    )

    # Chart 7 - Best candidate metric heatmap

    matrix = family_best[METRICS].to_numpy()

    fig, ax = plt.subplots(figsize=(12, 4))

    heatmap = ax.imshow(
        matrix,
        cmap="YlGnBu",
        vmin=0,
        vmax=1,
        aspect="auto",
    )

    ax.set_xticks(range(len(METRICS)))
    ax.set_xticklabels(METRICS, rotation=15)

    ax.set_yticks(range(len(family_best)))
    ax.set_yticklabels(family_best["Family"])

    for i in range(matrix.shape[0]):
        for j in range(matrix.shape[1]):

            value = matrix[i, j]

            ax.text(
                j,
                i,
                f"{value:.4f}",
                ha="center",
                va="center",
                color="white" if value > 0.65 else "black",
            )

    fig.colorbar(heatmap, ax=ax)

    ax.set_title(
        "Classification Performance of Family F1 Leaders"
    )

    save_plot(
        fig,
        "07_final_classification_heatmap.png",
    )


# --------------------------------------------------
# Main function
# --------------------------------------------------

def main():

    print("\nFraudShield AI - Final Classification Comparison")
    print("=" * 75)

    df = pd.read_csv(INPUT_PATH)

    print(f"\nTotal Candidates: {len(df)}")

    print("\nModel Family Distribution:")
    print(df["Family"].value_counts())

    validate_results(df)

    # Additional classification metrics

    df["Specificity"] = (
        df["True_Negatives"]
        / (
            df["True_Negatives"]
            + df["False_Positives"]
        )
    )

    df["False_Positive_Rate"] = (
        1 - df["Specificity"]
    )

    df["False_Negative_Rate"] = (
        1 - df["Recall"]
    )

    df["Balanced_Accuracy"] = (
        df["Recall"] + df["Specificity"]
    ) / 2

    df["Alert_Rate"] = (
        df["True_Positives"]
        + df["False_Positives"]
    ) / 1500

    df["Display_Name"] = (
        df["Base_Model"].astype(str)
        + " | "
        + df["Calibration"].astype(str)
        + " | "
        + df["Strategy"].astype(str)
    )

    # Overall leaderboard

    ranked = rank_candidates(df)

    ranked.to_csv(
        METRICS_DIR
        / "final_classification_leaderboard.csv",
        index=False,
    )

    print("\n" + "=" * 75)
    print("TOP 15 CLASSIFICATION CANDIDATES")
    print("=" * 75)

    display_columns = [
        "F1_Rank",
        "Family",
        "Base_Model",
        "Calibration",
        "Strategy",
        "Precision",
        "Recall",
        "F1_Score",
        "ROC_AUC",
        "Average_Precision",
    ]

    print(
        ranked[display_columns]
        .head(15)
        .round(4)
        .to_string(index=False)
    )

    # Best F1 candidate per family

    family_best = ranked.groupby(
        "Family",
        sort=False,
    ).head(1).copy()

    family_best.to_csv(
        METRICS_DIR / "final_best_candidate_per_family.csv",
        index=False,
    )

    print("\n" + "=" * 75)
    print("BEST F1 CANDIDATE PER MODEL FAMILY")
    print("=" * 75)

    print(
        family_best[
            [
                "Family",
                "Base_Model",
                "Calibration",
                "Strategy",
                "Threshold",
            ] + METRICS
        ]
        .round(4)
        .to_string(index=False)
    )

    # Best individual metric per family

    metric_leaders = []

    for family, group in ranked.groupby("Family"):

        for metric in METRICS:

            best_index = group[metric].idxmax()
            best = ranked.loc[best_index]

            metric_leaders.append({
                "Family": family,
                "Metric": metric,
                "Value": float(best[metric]),
                "Candidate_ID": best["Candidate_ID"],
                "Base_Model": best["Base_Model"],
                "Calibration": best["Calibration"],
                "Strategy": best["Strategy"],
                "Threshold": best["Threshold"],
                "True_Positives": best["True_Positives"],
                "False_Positives": best["False_Positives"],
            })

    family_metrics = pd.DataFrame(metric_leaders)

    family_metrics.to_csv(
        METRICS_DIR / "final_metric_leaders.csv",
        index=False,
    )

    print("\nBest Individual Metrics:")

    print(
        family_metrics[
            ["Family", "Metric", "Value"]
        ]
        .round(4)
        .to_string(index=False)
    )

    # Threshold strategy comparison

    strategy_summary = ranked.groupby(
        ["Family", "Strategy"]
    ).agg(
        Candidates=("Candidate_ID", "count"),
        Mean_F1=("F1_Score", "mean"),
        Best_F1=("F1_Score", "max"),
        Mean_Precision=("Precision", "mean"),
        Mean_Recall=("Recall", "mean"),
        Best_Recall=("Recall", "max"),
        Mean_False_Positives=("False_Positives", "mean"),
        Mean_Alert_Rate=("Alert_Rate", "mean"),
    ).reset_index()

    strategy_summary.to_csv(
        METRICS_DIR
        / "final_threshold_strategy_summary.csv",
        index=False,
    )

    print("\nThreshold Strategy Comparison:")

    print(
        strategy_summary.round(4).to_string(index=False)
    )

    # Fraud detection comparison

    fraud_comparison = family_best[
        [
            "Family",
            "Base_Model",
            "True_Positives",
            "False_Negatives",
            "False_Positives",
            "True_Negatives",
            "Recall",
            "Specificity",
            "Balanced_Accuracy",
            "Alert_Rate",
        ]
    ]

    fraud_comparison.to_csv(
        METRICS_DIR
        / "final_fraud_detection_comparison.csv",
        index=False,
    )

    print("\nFraud Detection Comparison:")

    print(
        fraud_comparison.round(4).to_string(index=False)
    )

    # Pareto frontier analysis

    pareto = find_pareto_candidates(ranked)

    pareto.to_csv(
        METRICS_DIR
        / "final_pareto_optimal_candidates.csv",
        index=False,
    )

    print("\n" + "=" * 75)
    print("PARETO-OPTIMAL CANDIDATES")
    print("=" * 75)

    print(f"\nNon-dominated Candidates: {len(pareto)}")

    print(
        pareto[
            [
                "Family",
                "Base_Model",
                "Calibration",
                "Strategy",
                "Precision",
                "Recall",
                "F1_Score",
            ]
        ]
        .round(4)
        .to_string(index=False)
    )

    # Overall classification leader

    best = ranked.iloc[0]

    print("\nCurrent Classification Leader:")
    print(f"Family: {best['Family']}")
    print(f"Model: {best['Base_Model']}")
    print(f"Calibration: {best['Calibration']}")
    print(f"Strategy: {best['Strategy']}")
    print(f"Threshold: {best['Threshold']:.8f}")

    print(f"Accuracy: {best['Accuracy']:.4f}")
    print(f"Precision: {best['Precision']:.4f}")
    print(f"Recall: {best['Recall']:.4f}")
    print(f"F1-Score: {best['F1_Score']:.4f}")
    print(f"ROC-AUC: {best['ROC_AUC']:.4f}")
    print(f"Average Precision: {best['Average_Precision']:.4f}")

    # Generate charts

    print("\nGenerating Comparison Charts...")

    generate_visualizations(
        ranked=ranked,
        family_best=family_best,
        family_metrics=family_metrics,
        strategy_summary=strategy_summary,
        pareto=pareto,
    )

    print("\n" + "=" * 75)
    print("Final classification comparison completed successfully!")
    print("=" * 75)

    print(f"\nCandidates Evaluated: {len(ranked)}")
    print(f"Model Families: {ranked['Family'].nunique()}")
    print(f"Pareto-Optimal Candidates: {len(pareto)}")

    print("\nGenerated CSV Reports: 6")
    print("Generated Charts: 7")

    print(f"\nReports saved at:\n{METRICS_DIR}")
    print(f"\nCharts saved at:\n{FIGURES_DIR}")

    print("\nNo models were retrained.")
    print("Existing model artifacts remain unchanged.")
    print("Test dataset remains untouched.")
    print("Classification leader is provisional.")
    print("Final deployment model selection remains pending.")

    print("\nReady for probability calibration comparison!")


if __name__ == "__main__":
    main()