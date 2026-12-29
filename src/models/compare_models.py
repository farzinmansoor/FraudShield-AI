
import pandas as pd

import matplotlib
matplotlib.use("Agg")

import matplotlib.pyplot as plt
import seaborn as sns

from src.config import (
    REPORTS_DIR,
    FIGURES_DIR
)


# 1. Define output directories
metrics_dir = REPORTS_DIR / "metrics"

comparison_dir = FIGURES_DIR / "comparison"

comparison_dir.mkdir(
    parents=True,
    exist_ok=True
)


# 2. Define initial model metric files
metric_files = [
    "baseline_validation_metrics.csv",
    "logistic_regression_validation_metrics.csv",
    "decision_tree_validation_metrics.csv",
    "random_forest_validation_metrics.csv",
    "isolation_forest_validation_metrics.csv"
]


# 3. Load model evaluation results
results = []

for filename in metric_files:

    file_path = metrics_dir / filename

    if not file_path.exists():
        raise FileNotFoundError(
            f"Missing metrics file: {file_path}"
        )

    model_results = pd.read_csv(file_path)

    results.append(model_results)


# 4. Combine all model results
comparison = pd.concat(
    results,
    ignore_index=True
)


# 5. Validate the comparison
assert len(comparison) == 5

assert comparison["Model"].is_unique

assert comparison["Dataset"].eq(
    "validation"
).all()

total_transactions = (
    comparison["True_Negatives"]
    + comparison["False_Positives"]
    + comparison["False_Negatives"]
    + comparison["True_Positives"]
)

assert total_transactions.eq(1500).all()

actual_fraud = (
    comparison["True_Positives"]
    + comparison["False_Negatives"]
)

assert actual_fraud.eq(117).all()


# 6. Define performance metrics
metric_columns = [
    "Accuracy",
    "Precision",
    "Recall",
    "F1_Score",
    "ROC_AUC",
    "Average_Precision"
]


# 7. Display complete comparison
print("\nFraudShield AI - Model Comparison")

print("=" * 70)

print("\nInitial Model Performance:")

print(
    comparison[
        ["Model"] + metric_columns
    ].round(4).to_string(index=False)
)


# 8. Display fraud detection comparison
print("\nFraud Detection Comparison:")

print(
    comparison[[
        "Model",
        "True_Positives",
        "False_Negatives",
        "False_Positives",
        "True_Negatives"
    ]].to_string(index=False)
)


# 9. Rank models by F1-score
ranked_models = comparison.sort_values(
    by="F1_Score",
    ascending=False
).reset_index(drop=True)

ranked_models.insert(
    0,
    "F1_Rank",
    ranked_models["F1_Score"]
    .rank(method="min", ascending=False)
    .astype(int)
)

print("\nModel Ranking by F1-Score:")

print(
    ranked_models[[
        "F1_Rank",
        "Model",
        "F1_Score",
        "Precision",
        "Recall"
    ]].round(4).to_string(index=False)
)


# 10. Identify best model for each metric
print("\nBest Models by Metric:")

for metric in metric_columns:

    best_value = comparison[metric].max()

    best_models = comparison.loc[
        comparison[metric] == best_value,
        "Model"
    ].tolist()

    print(
        f"{metric}: "
        f"{', '.join(best_models)} "
        f"({best_value:.4f})"
    )


# 11. Save consolidated model comparison
comparison_path = (
    metrics_dir /
    "initial_model_comparison.csv"
)

comparison.to_csv(
    comparison_path,
    index=False
)

ranked_models.to_csv(
    metrics_dir /
    "initial_model_rankings.csv",
    index=False
)


# 12. Generate overall metrics chart
plot_data = comparison.set_index(
    "Model"
)[metric_columns]

ax = plot_data.plot(
    kind="bar",
    figsize=(15, 8),
    width=0.8,
    colormap="tab10"
)

ax.set_title(
    "FraudShield AI - Initial Model Performance"
)

ax.set_xlabel("Machine Learning Model")

ax.set_ylabel("Metric Score")

ax.set_ylim(0, 1.05)

plt.xticks(rotation=20, ha="right")

plt.legend(
    loc="upper center",
    bbox_to_anchor=(0.5, -0.20),
    ncol=3
)

plt.grid(
    axis="y",
    alpha=0.3
)

plt.tight_layout()

plt.savefig(
    comparison_dir /
    "01_overall_model_comparison.png",
    dpi=300,
    bbox_inches="tight"
)

plt.close()


# 13. Generate F1-score comparison
plt.figure(figsize=(10, 6))

plt.barh(
    ranked_models["Model"],
    ranked_models["F1_Score"],
    color="#2E86AB"
)

plt.gca().invert_yaxis()

for index, value in enumerate(
    ranked_models["F1_Score"]
):

    plt.text(
        value + 0.01,
        index,
        f"{value:.4f}",
        va="center"
    )

plt.xlim(0, 1)

plt.title("Initial Model Ranking by F1-Score")

plt.xlabel("F1-Score")

plt.tight_layout()

plt.savefig(
    comparison_dir /
    "02_f1_score_comparison.png",
    dpi=300,
    bbox_inches="tight"
)

plt.close()


# 14. Generate precision-recall comparison
precision_recall = comparison.set_index(
    "Model"
)[["Precision", "Recall"]]

ax = precision_recall.plot(
    kind="bar",
    figsize=(12, 7),
    color=["steelblue", "tomato"]
)

ax.set_title(
    "Initial Model Precision and Recall"
)

ax.set_ylabel("Metric Score")

ax.set_ylim(0, 1)

plt.xticks(rotation=20, ha="right")

plt.grid(axis="y", alpha=0.3)

plt.tight_layout()

plt.savefig(
    comparison_dir /
    "03_precision_recall_comparison.png",
    dpi=300,
    bbox_inches="tight"
)

plt.close()


# 15. Generate fraud detection comparison
fraud_detection = comparison.set_index(
    "Model"
)[["True_Positives", "False_Negatives"]]

ax = fraud_detection.plot(
    kind="barh",
    stacked=True,
    figsize=(12, 7),
    color=["seagreen", "tomato"]
)

ax.set_title(
    "Fraudulent Transactions Detected vs Missed"
)

ax.set_xlabel("Number of Fraudulent Transactions")

ax.legend([
    "Fraud Detected",
    "Fraud Missed"
])

plt.tight_layout()

plt.savefig(
    comparison_dir /
    "04_fraud_detection_comparison.png",
    dpi=300,
    bbox_inches="tight"
)

plt.close()


# 16. Generate false positive comparison
plt.figure(figsize=(11, 6))

plt.bar(
    comparison["Model"],
    comparison["False_Positives"],
    color="darkorange"
)

plt.title(
    "False Positives Across Initial Models"
)

plt.ylabel(
    "Legitimate Transactions Incorrectly Flagged"
)

plt.xticks(rotation=20, ha="right")

plt.tight_layout()

plt.savefig(
    comparison_dir /
    "05_false_positive_comparison.png",
    dpi=300,
    bbox_inches="tight"
)

plt.close()


# 17. Generate ranking metric comparison
ranking_metrics = comparison.set_index(
    "Model"
)[["ROC_AUC", "Average_Precision"]]

ax = ranking_metrics.plot(
    kind="bar",
    figsize=(12, 7),
    color=["steelblue", "seagreen"]
)

ax.set_title(
    "ROC-AUC and Average Precision Comparison"
)

ax.set_ylabel("Metric Score")

ax.set_ylim(0, 1)

plt.xticks(rotation=20, ha="right")

plt.tight_layout()

plt.savefig(
    comparison_dir /
    "06_ranking_metrics_comparison.png",
    dpi=300,
    bbox_inches="tight"
)

plt.close()


# 18. Generate model performance heatmap
plt.figure(figsize=(12, 7))

sns.heatmap(
    plot_data,
    annot=True,
    fmt=".4f",
    cmap="YlGnBu",
    vmin=0,
    vmax=1
)

plt.title(
    "Initial Model Performance Heatmap"
)

plt.xlabel("Evaluation Metrics")

plt.ylabel("Machine Learning Models")

plt.tight_layout()

plt.savefig(
    comparison_dir /
    "07_model_performance_heatmap.png",
    dpi=300,
    bbox_inches="tight"
)

plt.close()


# 19. Display completion message
print("\n" + "=" * 70)

print("All comparison validation checks passed!")

print("Model comparison completed successfully!")

print("\nComparison report saved at:")

print(comparison_path)

print("\nComparison charts saved at:")

print(comparison_dir)

print("\nGenerated comparison charts: 7")

print("\nNote:")

print(
    "These are initial validation results, "
    "not final test results."
)

print(
    "Final model selection will occur "
    "after optimization."
)
