import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt


# --------------------------------------------------
# Project paths
# --------------------------------------------------

BASE_DIR = Path(__file__).resolve().parents[2]

DATA_DIR = BASE_DIR / "data" / "processed"

METRICS_DIR = BASE_DIR / "reports" / "metrics" / "final"

FIGURES_DIR = BASE_DIR / "reports" / "figures" / "final"

CONFIG_PATH = (
    BASE_DIR
    / "artifacts"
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

TEST_DATA_PATH = DATA_DIR / "test.csv"

ID_COLUMN = "Transaction_ID"

OUTCOME_ORDER = [
    "True Negative",
    "False Positive",
    "False Negative",
    "True Positive",
]

OUTCOME_COLORS = {
    "True Negative": "#2563EB",
    "False Positive": "#F59E0B",
    "False Negative": "#DC2626",
    "True Positive": "#16A34A",
}

FIGURES_DIR.mkdir(
    parents=True,
    exist_ok=True,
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


def verify_file(path, expected_hash):

    if calculate_sha256(path) != expected_hash:

        raise ValueError(
            f"File checksum mismatch: {path}"
        )


def safe_divide(numerator, denominator):

    if denominator == 0:
        return np.nan

    return numerator / denominator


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
# Load and verify existing test predictions
# --------------------------------------------------

def prepare_analysis_data(
    config,
    audit,
):

    if audit[
        "evaluation_status"
    ] != "completed":

        raise ValueError(
            "Independent test evaluation is incomplete!"
        )

    # Protect the original independent test results.

    verify_file(
        TEST_DATA_PATH,
        audit["test_dataset_sha256"],
    )

    verify_file(
        CONFIG_PATH,
        audit["frozen_config_sha256"],
    )

    verify_file(
        PREDICTIONS_PATH,
        audit["test_predictions_sha256"],
    )

    verify_file(
        TEST_METRICS_PATH,
        audit["test_metrics_sha256"],
    )

    print("\nIndependent Test File Integrity: PASSED")

    test_data = pd.read_csv(
        TEST_DATA_PATH
    )

    predictions = pd.read_csv(
        PREDICTIONS_PATH
    )

    if not test_data[ID_COLUMN].is_unique:

        raise ValueError(
            "Duplicate test transaction IDs!"
        )

    if not predictions[ID_COLUMN].is_unique:

        raise ValueError(
            "Duplicate prediction transaction IDs!"
        )

    if set(test_data[ID_COLUMN]) != set(
        predictions[ID_COLUMN]
    ):

        raise ValueError(
            "Test and prediction IDs do not match!"
        )

    merged = test_data.merge(
        predictions,
        on=ID_COLUMN,
        how="inner",
        validate="one_to_one",
    )

    if len(merged) != 1500:

        raise ValueError(
            "Unexpected merged dataset size!"
        )

    if not merged["Is_Fraud"].eq(
        merged["Actual_Class"]
    ).all():

        raise ValueError(
            "Actual class mismatch!"
        )

    threshold = float(
        config["primary_threshold"]
    )

    if not np.allclose(
        merged["Decision_Threshold"],
        threshold,
        atol=1e-10,
        rtol=0,
    ):

        raise ValueError(
            "Prediction threshold mismatch!"
        )

    probabilities = merged[
        "Fraud_Probability"
    ].to_numpy()

    if not np.isfinite(probabilities).all():

        raise ValueError(
            "Invalid calibrated probabilities!"
        )

    if not (
        (probabilities >= 0)
        & (probabilities <= 1)
    ).all():

        raise ValueError(
            "Probability range verification failed!"
        )

    calculated_predictions = (
        probabilities >= threshold
    ).astype(int)

    if not np.array_equal(
        calculated_predictions,
        merged["Predicted_Class"],
    ):

        raise ValueError(
            "Prediction verification failed!"
        )

    actual = merged["Actual_Class"]

    predicted = merged["Predicted_Class"]

    calculated_outcomes = np.select(
        [
            (actual == 0) & (predicted == 0),
            (actual == 0) & (predicted == 1),
            (actual == 1) & (predicted == 0),
            (actual == 1) & (predicted == 1),
        ],
        OUTCOME_ORDER,
        default="Unknown",
    )

    if not np.array_equal(
        calculated_outcomes,
        merged["Prediction_Outcome"],
    ):

        raise ValueError(
            "Prediction outcome mismatch!"
        )

    merged["Threshold_Distance"] = np.abs(
        probabilities - threshold
    )

    merged["Incorrect"] = (
        merged["Actual_Class"]
        != merged["Predicted_Class"]
    ).astype(int)

    # Bin numerical features for descriptive analysis.

    merged["Amount_Group"] = pd.cut(
        merged["Transaction_Amount"],
        bins=[
            0,
            1000,
            5000,
            20000,
            50000,
            np.inf,
        ],
        labels=[
            "0-1K",
            "1K-5K",
            "5K-20K",
            "20K-50K",
            "Above 50K",
        ],
        include_lowest=True,
    )

    merged["Account_Age_Group"] = pd.cut(
        merged["Account_Age"],
        bins=[
            0,
            90,
            365,
            1095,
            1825,
            np.inf,
        ],
        labels=[
            "0-90 days",
            "90-365 days",
            "1-3 years",
            "3-5 years",
            "Above 5 years",
        ],
        include_lowest=True,
        right=False,
    )

    merged["Frequency_Group"] = pd.cut(
        merged["Transaction_Frequency"],
        bins=[
            -1,
            3,
            7,
            15,
            np.inf,
        ],
        labels=[
            "0-3",
            "4-7",
            "8-15",
            "Above 15",
        ],
    )

    print("Transaction ID Verification: PASSED")
    print("Actual Class Verification: PASSED")
    print("Frozen Threshold Verification: PASSED")
    print("Prediction Outcome Verification: PASSED")

    return merged


# --------------------------------------------------
# Subgroup error analysis
# --------------------------------------------------

def analyze_subgroups(df):

    features = [
        "Transaction_Type",
        "Location_Category",
        "Device_Type",
        "Transaction_Hour",
        "Is_Weekend",
        "Is_Night_Transaction",
        "Is_New_Account",
        "Previous_Fraud_Count",
        "Amount_Group",
        "Account_Age_Group",
        "Frequency_Group",
    ]

    rows = []

    for feature in features:

        for value, group in df.groupby(
            feature,
            observed=True,
        ):

            outcome_counts = group[
                "Prediction_Outcome"
            ].value_counts()

            tn = int(
                outcome_counts.get(
                    "True Negative",
                    0,
                )
            )

            fp = int(
                outcome_counts.get(
                    "False Positive",
                    0,
                )
            )

            fn = int(
                outcome_counts.get(
                    "False Negative",
                    0,
                )
            )

            tp = int(
                outcome_counts.get(
                    "True Positive",
                    0,
                )
            )

            fraud_count = tp + fn
            legitimate_count = tn + fp

            rows.append({
                "Feature": feature,
                "Group": str(value),
                "Samples": len(group),
                "Actual_Fraud": fraud_count,
                "Actual_Legitimate": legitimate_count,
                "True_Negatives": tn,
                "False_Positives": fp,
                "False_Negatives": fn,
                "True_Positives": tp,
                "Fraud_Rate": safe_divide(
                    fraud_count,
                    len(group),
                ),
                "Recall": safe_divide(
                    tp,
                    fraud_count,
                ),
                "Precision": safe_divide(
                    tp,
                    tp + fp,
                ),
                "False_Positive_Rate": safe_divide(
                    fp,
                    legitimate_count,
                ),
                "False_Negative_Rate": safe_divide(
                    fn,
                    fraud_count,
                ),
                "Error_Rate": safe_divide(
                    fp + fn,
                    len(group),
                ),
                "Mean_Fraud_Probability": group[
                    "Fraud_Probability"
                ].mean(),
                "Small_Fraud_Sample": fraud_count < 20,
                "Small_Legitimate_Sample": (
                    legitimate_count < 20
                ),
            })

    return pd.DataFrame(rows)


# --------------------------------------------------
# Visualization functions
# --------------------------------------------------

def generate_charts(
    df,
    summary,
    subgroup_results,
    cost_breakdown,
    threshold,
):

    # Chart 25 - Prediction outcome distribution

    fig, ax = plt.subplots(
        figsize=(9, 6)
    )

    bars = ax.bar(
        summary["Outcome"],
        summary["Transactions"],
        color=summary["Outcome"].map(
            OUTCOME_COLORS
        ),
    )

    ax.bar_label(
        bars,
        fmt="%.0f",
    )

    ax.set_title(
        "Final Test Prediction Outcomes"
    )

    ax.set_ylabel("Transactions")

    ax.tick_params(
        axis="x",
        rotation=10,
    )

    ax.margins(y=0.15)

    save_plot(
        fig,
        "25_final_error_distribution.png",
    )

    # Chart 26 - Probability distribution by outcome

    fig, ax = plt.subplots(
        figsize=(11, 6)
    )

    bins = np.linspace(
        0,
        1,
        41,
    )

    for outcome in OUTCOME_ORDER:

        values = df.loc[
            df["Prediction_Outcome"] == outcome,
            "Fraud_Probability",
        ]

        if len(values) == 0:
            continue

        ax.hist(
            values,
            bins=bins,
            density=True,
            histtype="step",
            linewidth=2,
            color=OUTCOME_COLORS[outcome],
            label=outcome,
        )

    ax.axvline(
        threshold,
        color="black",
        linestyle="--",
        label="Frozen Threshold",
    )

    ax.set_xlabel("Calibrated Fraud Probability")
    ax.set_ylabel("Probability Density")

    ax.set_title(
        "Fraud Probability Distribution by Outcome"
    )

    ax.legend()

    save_plot(
        fig,
        "26_final_error_probability_distribution.png",
    )

    # Chart 27 - Error rates by transaction type

    subset = subgroup_results[
        subgroup_results["Feature"]
        == "Transaction_Type"
    ].copy()

    fig, axes = plt.subplots(
        1,
        2,
        figsize=(13, 5),
    )

    for ax, metric, color, label, denominator in [
        (
            axes[0],
            "False_Positive_Rate",
            "#F59E0B",
            "False Positive Rate",
            "Actual_Legitimate",
        ),
        (
            axes[1],
            "False_Negative_Rate",
            "#DC2626",
            "False Negative Rate",
            "Actual_Fraud",
        ),
    ]:

        data = subset.dropna(
            subset=[metric]
        )

        bars = ax.bar(
            data["Group"],
            data[metric],
            color=color,
        )

        labels = [
            f"{value:.1%}\nn={int(count)}"
            for value, count in zip(
                data[metric],
                data[denominator],
            )
        ]

        ax.bar_label(
            bars,
            labels=labels,
            fontsize=8,
        )

        ax.set_title(label)
        ax.set_ylim(0, 1.15)

        ax.tick_params(
            axis="x",
            rotation=15,
        )

    fig.suptitle(
        "Transaction Type Error Analysis"
    )

    save_plot(
        fig,
        "27_final_transaction_type_errors.png",
    )

    # Chart 28 - Transaction amount by outcome

    fig, ax = plt.subplots(
        figsize=(10, 6)
    )

    values = [
        df.loc[
            df["Prediction_Outcome"] == outcome,
            "Transaction_Amount",
        ].to_numpy()
        for outcome in OUTCOME_ORDER
    ]

    ax.boxplot(
        values,
        tick_labels=OUTCOME_ORDER,
        showfliers=True,
    )

    ax.set_yscale("log")

    ax.set_ylabel(
        "Transaction Amount — Log Scale"
    )

    ax.set_title(
        "Transaction Amount by Prediction Outcome"
    )

    ax.tick_params(
        axis="x",
        rotation=15,
    )

    save_plot(
        fig,
        "28_final_amount_error_analysis.png",
    )

    # Chart 29 - Distance from frozen threshold

    fig, ax = plt.subplots(
        figsize=(10, 6)
    )

    for outcome in [
        "False Positive",
        "False Negative",
    ]:

        values = df.loc[
            df["Prediction_Outcome"] == outcome,
            "Threshold_Distance",
        ]

        if len(values) == 0:
            continue

        ax.hist(
            values,
            bins=np.linspace(0, 1, 41),
            alpha=0.5,
            density=True,
            color=OUTCOME_COLORS[outcome],
            label=outcome,
        )

    ax.set_xlabel(
        "Absolute Distance from Frozen Threshold"
    )

    ax.set_ylabel("Density")

    ax.set_title(
        "Misclassification Distance Analysis"
    )

    ax.legend()

    save_plot(
        fig,
        "29_final_error_threshold_distance.png",
    )

    # Chart 30 - Hypothetical error cost

    fig, ax = plt.subplots(
        figsize=(8, 6)
    )

    bars = ax.bar(
        cost_breakdown["Error_Type"],
        cost_breakdown["Total_Cost"],
        color=[
            "#F59E0B",
            "#DC2626",
        ],
    )

    ax.bar_label(
        bars,
        fmt="%.0f",
    )

    ax.set_ylabel("Hypothetical Cost Units")

    ax.set_title(
        "Final Test Error Cost Breakdown"
    )

    ax.margins(y=0.15)

    save_plot(
        fig,
        "30_final_error_cost_breakdown.png",
    )


# --------------------------------------------------
# Main function
# --------------------------------------------------

def main():

    print("\nFraudShield AI - Final Error Analysis")
    print("=" * 75)

    config = load_json(
        CONFIG_PATH
    )

    audit = load_json(
        AUDIT_PATH
    )

    df = prepare_analysis_data(
        config,
        audit,
    )

    threshold = float(
        config["primary_threshold"]
    )

    print(f"\nTotal Test Transactions: {len(df)}")

    print(
        f"Correct Predictions: "
        f"{len(df) - df['Incorrect'].sum()}"
    )

    print(
        f"Incorrect Predictions: "
        f"{df['Incorrect'].sum()}"
    )

    # --------------------------------------------------
    # Overall prediction outcome summary
    # --------------------------------------------------

    counts = df[
        "Prediction_Outcome"
    ].value_counts()

    summary = pd.DataFrame({
        "Outcome": OUTCOME_ORDER,
        "Transactions": [
            int(counts.get(outcome, 0))
            for outcome in OUTCOME_ORDER
        ],
    })

    summary["Percentage"] = (
        100
        * summary["Transactions"]
        / len(df)
    )

    expected_counts = {
        "True Negative": "True_Negatives",
        "False Positive": "False_Positives",
        "False Negative": "False_Negatives",
        "True Positive": "True_Positives",
    }

    for outcome, metric in expected_counts.items():

        observed_count = int(
            counts.get(outcome, 0)
        )

        expected_count = audit[
            "test_metrics"
        ][metric]

        if observed_count != expected_count:

            raise ValueError(
                f"Audit outcome mismatch: {outcome}"
            )

    summary.to_csv(
        METRICS_DIR
        / "final_error_summary.csv",
        index=False,
    )

    print("\nPrediction Outcome Distribution:")

    print(
        summary.round(4)
        .to_string(index=False)
    )

    # --------------------------------------------------
    # False positive and false negative extraction
    # --------------------------------------------------

    false_positives = df[
        df["Prediction_Outcome"]
        == "False Positive"
    ].sort_values(
        "Fraud_Probability",
        ascending=False,
    )

    false_negatives = df[
        df["Prediction_Outcome"]
        == "False Negative"
    ].sort_values(
        "Fraud_Probability",
        ascending=True,
    )

    false_positives.to_csv(
        METRICS_DIR
        / "final_false_positives.csv",
        index=False,
    )

    false_negatives.to_csv(
        METRICS_DIR
        / "final_false_negatives.csv",
        index=False,
    )

    print(
        "\nFalse Positive Records: "
        f"{len(false_positives)}"
    )

    print(
        "False Negative Records: "
        f"{len(false_negatives)}"
    )

    # --------------------------------------------------
    # Numerical feature comparison
    # --------------------------------------------------

    numerical_features = [
        "Transaction_Amount",
        "Account_Age",
        "Transaction_Frequency",
        "Previous_Fraud_Count",
        "Transaction_Hour",
        "Fraud_Probability",
        "Threshold_Distance",
    ]

    feature_summary = df.groupby(
        "Prediction_Outcome"
    )[numerical_features].agg(
        ["mean", "median", "std"]
    )

    feature_summary.columns = [
        f"{feature}_{stat}"
        for feature, stat in (
            feature_summary.columns
        )
    ]

    feature_summary = feature_summary.reset_index()

    feature_summary.to_csv(
        METRICS_DIR
        / "final_error_feature_summary.csv",
        index=False,
    )

    print("\nNumerical Feature Error Analysis:")

    mean_columns = [
        "Prediction_Outcome",
        "Transaction_Amount_mean",
        "Account_Age_mean",
        "Transaction_Frequency_mean",
        "Previous_Fraud_Count_mean",
        "Fraud_Probability_mean",
    ]

    print(
        feature_summary[mean_columns]
        .round(4)
        .to_string(index=False)
    )

    # --------------------------------------------------
    # Subgroup analysis
    # --------------------------------------------------

    subgroup_results = analyze_subgroups(df)

    subgroup_results.to_csv(
        METRICS_DIR
        / "final_subgroup_error_analysis.csv",
        index=False,
    )

    for feature in [
        "Transaction_Type",
        "Location_Category",
        "Device_Type",
        "Amount_Group",
        "Account_Age_Group",
        "Frequency_Group",
    ]:

        print(f"\nError Analysis - {feature}:")

        subset = subgroup_results[
            subgroup_results["Feature"]
            == feature
        ]

        print(
            subset[
                [
                    "Group",
                    "Samples",
                    "Actual_Fraud",
                    "False_Positives",
                    "False_Negatives",
                    "False_Positive_Rate",
                    "False_Negative_Rate",
                    "Small_Fraud_Sample",
                ]
            ]
            .round(4)
            .to_string(index=False)
        )

    # --------------------------------------------------
    # Distance from threshold
    # --------------------------------------------------

    errors = df[df["Incorrect"] == 1].copy()

    # Fixed descriptive bins, not new thresholds.

    errors["Distance_Group"] = pd.cut(
        errors["Threshold_Distance"],
        bins=[
            -1e-12,
            0.01,
            0.025,
            0.05,
            0.10,
            np.inf,
        ],
        labels=[
            "0-0.01",
            "0.01-0.025",
            "0.025-0.05",
            "0.05-0.10",
            "Above 0.10",
        ],
    )

    distance_summary = errors.groupby(
        [
            "Prediction_Outcome",
            "Distance_Group",
        ],
        observed=False,
    ).size().reset_index(
        name="Transactions"
    )

    distance_summary.to_csv(
        METRICS_DIR
        / "final_error_distance_analysis.csv",
        index=False,
    )

    print("\nDistance from Frozen Decision Threshold:")

    print(
        distance_summary.to_string(
            index=False
        )
    )

    near_threshold_errors = int(
        (
            errors["Threshold_Distance"]
            <= 0.01
        ).sum()
    )

    print(
        "\nErrors within 0.01 of threshold: "
        f"{near_threshold_errors}"
    )

    # --------------------------------------------------
    # Cost breakdown
    # --------------------------------------------------

    fp_cost = config[
        "selection_policy"
    ]["false_positive_cost"]

    fn_cost = config[
        "selection_policy"
    ]["false_negative_cost"]

    cost_breakdown = pd.DataFrame([
        {
            "Error_Type": "False Positive",
            "Transactions": len(false_positives),
            "Cost_Per_Error": fp_cost,
            "Total_Cost": (
                len(false_positives) * fp_cost
            ),
        },
        {
            "Error_Type": "False Negative",
            "Transactions": len(false_negatives),
            "Cost_Per_Error": fn_cost,
            "Total_Cost": (
                len(false_negatives) * fn_cost
            ),
        },
    ])

    total_cost = cost_breakdown[
        "Total_Cost"
    ].sum()

    if not np.isclose(
        total_cost,
        audit["test_metrics"]["Total_Cost"],
    ):

        raise ValueError(
            "Error cost does not match test evaluation!"
        )

    cost_breakdown["Cost_Percentage"] = (
        100
        * cost_breakdown["Total_Cost"]
        / total_cost
    )

    cost_breakdown.to_csv(
        METRICS_DIR
        / "final_error_cost_breakdown.csv",
        index=False,
    )

    print("\nHypothetical Error Cost Breakdown:")

    print(
        cost_breakdown.round(4)
        .to_string(index=False)
    )

    # --------------------------------------------------
    # Misclassified example transactions
    # --------------------------------------------------

    example_columns = [
        "Transaction_ID",
        "Transaction_Amount",
        "Transaction_Type",
        "Location_Category",
        "Transaction_Frequency",
        "Fraud_Probability",
        "Threshold_Distance",
    ]

    print("\nTop 5 False Alerts by Predicted Probability:")

    print(
        false_positives[example_columns]
        .head(5)
        .round(4)
        .to_string(index=False)
    )

    print("\nTop 5 Missed Fraud Cases by Lowest Probability:")

    print(
        false_negatives[example_columns]
        .head(5)
        .round(4)
        .to_string(index=False)
    )

    # --------------------------------------------------
    # Generate charts
    # --------------------------------------------------

    print("\nGenerating Final Error Analysis Charts...")

    generate_charts(
        df,
        summary,
        subgroup_results,
        cost_breakdown,
        threshold,
    )

    # --------------------------------------------------
    # Final verification
    # --------------------------------------------------

    total_errors = (
        len(false_positives)
        + len(false_negatives)
    )

    if total_errors != df["Incorrect"].sum():

        raise ValueError(
            "Incorrect error count!"
        )

    if summary["Transactions"].sum() != len(df):

        raise ValueError(
            "Outcome count verification failed!"
        )

    verify_file(
        PREDICTIONS_PATH,
        audit["test_predictions_sha256"],
    )

    verify_file(
        CONFIG_PATH,
        audit["frozen_config_sha256"],
    )

    verify_file(
        TEST_METRICS_PATH,
        audit["test_metrics_sha256"],
    )

    verify_file(
        TEST_DATA_PATH,
        audit["test_dataset_sha256"],
    )

    print("\n" + "=" * 75)
    print("FINAL ERROR ANALYSIS COMPLETED SUCCESSFULLY!")
    print("=" * 75)

    print(f"\nTest Transactions Analyzed: {len(df)}")

    print(f"Total Errors: {total_errors}")

    print(
        f"False Positives: {len(false_positives)}"
    )

    print(
        f"False Negatives: {len(false_negatives)}"
    )

    print(
        f"Total Hypothetical Error Cost: "
        f"{total_cost:.0f} units"
    )

    print(
        f"Subgroup Records Analyzed: "
        f"{len(subgroup_results)}"
    )

    print("\nGenerated CSV Reports: 7")
    print("Generated Charts: 6")

    print(
        f"\nReports saved at:\n{METRICS_DIR}"
    )

    print(
        f"\nCharts saved at:\n{FIGURES_DIR}"
    )

    print("\nAll error count verification checks passed!")
    print("Original test results remain unchanged.")
    print("No model was retrained.")
    print("No thresholds were modified.")

    print(
        "\nSubgroup findings are descriptive "
        "and may be unstable for small samples."
    )

    print("\nReady for deployment artifact preparation!")


if __name__ == "__main__":

    main()