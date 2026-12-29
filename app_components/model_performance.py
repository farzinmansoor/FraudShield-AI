
from pathlib import Path
from math import isclose

import pandas as pd
import streamlit as st

from matplotlib.figure import Figure


# ============================================================
# 1. Configuration
# ============================================================

BASE_DIR = Path(__file__).resolve().parents[1]

FIGURES_DIR = (
    BASE_DIR
    / "reports"
    / "figures"
    / "final"
)

BACKGROUND_COLOR = "#0B1120"
TEXT_COLOR = "#F1F5F9"

REQUIRED_METRICS = [
    "Accuracy",
    "Precision",
    "Recall",
    "F1_Score",
    "ROC_AUC",
    "Average_Precision",
    "Brier_Score",
    "Log_Loss",
    "ECE",
    "True_Negatives",
    "False_Positives",
    "False_Negatives",
    "True_Positives",
]


# ============================================================
# 2. Calculate Performance Details
# ============================================================

def calculate_performance_details(metrics):

    missing = [
        key
        for key in REQUIRED_METRICS
        if key not in metrics
    ]

    if missing:

        raise ValueError(
            f"Missing performance metrics: {missing}"
        )

    tn = int(metrics["True_Negatives"])
    fp = int(metrics["False_Positives"])
    fn = int(metrics["False_Negatives"])
    tp = int(metrics["True_Positives"])

    total = tn + fp + fn + tp

    actual_fraud = tp + fn

    actual_legitimate = tn + fp

    alerts = tp + fp

    if min(tn, fp, fn, tp) < 0:

        raise ValueError(
            "Invalid confusion matrix counts."
        )

    if (
        total == 0
        or actual_fraud == 0
        or actual_legitimate == 0
    ):

        raise ValueError(
            "Invalid test sample distribution."
        )

    accuracy = (tn + tp) / total

    recall = tp / actual_fraud

    precision = (
        tp / alerts
        if alerts
        else 0
    )

    specificity = tn / actual_legitimate

    f1 = (
        2 * precision * recall
        / (precision + recall)
        if precision + recall
        else 0
    )

    derived_metrics = {
        "Accuracy": accuracy,
        "Precision": precision,
        "Recall": recall,
        "F1_Score": f1,
    }

    for name, value in derived_metrics.items():

        if not isclose(
            float(metrics[name]),
            value,
            abs_tol=1e-5,
            rel_tol=0,
        ):

            raise ValueError(
                f"Metric consistency failed: {name}"
            )

    # Hypothetical cost assumptions from Day 7
    false_positive_cost = 1
    false_negative_cost = 10

    total_cost = (
        fp * false_positive_cost
        + fn * false_negative_cost
    )

    baseline_cost = min(
        actual_fraud * false_negative_cost,
        actual_legitimate * false_positive_cost,
    )

    cost_reduction = (
        (baseline_cost - total_cost)
        / baseline_cost
    )

    details = {
        "Total": total,
        "Actual_Fraud": actual_fraud,
        "Actual_Legitimate": actual_legitimate,
        "Alerts": alerts,
        "Alert_Rate": alerts / total,
        "Specificity": specificity,
        "Balanced_Accuracy":
            (recall + specificity) / 2,
        "False_Positive_Rate":
            fp / actual_legitimate,
        "False_Negative_Rate":
            fn / actual_fraud,
        "False_Alert_Proportion":
            fp / alerts if alerts else 0,
        "Baseline_Accuracy":
            actual_legitimate / total,
        "Total_Cost": total_cost,
        "Baseline_Cost": baseline_cost,
        "Cost_Savings":
            baseline_cost - total_cost,
        "Cost_Reduction": cost_reduction,
    }

    return details


# ============================================================
# 3. Display Evaluation Figure
# ============================================================

def display_saved_figure(filename):

    path = FIGURES_DIR / filename

    if path.is_file():

        st.image(
            str(path)
        )

    else:

        st.caption(
            "This evaluation figure is not included "
            "in the current application package."
        )


# ============================================================
# 4. Confusion Matrix Visualization
# ============================================================

def display_confusion_matrix(metrics):

    tn = int(metrics["True_Negatives"])
    fp = int(metrics["False_Positives"])
    fn = int(metrics["False_Negatives"])
    tp = int(metrics["True_Positives"])

    figure = Figure(
        figsize=(5.5, 4.5),
        facecolor=BACKGROUND_COLOR,
    )

    ax = figure.add_subplot(111)

    ax.set_facecolor(BACKGROUND_COLOR)

    matrix = [
        [tn, fp],
        [fn, tp],
    ]

    colors = [
        ["#14532D", "#92400E"],
        ["#991B1B", "#14532D"],
    ]

    labels = [
        ["True Negative", "False Positive"],
        ["False Negative", "True Positive"],
    ]

    for row in range(2):

        for col in range(2):

            from matplotlib.patches import Rectangle

            rectangle = Rectangle(
                (col, row),
                width=1,
                height=1,
                facecolor=colors[row][col],
                edgecolor=BACKGROUND_COLOR,
                linewidth=3,
            )

            ax.add_patch(rectangle)

            ax.text(
                col + 0.5,
                row + 0.40,
                str(matrix[row][col]),
                fontsize=27,
                fontweight="bold",
                ha="center",
                va="center",
                color=TEXT_COLOR,
            )

            ax.text(
                col + 0.5,
                row + 0.68,
                labels[row][col],
                fontsize=10,
                ha="center",
                color=TEXT_COLOR,
            )

    ax.set_xlim(0, 2)
    ax.set_ylim(2, 0)

    ax.set_xticks([0.5, 1.5])

    ax.set_xticklabels([
        "Legitimate",
        "Fraudulent",
    ])

    ax.set_yticks([0.5, 1.5])

    ax.set_yticklabels([
        "Legitimate",
        "Fraudulent",
    ])

    ax.set_xlabel(
        "Predicted Class",
        color=TEXT_COLOR,
    )

    ax.set_ylabel(
        "Actual Class",
        color=TEXT_COLOR,
    )

    ax.tick_params(
        colors=TEXT_COLOR,
        length=0,
    )

    for spine in ax.spines.values():

        spine.set_visible(False)

    figure.tight_layout()

    st.pyplot(figure)


# ============================================================
# 5. Classification Performance
# ============================================================

def render_classification(
    metrics,
    details,
):

    st.subheader(
        "Classification Performance"
    )

    col1, col2, col3, col4 = st.columns(4)

    with col1:

        st.metric(
            "Accuracy",
            f"{metrics['Accuracy']:.2%}",
        )

    with col2:

        st.metric(
            "Precision",
            f"{metrics['Precision']:.2%}",
        )

    with col3:

        st.metric(
            "Fraud Recall",
            f"{metrics['Recall']:.2%}",
        )

    with col4:

        st.metric(
            "F1-Score",
            f"{metrics['F1_Score']:.4f}",
        )

    matrix_col, detail_col = st.columns(2)

    with matrix_col:

        display_confusion_matrix(metrics)

    with detail_col:

        st.subheader(
            "Detection Summary"
        )

        st.write(
            "**Fraud detected:**",
            f"{int(metrics['True_Positives'])} "
            f"/ {details['Actual_Fraud']}",
        )

        st.write(
            "**Fraud missed:**",
            int(metrics["False_Negatives"]),
        )

        st.write(
            "**False alerts:**",
            int(metrics["False_Positives"]),
        )

        st.write(
            "**Specificity:**",
            f"{details['Specificity']:.2%}",
        )

        st.write(
            "**Balanced accuracy:**",
            f"{details['Balanced_Accuracy']:.2%}",
        )

        st.write(
            "**Alert rate:**",
            f"{details['Alert_Rate']:.2%}",
        )

    st.info(
        f"Always predicting legitimate transactions "
        f"would achieve "
        f"{details['Baseline_Accuracy']:.2%} accuracy "
        f"on this dataset, while detecting no fraud. "
        f"Accuracy alone is therefore insufficient "
        f"for evaluating this model."
    )

    st.subheader(
        "Ranking Performance"
    )

    col1, col2 = st.columns(2)

    with col1:

        st.metric(
            "ROC-AUC",
            f"{metrics['ROC_AUC']:.4f}",
        )

        display_saved_figure(
            "21_final_test_roc_curve.png"
        )

    with col2:

        st.metric(
            "Average Precision",
            f"{metrics['Average_Precision']:.4f}",
        )

        display_saved_figure(
            "22_final_test_precision_recall_curve.png"
        )


# ============================================================
# 6. Probability Calibration Performance
# ============================================================

def render_calibration(metrics):

    st.subheader(
        "Probability Calibration"
    )

    st.write(
        "The final ANN uses sigmoid calibration "
        "to convert its weighted model scores into "
        "estimated fraud probabilities."
    )

    col1, col2, col3 = st.columns(3)

    with col1:

        st.metric(
            "Brier Score",
            f"{metrics['Brier_Score']:.4f}",
        )

    with col2:

        st.metric(
            "Log Loss",
            f"{metrics['Log_Loss']:.4f}",
        )

    with col3:

        st.metric(
            "Expected Calibration Error",
            f"{metrics['ECE']:.4f}",
        )

    display_saved_figure(
        "23_final_test_calibration_curve.png"
    )

    st.caption(
        "Calibration is evaluated on synthetic test data. "
        "Good calibration on this dataset does not "
        "establish calibration on real banking data."
    )


# ============================================================
# 7. Detection Cost Performance
# ============================================================

def render_cost_analysis(details):

    st.subheader(
        "Hypothetical Fraud Detection Cost"
    )

    st.info(
        "Cost assumptions: one false alert costs "
        "1 unit, and one missed fraud costs 10 units. "
        "These are illustrative assumptions, not "
        "measured financial losses."
    )

    col1, col2, col3 = st.columns(3)

    with col1:

        st.metric(
            "Baseline Cost",
            f"{details['Baseline_Cost']:,} units",
        )

    with col2:

        st.metric(
            "Model Cost",
            f"{details['Total_Cost']:,} units",
        )

    with col3:

        st.metric(
            "Cost Reduction",
            f"{details['Cost_Reduction']:.2%}",
        )

    comparison = pd.DataFrame({
        "Strategy": [
            "Best Constant Baseline",
            "FraudShield AI",
        ],
        "Cost": [
            details["Baseline_Cost"],
            details["Total_Cost"],
        ],
    })

    st.bar_chart(
        comparison.set_index("Strategy")
    )

    st.write(
        "**Illustrative cost savings:**",
        f"{details['Cost_Savings']} units",
    )

    display_saved_figure(
        "30_final_error_cost_breakdown.png"
    )


# ============================================================
# 8. Limitations and Model Transparency
# ============================================================

def render_limitations(
    metrics,
    details,
):

    st.subheader(
        "Model Limitations"
    )

    st.warning(
        "FraudShield AI is an educational prototype "
        "trained using synthetic financial transactions. "
        "It is not validated for production banking use."
    )

    st.markdown(
        """
        - The dataset does not represent a verified
          real-world banking population.
        - The recall-oriented operating mode produces
          a substantial number of false alerts.
        - Some fraudulent transactions remain undetected.
        - Model probabilities may require recalibration
          if the transaction distribution changes.
        - Human review is required before taking action.
        """
    )

    st.write(
        "**Proportion of alerts that were false:**",
        f"{details['False_Alert_Proportion']:.2%}",
    )

    st.write(
        "**Missed fraud rate:**",
        f"{details['False_Negative_Rate']:.2%}",
    )

    st.subheader(
        "Validation vs Test Performance"
    )

    display_saved_figure(
        "24_final_validation_test_comparison.png"
    )

    st.caption(
        "The final model and threshold were frozen "
        "before the independent test evaluation. "
        "The displayed test results correspond only "
        "to the Recall Oriented operating mode."
    )


# ============================================================
# 9. Main Performance Page
# ============================================================

def render_model_performance(metrics):

    st.title(
        "Model Performance"
    )

    details = calculate_performance_details(
        metrics
    )

    st.caption(
        f"Model version 1.0.0 | "
        f"Independent test dataset: "
        f"{details['Total']:,} transactions | "
        f"Recall Oriented mode"
    )

    st.success(
        "Previously finalized independent "
        "test evaluation results."
    )

    from app_components.report_exports import (
        render_performance_export
    )

    render_performance_export(
        metrics,
        details,
    )

    (
        classification_tab,
        calibration_tab,
        cost_tab,
        limitations_tab,
    ) = st.tabs([
        "Classification",
        "Calibration",
        "Cost Analysis",
        "Limitations",
    ])

    with classification_tab:

        render_classification(
            metrics,
            details,
        )

    with calibration_tab:

        render_calibration(metrics)

    with cost_tab:

        render_cost_analysis(details)

    with limitations_tab:

        render_limitations(
            metrics,
            details,
        )
