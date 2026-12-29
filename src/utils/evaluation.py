
import re
import pandas as pd
import numpy as np

import matplotlib
matplotlib.use("Agg")

import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    average_precision_score,
    confusion_matrix,
    classification_report,
    roc_curve,
    precision_recall_curve
)

from src.config import REPORTS_DIR, FIGURES_DIR


# 1. Define output directories
METRICS_DIR = REPORTS_DIR / "metrics"
MODEL_FIGURES_DIR = FIGURES_DIR / "models"

METRICS_DIR.mkdir(parents=True, exist_ok=True)

MODEL_FIGURES_DIR.mkdir(
    parents=True,
    exist_ok=True
)


# 2. Create reusable model evaluation function
def evaluate_model(
    model_name,
    y_true,
    y_pred,
    y_score=None,
    dataset_name="validation"
):

    y_true = np.asarray(y_true).ravel()
    y_pred = np.asarray(y_pred).ravel()

    if y_score is not None:
        y_score = np.asarray(y_score).ravel()

    print("\n" + "=" * 60)
    print(f"Model: {model_name}")
    print(f"Dataset: {dataset_name}")
    print("=" * 60)


    # 3. Calculate classification metrics
    accuracy = accuracy_score(y_true, y_pred)

    precision = precision_score(
        y_true,
        y_pred,
        zero_division=0
    )

    recall = recall_score(
        y_true,
        y_pred,
        zero_division=0
    )

    f1 = f1_score(
        y_true,
        y_pred,
        zero_division=0
    )


    # 4. Calculate score-based metrics
    roc_auc = None
    average_precision = None

    if (
        y_score is not None
        and len(np.unique(y_true)) == 2
    ):

        roc_auc = roc_auc_score(
            y_true,
            y_score
        )

        average_precision = average_precision_score(
            y_true,
            y_score
        )


    # 5. Calculate confusion matrix
    cm = confusion_matrix(
        y_true,
        y_pred,
        labels=[0, 1]
    )

    tn, fp, fn, tp = cm.ravel()


    # 6. Store all evaluation metrics
    results = {
        "Model": model_name,
        "Dataset": dataset_name,
        "Accuracy": accuracy,
        "Precision": precision,
        "Recall": recall,
        "F1_Score": f1,
        "ROC_AUC": roc_auc,
        "Average_Precision": average_precision,
        "True_Negatives": tn,
        "False_Positives": fp,
        "False_Negatives": fn,
        "True_Positives": tp
    }


    # 7. Display evaluation metrics
    print("\nPerformance Metrics:")

    print(f"Accuracy:  {accuracy:.4f}")
    print(f"Precision: {precision:.4f}")
    print(f"Recall:    {recall:.4f}")
    print(f"F1-Score:  {f1:.4f}")

    if roc_auc is not None:
        print(f"ROC-AUC:   {roc_auc:.4f}")

    if average_precision is not None:
        print(
            f"Average Precision: "
            f"{average_precision:.4f}"
        )


    # 8. Display classification report
    print("\nClassification Report:")

    print(
        classification_report(
            y_true,
            y_pred,
            labels=[0, 1],
            target_names=[
                "Legitimate",
                "Fraudulent"
            ],
            zero_division=0
        )
    )


    # 9. Display confusion matrix
    print("\nConfusion Matrix:")
    print(cm)

    print("\nConfusion Matrix Details:")

    print("True Negatives:", tn)
    print("False Positives:", fp)
    print("False Negatives:", fn)
    print("True Positives:", tp)


    # 10. Create safe output filename
    filename = re.sub(
        r"[^a-z0-9]+",
        "_",
        f"{model_name}_{dataset_name}".lower()
    ).strip("_")


    # 11. Save confusion matrix visualization
    plt.figure(figsize=(7, 6))

    sns.heatmap(
        cm,
        annot=True,
        fmt="d",
        cmap="Blues",
        cbar=False,
        xticklabels=[
            "Legitimate",
            "Fraudulent"
        ],
        yticklabels=[
            "Legitimate",
            "Fraudulent"
        ]
    )

    plt.title(
        f"{model_name} - Confusion Matrix"
    )

    plt.xlabel("Predicted Class")
    plt.ylabel("Actual Class")

    plt.tight_layout()

    plt.savefig(
        MODEL_FIGURES_DIR /
        f"{filename}_confusion_matrix.png",
        dpi=300,
        bbox_inches="tight"
    )

    plt.close()


    # 12. Save ROC curve
    if roc_auc is not None:

        fpr, tpr, _ = roc_curve(
            y_true,
            y_score
        )

        plt.figure(figsize=(8, 6))

        plt.plot(
            fpr,
            tpr,
            linewidth=2,
            label=f"ROC-AUC = {roc_auc:.4f}"
        )

        plt.plot(
            [0, 1],
            [0, 1],
            linestyle="--",
            color="gray",
            label="Random Classifier"
        )

        plt.title(f"{model_name} - ROC Curve")

        plt.xlabel("False Positive Rate")
        plt.ylabel("True Positive Rate")

        plt.legend()
        plt.grid(alpha=0.3)
        plt.tight_layout()

        plt.savefig(
            MODEL_FIGURES_DIR /
            f"{filename}_roc_curve.png",
            dpi=300,
            bbox_inches="tight"
        )

        plt.close()


    # 13. Save precision-recall curve
    if average_precision is not None:

        pr_precision, pr_recall, _ = (
            precision_recall_curve(
                y_true,
                y_score
            )
        )

        fraud_rate = np.mean(y_true == 1)

        plt.figure(figsize=(8, 6))

        plt.step(
            pr_recall,
            pr_precision,
            where="post",
            linewidth=2,
            label=(
                f"Average Precision = "
                f"{average_precision:.4f}"
            )
        )

        plt.axhline(
            y=fraud_rate,
            linestyle="--",
            color="gray",
            label=(
                f"Baseline = {fraud_rate:.4f}"
            )
        )

        plt.title(
            f"{model_name} - Precision-Recall Curve"
        )

        plt.xlabel("Recall")
        plt.ylabel("Precision")

        plt.legend()
        plt.grid(alpha=0.3)
        plt.tight_layout()

        plt.savefig(
            MODEL_FIGURES_DIR /
            f"{filename}_precision_recall_curve.png",
            dpi=300,
            bbox_inches="tight"
        )

        plt.close()


    # 14. Save evaluation metrics
    results_df = pd.DataFrame([results])

    results_path = (
        METRICS_DIR /
        f"{filename}_metrics.csv"
    )

    results_df.to_csv(
        results_path,
        index=False
    )

    print("\nEvaluation results saved at:")
    print(results_path)

    print("\nModel evaluation completed successfully!")

    return results
