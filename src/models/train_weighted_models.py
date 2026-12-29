
import pandas as pd
import numpy as np
import joblib
import time

import matplotlib
matplotlib.use("Agg")

import matplotlib.pyplot as plt

from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier

from sklearn.utils.class_weight import compute_class_weight

from sklearn.metrics import accuracy_score, f1_score

from src.config import (
    PROCESSED_DATA_DIR,
    ARTIFACTS_DIR,
    REPORTS_DIR,
    FIGURES_DIR,
    TARGET_COLUMN,
    RANDOM_STATE
)

from src.utils.evaluation import evaluate_model


# 1. Load training datasets
X_train = pd.read_csv(
    PROCESSED_DATA_DIR / "X_train.csv"
)

y_train = pd.read_csv(
    PROCESSED_DATA_DIR / "y_train.csv"
)[TARGET_COLUMN]


# 2. Load validation datasets
X_val = pd.read_csv(
    PROCESSED_DATA_DIR / "X_val.csv"
)

y_val = pd.read_csv(
    PROCESSED_DATA_DIR / "y_val.csv"
)[TARGET_COLUMN]


# 3. Display dataset information
print("\nFraudShield AI - Class Weighting")
print("=" * 70)

print("\nTraining Dataset:", X_train.shape)
print("Validation Dataset:", X_val.shape)

print("\nOriginal Training Class Distribution:")
print(y_train.value_counts().sort_index())


# 4. Calculate balanced class weights
classes = np.unique(y_train)

weights = compute_class_weight(
    class_weight="balanced",
    classes=classes,
    y=y_train
)

class_weights = dict(zip(classes, weights))

print("\nCalculated Class Weights:")

for label, weight in class_weights.items():
    print(f"Class {label}: {weight:.4f}")

weight_ratio = (
    class_weights[1] / class_weights[0]
)

print(f"\nFraud-to-Legitimate Weight Ratio: {weight_ratio:.4f}")


# 5. Define weighted models
models = {
    "Weighted Logistic Regression": LogisticRegression(
        max_iter=1000,
        random_state=RANDOM_STATE,
        solver="lbfgs",
        class_weight="balanced",
        alpha=1.0
    ),

    "Weighted Decision Tree": DecisionTreeClassifier(
        criterion="gini",
        max_depth=None,
        min_samples_split=2,
        min_samples_leaf=1,
        class_weight="balanced",
        random_state=RANDOM_STATE
    ),

    "Weighted Random Forest": RandomForestClassifier(
        n_estimators=100,
        criterion="gini",
        max_depth=None,
        min_samples_split=2,
        min_samples_leaf=1,
        max_features="sqrt",
        bootstrap=True,
        class_weight="balanced",
        random_state=RANDOM_STATE,
        n_jobs=-1
    )
}


# 6. Create output directories
metrics_dir = REPORTS_DIR / "metrics"

comparison_dir = FIGURES_DIR / "comparison"

metrics_dir.mkdir(
    parents=True,
    exist_ok=True
)

comparison_dir.mkdir(
    parents=True,
    exist_ok=True
)

ARTIFACTS_DIR.mkdir(
    parents=True,
    exist_ok=True
)


# 7. Create results containers
all_results = []

training_results = []


# 8. Train and evaluate each weighted model
for model_name, model in models.items():

    print("\n" + "=" * 70)

    print(f"Training: {model_name}")

    print("=" * 70)

    start_time = time.perf_counter()

    model.fit(X_train, y_train)

    training_time = (
        time.perf_counter() - start_time
    )

    print("Training completed successfully!")

    print(
        f"Training Time: "
        f"{training_time:.4f} seconds"
    )


    # Generate training predictions
    y_train_pred = model.predict(X_train)

    train_accuracy = accuracy_score(
        y_train,
        y_train_pred
    )

    train_f1 = f1_score(
        y_train,
        y_train_pred,
        zero_division=0
    )


    # Generate validation predictions
    y_pred = model.predict(X_val)

    fraud_index = list(
        model.classes_
    ).index(1)

    y_score = model.predict_proba(
        X_val
    )[:, fraud_index]


    # Display prediction distribution
    print("\nValidation Prediction Distribution:")

    print(
        pd.Series(y_pred)
        .value_counts()
        .sort_index()
    )


    # Evaluate model
    results = evaluate_model(
        model_name=model_name,
        y_true=y_val,
        y_pred=y_pred,
        y_score=y_score,
        dataset_name="validation"
    )

    all_results.append(results)


    # Analyze overfitting
    print("\nOverfitting Analysis:")

    print(
        f"Training Accuracy: "
        f"{train_accuracy:.4f}"
    )

    print(
        f"Validation Accuracy: "
        f"{results['Accuracy']:.4f}"
    )

    print(
        f"Training F1-Score: "
        f"{train_f1:.4f}"
    )

    print(
        f"Validation F1-Score: "
        f"{results['F1_Score']:.4f}"
    )

    training_results.append({
        "Model": model_name,
        "Training_Accuracy": train_accuracy,
        "Validation_Accuracy": results["Accuracy"],
        "Training_F1": train_f1,
        "Validation_F1": results["F1_Score"],
        "Accuracy_Gap": (
            train_accuracy - results["Accuracy"]
        ),
        "F1_Gap": (
            train_f1 - results["F1_Score"]
        ),
        "Training_Time_Seconds": training_time
    })


    # Save trained weighted model
    filename = (
        model_name.lower()
        .replace(" ", "_")
    )

    model_path = (
        ARTIFACTS_DIR /
        f"{filename}_model.joblib"
    )

    joblib.dump(model, model_path)

    print("\nModel saved at:")
    print(model_path)


# 9. Combine weighted model results
weighted_results = pd.DataFrame(
    all_results
)

weighted_results.to_csv(
    metrics_dir /
    "weighted_model_comparison.csv",
    index=False
)

pd.DataFrame(training_results).to_csv(
    metrics_dir /
    "weighted_model_overfitting_analysis.csv",
    index=False
)


# 10. Load initial model results
initial_results = pd.read_csv(
    metrics_dir /
    "initial_model_comparison.csv"
)


# 11. Compare original and weighted models
comparison_records = []

model_names = [
    "Logistic Regression",
    "Decision Tree",
    "Random Forest"
]

for model_name in model_names:

    original = initial_results.loc[
        initial_results["Model"] == model_name
    ].iloc[0]

    weighted = weighted_results.loc[
        weighted_results["Model"]
        == f"Weighted {model_name}"
    ].iloc[0]

    comparison_records.append({
        "Model": model_name,

        "Original_Accuracy": original["Accuracy"],
        "Weighted_Accuracy": weighted["Accuracy"],

        "Original_Precision": original["Precision"],
        "Weighted_Precision": weighted["Precision"],

        "Original_Recall": original["Recall"],
        "Weighted_Recall": weighted["Recall"],

        "Original_F1": original["F1_Score"],
        "Weighted_F1": weighted["F1_Score"],

        "Original_ROC_AUC": original["ROC_AUC"],
        "Weighted_ROC_AUC": weighted["ROC_AUC"],

        "Original_AP": original["Average_Precision"],
        "Weighted_AP": weighted["Average_Precision"],

        "Original_Fraud_Detected": original["True_Positives"],
        "Weighted_Fraud_Detected": weighted["True_Positives"],

        "Original_False_Positives": original["False_Positives"],
        "Weighted_False_Positives": weighted["False_Positives"],

        "F1_Improvement": (
            weighted["F1_Score"]
            - original["F1_Score"]
        ),

        "Recall_Improvement": (
            weighted["Recall"]
            - original["Recall"]
        )
    })


# 12. Save before-and-after comparison
comparison = pd.DataFrame(
    comparison_records
)

comparison.to_csv(
    metrics_dir /
    "class_weighting_impact.csv",
    index=False
)


# 13. Display weighted model results
print("\n" + "=" * 70)

print("WEIGHTED MODEL PERFORMANCE")

print("=" * 70)

print(
    weighted_results[[
        "Model",
        "Accuracy",
        "Precision",
        "Recall",
        "F1_Score",
        "ROC_AUC",
        "Average_Precision"
    ]].round(4).to_string(index=False)
)


# 14. Display improvement comparison
print("\nClass Weighting Impact:")

print(
    comparison[[
        "Model",
        "Original_F1",
        "Weighted_F1",
        "F1_Improvement",
        "Original_Recall",
        "Weighted_Recall",
        "Recall_Improvement"
    ]].round(4).to_string(index=False)
)

print("\nFraud Detection Impact:")

print(
    comparison[[
        "Model",
        "Original_Fraud_Detected",
        "Weighted_Fraud_Detected",
        "Original_False_Positives",
        "Weighted_False_Positives"
    ]].to_string(index=False)
)


# 15. Generate before-and-after charts
chart_configs = [
    (
        "Original_F1",
        "Weighted_F1",
        "Class Weighting - F1-Score Comparison",
        "08_class_weighting_f1_comparison.png"
    ),
    (
        "Original_Recall",
        "Weighted_Recall",
        "Class Weighting - Recall Comparison",
        "09_class_weighting_recall_comparison.png"
    ),
    (
        "Original_Precision",
        "Weighted_Precision",
        "Class Weighting - Precision Comparison",
        "10_class_weighting_precision_comparison.png"
    ),
    (
        "Original_Fraud_Detected",
        "Weighted_Fraud_Detected",
        "Class Weighting - Fraud Detection Comparison",
        "11_class_weighting_fraud_detection.png"
    ),
    (
        "Original_False_Positives",
        "Weighted_False_Positives",
        "Class Weighting - False Positive Comparison",
        "12_class_weighting_false_positives.png"
    )
]

for original_col, weighted_col, title, filename in chart_configs:

    ax = comparison.set_index("Model")[
        [original_col, weighted_col]
    ].plot(
        kind="bar",
        figsize=(11, 6),
        color=["steelblue", "seagreen"]
    )

    ax.set_title(title)

    ax.set_xlabel("Machine Learning Model")

    ax.legend([
        "Original Model",
        "Weighted Model"
    ])

    if original_col in [
        "Original_F1",
        "Original_Recall",
        "Original_Precision"
    ]:
        ax.set_ylim(0, 1)

    plt.xticks(rotation=15, ha="right")

    plt.grid(axis="y", alpha=0.3)

    plt.tight_layout()

    plt.savefig(
        comparison_dir / filename,
        dpi=300,
        bbox_inches="tight"
    )

    plt.close()


# 16. Identify best weighted model
best_model = weighted_results.loc[
    weighted_results["F1_Score"].idxmax()
]

print("\nBest Weighted Model by F1-Score:")

print("Model:", best_model["Model"])

print(
    f"F1-Score: "
    f"{best_model['F1_Score']:.4f}"
)

print(
    f"Recall: "
    f"{best_model['Recall']:.4f}"
)

print(
    f"Precision: "
    f"{best_model['Precision']:.4f}"
)


# 17. Display completion message
print("\n" + "=" * 70)

print("Class weighting completed successfully!")

print("\nWeighted Models Trained: 3")

print("Comparison Charts Generated: 5")

print("\nReports saved at:")
print(metrics_dir)

print("\nCharts saved at:")
print(comparison_dir)

print("\nTraining dataset size remains unchanged.")

print("Validation dataset was not resampled.")

print("Test dataset remains untouched.")
