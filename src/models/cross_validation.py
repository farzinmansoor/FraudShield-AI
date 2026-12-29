
import pandas as pd
import numpy as np
import joblib
import time

import matplotlib
matplotlib.use("Agg")

import matplotlib.pyplot as plt

from sklearn.base import clone

from sklearn.pipeline import Pipeline

from sklearn.model_selection import (
    StratifiedKFold,
    cross_validate
)

from sklearn.metrics import (
    make_scorer,
    precision_score,
    recall_score,
    f1_score
)

from sklearn.dummy import DummyClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier

from src.config import (
    PROCESSED_DATA_DIR,
    ARTIFACTS_DIR,
    REPORTS_DIR,
    FIGURES_DIR,
    TARGET_COLUMN,
    RANDOM_STATE
)


# 1. Load original training dataset
train_df = pd.read_csv(
    PROCESSED_DATA_DIR / "train.csv"
)


# 2. Load existing preprocessor
saved_preprocessor = joblib.load(
    ARTIFACTS_DIR / "preprocessor.joblib"
)

input_features = list(
    saved_preprocessor.feature_names_in_
)


# 3. Separate input features and target
X_train = train_df[
    input_features
].copy()

y_train = train_df[
    TARGET_COLUMN
].copy()


# 4. Display dataset information
print("\nFraudShield AI - Cross-Validation")
print("=" * 70)

print("\nTraining Dataset:", X_train.shape)

print("\nTarget Shape:", y_train.shape)

print("\nClass Distribution:")
print(y_train.value_counts().sort_index())

print("\nFraud Rate:")
print(f"{y_train.mean() * 100:.2f}%")


# 5. Validate training dataset
assert len(X_train) == len(y_train)

assert not X_train.isna().any().any()

assert not y_train.isna().any()

assert set(y_train.unique()) == {0, 1}

print("\nDataset validation checks passed!")


# 6. Configure Stratified K-Fold
cv = StratifiedKFold(
    n_splits=5,
    shuffle=True,
    random_state=RANDOM_STATE
)

print("\nCross-Validation Configuration:")

print("Number of Folds:", cv.n_splits)

print("Shuffle:", cv.shuffle)

print("Random State:", RANDOM_STATE)


# 7. Analyze fold distributions
fold_records = []

validation_indices = []

print("\nFold Distribution:")

for fold, (train_index, val_index) in enumerate(
    cv.split(X_train, y_train),
    start=1
):

    fold_y_train = y_train.iloc[
        train_index
    ]

    fold_y_val = y_train.iloc[
        val_index
    ]

    # Ensure fold training and validation
    # indices do not overlap.

    assert len(
        set(train_index).intersection(
            set(val_index)
        )
    ) == 0

    validation_indices.extend(
        val_index.tolist()
    )

    fold_records.append({
        "Fold": fold,

        "Training_Samples": len(
            train_index
        ),

        "Validation_Samples": len(
            val_index
        ),

        "Training_Legitimate": int(
            (fold_y_train == 0).sum()
        ),

        "Training_Fraud": int(
            (fold_y_train == 1).sum()
        ),

        "Validation_Legitimate": int(
            (fold_y_val == 0).sum()
        ),

        "Validation_Fraud": int(
            (fold_y_val == 1).sum()
        ),

        "Training_Fraud_Rate": (
            fold_y_train.mean()
        ),

        "Validation_Fraud_Rate": (
            fold_y_val.mean()
        )
    })

fold_distribution = pd.DataFrame(
    fold_records
)

print(
    fold_distribution
    .round(4)
    .to_string(index=False)
)


# 8. Verify complete fold coverage
assert len(validation_indices) == len(
    X_train
)

assert len(set(validation_indices)) == len(
    X_train
)

assert set(validation_indices) == set(
    range(len(X_train))
)

print("\nAll fold validation checks passed!")


# 9. Define evaluation metrics
scoring = {
    "accuracy": "accuracy",

    "precision": make_scorer(
        precision_score,
        zero_division=0
    ),

    "recall": make_scorer(
        recall_score,
        zero_division=0
    ),

    "f1": make_scorer(
        f1_score,
        zero_division=0
    ),

    "roc_auc": "roc_auc",

    "average_precision": "average_precision"
}


# 10. Define model configurations
models = {

    "Baseline": DummyClassifier(
        strategy="most_frequent",
        random_state=RANDOM_STATE
    ),

    "Logistic Regression": LogisticRegression(
        max_iter=1000,
        solver="lbfgs",
        alpha=1.0,
        class_weight=None,
        random_state=RANDOM_STATE
    ),

    "Weighted Logistic Regression": LogisticRegression(
        max_iter=1000,
        solver="lbfgs",
        alpha=1.0,
        class_weight="balanced",
        random_state=RANDOM_STATE
    ),

    "Decision Tree": DecisionTreeClassifier(
        criterion="gini",
        max_depth=None,
        min_samples_split=2,
        min_samples_leaf=1,
        class_weight=None,
        random_state=RANDOM_STATE
    ),

    "Weighted Decision Tree": DecisionTreeClassifier(
        criterion="gini",
        max_depth=None,
        min_samples_split=2,
        min_samples_leaf=1,
        class_weight="balanced",
        random_state=RANDOM_STATE
    ),

    "Random Forest": RandomForestClassifier(
        n_estimators=100,
        criterion="gini",
        max_depth=None,
        min_samples_split=2,
        min_samples_leaf=1,
        max_features="sqrt",
        bootstrap=True,
        class_weight=None,
        random_state=RANDOM_STATE,
        n_jobs=-1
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


# 11. Create output directories
metrics_dir = (
    REPORTS_DIR / "metrics" / "optimization"
)

figures_dir = (
    FIGURES_DIR / "optimization"
)

metrics_dir.mkdir(
    parents=True,
    exist_ok=True
)

figures_dir.mkdir(
    parents=True,
    exist_ok=True
)


# 12. Save fold distribution
fold_distribution.to_csv(
    metrics_dir /
    "cross_validation_fold_distribution.csv",
    index=False
)


# 13. Create result containers
summary_records = []

detailed_records = []


# 14. Perform cross-validation
for model_name, estimator in models.items():

    print("\n" + "=" * 70)

    print("Cross-Validating:", model_name)

    print("=" * 70)


    # Clone removes previously fitted state.
    # Preprocessing is fitted independently
    # within each training fold.

    pipeline = Pipeline([
        (
            "preprocessor",
            clone(saved_preprocessor)
        ),
        (
            "model",
            clone(estimator)
        )
    ])


    start_time = time.perf_counter()

    scores = cross_validate(
        estimator=pipeline,
        X=X_train,
        y=y_train,
        cv=cv,
        scoring=scoring,
        return_train_score=True,
        n_jobs=1,
        error_score="raise"
    )

    elapsed_time = (
        time.perf_counter() - start_time
    )


    # 15. Store individual fold results
    for fold_index in range(cv.n_splits):

        fold_result = {
            "Model": model_name,
            "Fold": fold_index + 1
        }

        for metric in scoring:

            fold_result[
                f"Train_{metric}"
            ] = scores[
                f"train_{metric}"
            ][fold_index]

            fold_result[
                f"Validation_{metric}"
            ] = scores[
                f"test_{metric}"
            ][fold_index]

        fold_result["Fit_Time"] = (
            scores["fit_time"][fold_index]
        )

        detailed_records.append(
            fold_result
        )


    # 16. Calculate summary statistics
    summary = {
        "Model": model_name
    }

    for metric in scoring:

        validation_scores = scores[
            f"test_{metric}"
        ]

        training_scores = scores[
            f"train_{metric}"
        ]

        summary[
            f"Mean_{metric}"
        ] = np.mean(
            validation_scores
        )

        summary[
            f"Std_{metric}"
        ] = np.std(
            validation_scores
        )

        summary[
            f"Mean_Train_{metric}"
        ] = np.mean(
            training_scores
        )


    # 17. Calculate overfitting gap
    summary["F1_Gap"] = (
        summary["Mean_Train_f1"]
        - summary["Mean_f1"]
    )

    summary["Mean_Fit_Time"] = np.mean(
        scores["fit_time"]
    )

    summary["Total_CV_Time"] = elapsed_time

    summary_records.append(summary)


    # 18. Display individual fold scores
    print("\nIndividual Fold F1-Scores:")

    for index, score in enumerate(
        scores["test_f1"],
        start=1
    ):

        print(
            f"Fold {index}: {score:.4f}"
        )


    # 19. Display mean performance
    print("\nCross-Validation Performance:")

    for metric in scoring:

        mean_score = summary[
            f"Mean_{metric}"
        ]

        std_score = summary[
            f"Std_{metric}"
        ]

        print(
            f"{metric.upper():20s}: "
            f"{mean_score:.4f} "
            f"+/- {std_score:.4f}"
        )

    print("\nOverfitting Analysis:")

    print(
        f"Mean Training F1: "
        f"{summary['Mean_Train_f1']:.4f}"
    )

    print(
        f"Mean Validation F1: "
        f"{summary['Mean_f1']:.4f}"
    )

    print(
        f"F1 Gap: "
        f"{summary['F1_Gap']:.4f}"
    )

    print(
        f"\nTotal CV Time: "
        f"{elapsed_time:.4f} seconds"
    )


# 20. Combine all results
summary_df = pd.DataFrame(
    summary_records
)

detailed_df = pd.DataFrame(
    detailed_records
)


# 21. Rank models by mean F1-score
summary_df = summary_df.sort_values(
    by="Mean_f1",
    ascending=False
).reset_index(drop=True)


# 22. Validate result completeness
assert len(summary_df) == 7

assert len(detailed_df) == 35

assert detailed_df.groupby(
    "Model"
).size().eq(5).all()

assert np.isfinite(
    summary_df.select_dtypes(
        include="number"
    ).to_numpy()
).all()


# 23. Save cross-validation results
summary_df.to_csv(
    metrics_dir /
    "cross_validation_summary.csv",
    index=False
)

detailed_df.to_csv(
    metrics_dir /
    "cross_validation_detailed_results.csv",
    index=False
)


# 24. Display complete model comparison
display_columns = [
    "Model",
    "Mean_accuracy",
    "Mean_precision",
    "Mean_recall",
    "Mean_f1",
    "Std_f1",
    "Mean_roc_auc",
    "Mean_average_precision"
]

print("\n" + "=" * 70)

print("CROSS-VALIDATION MODEL COMPARISON")

print("=" * 70)

print(
    summary_df[display_columns]
    .round(4)
    .to_string(index=False)
)


# 25. Display overfitting comparison
print("\nCross-Validation Overfitting Analysis:")

print(
    summary_df[[
        "Model",
        "Mean_Train_f1",
        "Mean_f1",
        "F1_Gap"
    ]].round(4).to_string(index=False)
)


# 26. Compare previous holdout results
previous_results = pd.read_csv(
    REPORTS_DIR /
    "metrics" /
    "all_model_comparison.csv"
)

holdout_comparison = summary_df.merge(
    previous_results[[
        "Model",
        "F1_Score",
        "ROC_AUC",
        "Average_Precision"
    ]],
    on="Model",
    how="left",
    validate="one_to_one"
)

holdout_comparison = (
    holdout_comparison.rename(columns={
        "F1_Score": "Holdout_F1",
        "ROC_AUC": "Holdout_ROC_AUC",
        "Average_Precision": "Holdout_AP"
    })
)

assert holdout_comparison[
    "Holdout_F1"
].notna().all()

holdout_comparison["F1_Difference"] = (
    holdout_comparison["Mean_f1"]
    - holdout_comparison["Holdout_F1"]
)

holdout_comparison.to_csv(
    metrics_dir /
    "cross_validation_vs_holdout.csv",
    index=False
)

print("\nCross-Validation vs Previous Holdout:")

print(
    holdout_comparison[[
        "Model",
        "Holdout_F1",
        "Mean_f1",
        "Std_f1",
        "F1_Difference"
    ]].round(4).to_string(index=False)
)


# 27. Generate mean F1-score chart
plt.figure(figsize=(12, 7))

plt.barh(
    summary_df["Model"],
    summary_df["Mean_f1"],
    xerr=summary_df["Std_f1"],
    capsize=5,
    color="steelblue"
)

plt.gca().invert_yaxis()

plt.title(
    "Cross-Validation - Mean F1-Score"
)

plt.xlabel(
    "Mean F1-Score +/- Standard Deviation"
)

plt.xlim(left=0)

plt.tight_layout()

plt.savefig(
    figures_dir /
    "01_cross_validation_f1.png",
    dpi=300,
    bbox_inches="tight"
)

plt.close()


# 28. Generate fold-wise F1-score chart
plt.figure(figsize=(12, 7))

for model_name in models:

    model_folds = detailed_df.loc[
        detailed_df["Model"] == model_name
    ]

    plt.plot(
        model_folds["Fold"],
        model_folds["Validation_f1"],
        marker="o",
        linewidth=2,
        label=model_name
    )

plt.title(
    "Cross-Validation - Fold-wise F1-Score"
)

plt.xlabel("Fold")

plt.ylabel("F1-Score")

plt.xticks(range(1, 6))

plt.legend()

plt.grid(alpha=0.3)

plt.tight_layout()

plt.savefig(
    figures_dir /
    "02_fold_wise_f1.png",
    dpi=300,
    bbox_inches="tight"
)

plt.close()


# 29. Generate overfitting chart
ax = summary_df.set_index("Model")[
    ["Mean_Train_f1", "Mean_f1"]
].plot(
    kind="barh",
    figsize=(12, 7),
    color=["steelblue", "tomato"]
)

ax.invert_yaxis()

ax.set_xlim(0, 1.05)

ax.set_title(
    "Cross-Validation - Overfitting Analysis"
)

ax.set_xlabel("Mean F1-Score")

ax.legend([
    "Training F1",
    "Fold Validation F1"
])

plt.tight_layout()

plt.savefig(
    figures_dir /
    "03_cross_validation_overfitting.png",
    dpi=300,
    bbox_inches="tight"
)

plt.close()


# 30. Generate ranking metrics chart
ax = summary_df.set_index("Model")[
    ["Mean_roc_auc", "Mean_average_precision"]
].plot(
    kind="barh",
    figsize=(12, 7),
    color=["steelblue", "seagreen"]
)

ax.invert_yaxis()

ax.set_xlim(0, 1)

ax.set_title(
    "Cross-Validation - Ranking Metrics"
)

ax.set_xlabel("Mean Metric Score")

ax.legend([
    "ROC-AUC",
    "Average Precision"
])

plt.tight_layout()

plt.savefig(
    figures_dir /
    "04_cross_validation_ranking_metrics.png",
    dpi=300,
    bbox_inches="tight"
)

plt.close()


# 31. Generate holdout comparison chart
ax = holdout_comparison.set_index("Model")[
    ["Holdout_F1", "Mean_f1"]
].plot(
    kind="barh",
    figsize=(12, 7),
    color=["darkorange", "steelblue"]
)

ax.invert_yaxis()

ax.set_title(
    "Previous Holdout vs Cross-Validation F1"
)

ax.set_xlabel("F1-Score")

ax.legend([
    "Previous Holdout",
    "Mean Cross-Validation"
])

plt.tight_layout()

plt.savefig(
    figures_dir /
    "05_cross_validation_vs_holdout.png",
    dpi=300,
    bbox_inches="tight"
)

plt.close()


# 32. Identify leading model
best_model = summary_df.iloc[0]

print("\nBest Model by Mean CV F1-Score:")

print("Model:", best_model["Model"])

print(
    f"Mean F1-Score: "
    f"{best_model['Mean_f1']:.4f}"
)

print(
    f"F1 Standard Deviation: "
    f"{best_model['Std_f1']:.4f}"
)

print(
    f"Mean Recall: "
    f"{best_model['Mean_recall']:.4f}"
)

print(
    f"Mean Precision: "
    f"{best_model['Mean_precision']:.4f}"
)

print(
    f"Mean ROC-AUC: "
    f"{best_model['Mean_roc_auc']:.4f}"
)

print(
    f"Mean Average Precision: "
    f"{best_model['Mean_average_precision']:.4f}"
)


# 33. Completion message
print("\n" + "=" * 70)

print("All result validation checks passed!")

print("Cross-validation completed successfully!")

print("\nModels Evaluated: 7")

print("Folds per Model: 5")

print("Total Training Runs: 35")

print("Generated CSV Reports: 4")

print("Generated Charts: 5")

print("\nReports saved at:")
print(metrics_dir)

print("\nCharts saved at:")
print(figures_dir)

print("\nPreprocessing fitted independently in each fold.")

print("External validation dataset was not used for CV.")

print("Test dataset remains untouched.")

print("Original saved models remain unchanged.")
