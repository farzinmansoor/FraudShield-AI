
import pandas as pd
import numpy as np
import joblib
import time
import json

import matplotlib
matplotlib.use("Agg")

import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.base import clone
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression

from sklearn.model_selection import (
    GridSearchCV,
    StratifiedKFold
)

from sklearn.metrics import (
    make_scorer,
    precision_score,
    recall_score,
    f1_score,
    accuracy_score
)

from src.config import (
    PROCESSED_DATA_DIR,
    ARTIFACTS_DIR,
    REPORTS_DIR,
    FIGURES_DIR,
    TARGET_COLUMN,
    RANDOM_STATE
)

from src.utils.evaluation import evaluate_model


# 1. Load original training and validation data
train_df = pd.read_csv(
    PROCESSED_DATA_DIR / "train.csv"
)

val_df = pd.read_csv(
    PROCESSED_DATA_DIR / "validation.csv"
)


# 2. Load existing preprocessor
saved_preprocessor = joblib.load(
    ARTIFACTS_DIR / "preprocessor.joblib"
)

input_features = list(
    saved_preprocessor.feature_names_in_
)


# 3. Separate input features and target
X_train = train_df[input_features].copy()

y_train = train_df[TARGET_COLUMN].copy()

X_val = val_df[input_features].copy()

y_val = val_df[TARGET_COLUMN].copy()


# 4. Display dataset information
print("\nFraudShield AI - Logistic Regression Tuning")
print("=" * 70)

print("\nTraining Dataset:", X_train.shape)

print("Validation Dataset:", X_val.shape)

print("\nTraining Class Distribution:")
print(y_train.value_counts().sort_index())


# 5. Create leakage-safe pipeline
pipeline = Pipeline([
    (
        "preprocessor",
        clone(saved_preprocessor)
    ),
    (
        "model",
        LogisticRegression(
            max_iter=2000,
            random_state=RANDOM_STATE
        )
    )
])


# 6. Define parameter grid
param_grid = {
    "model__alpha": [
        0.001,
        0.01,
        0.1,
        1.0,
        10.0,
        100.0,
        1000.0
    ],

    "model__class_weight": [
        None,
        {0: 1, 1: 2},
        {0: 1, 1: 4},
        {0: 1, 1: 6},
        {0: 1, 1: 8},
        {0: 1, 1: 10},
        "balanced",
        {0: 1, 1: 15},
        {0: 1, 1: 20}
    ],

    "model__solver": [
        "lbfgs",
        "newton-cg"
    ]
}


# 7. Calculate total combinations
total_combinations = int(
    np.prod([
        len(values)
        for values in param_grid.values()
    ])
)

print("\nParameter Grid:")

for parameter, values in param_grid.items():

    print(f"\n{parameter}:")

    print(values)

print("\nTotal Parameter Combinations:")
print(total_combinations)


# 8. Configure cross-validation
cv = StratifiedKFold(
    n_splits=5,
    shuffle=True,
    random_state=RANDOM_STATE
)

print("\nCross-Validation Folds:", cv.n_splits)

print(
    "Total CV Training Runs:",
    total_combinations * cv.n_splits
)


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


# 10. Configure GridSearchCV
grid_search = GridSearchCV(
    estimator=pipeline,
    param_grid=param_grid,
    scoring=scoring,
    refit="f1",
    cv=cv,
    n_jobs=-1,
    verbose=1,
    return_train_score=True,
    error_score="raise"
)


# 11. Run hyperparameter tuning
print("\nStarting GridSearchCV...")

start_time = time.perf_counter()

grid_search.fit(
    X_train,
    y_train
)

tuning_time = (
    time.perf_counter() - start_time
)

print("\nGridSearchCV completed successfully!")

print(
    f"Total Tuning Time: "
    f"{tuning_time:.4f} seconds"
)


# 12. Display best parameters
print("\nBest Hyperparameters:")

for parameter, value in (
    grid_search.best_params_.items()
):

    print(f"{parameter}: {value}")

print(
    f"\nBest Mean CV F1-Score: "
    f"{grid_search.best_score_:.4f}"
)


# 13. Extract complete grid search results
cv_results = pd.DataFrame(
    grid_search.cv_results_
)

cv_results = cv_results.sort_values(
    by="rank_test_f1"
).reset_index(drop=True)

assert len(cv_results) == total_combinations

assert np.isfinite(
    cv_results["mean_test_f1"]
).all()


# 14. Display top 10 configurations
display_columns = [
    "rank_test_f1",
    "param_model__alpha",
    "param_model__class_weight",
    "param_model__solver",
    "mean_test_accuracy",
    "mean_test_precision",
    "mean_test_recall",
    "mean_test_f1",
    "std_test_f1",
    "mean_test_roc_auc",
    "mean_test_average_precision"
]

print("\nTop 10 Hyperparameter Configurations:")

print(
    cv_results[display_columns]
    .head(10)
    .round(4)
    .to_string(index=False)
)


# 15. Extract best fitted pipeline
best_pipeline = grid_search.best_estimator_

best_index = grid_search.best_index_

best_cv_results = grid_search.cv_results_


# 16. Display best cross-validation metrics
print("\nBest Configuration CV Performance:")

for metric in scoring:

    mean_score = best_cv_results[
        f"mean_test_{metric}"
    ][best_index]

    std_score = best_cv_results[
        f"std_test_{metric}"
    ][best_index]

    print(
        f"{metric.upper():20s}: "
        f"{mean_score:.4f} "
        f"+/- {std_score:.4f}"
    )


# 17. Generate training predictions
y_train_pred = best_pipeline.predict(
    X_train
)

train_accuracy = accuracy_score(
    y_train,
    y_train_pred
)

train_f1 = f1_score(
    y_train,
    y_train_pred,
    zero_division=0
)


# 18. Evaluate on external validation data
y_pred = best_pipeline.predict(
    X_val
)

fraud_index = list(
    best_pipeline.classes_
).index(1)

y_score = best_pipeline.predict_proba(
    X_val
)[:, fraud_index]

print("\nValidation Prediction Distribution:")

print(
    pd.Series(y_pred)
    .value_counts()
    .sort_index()
)

results = evaluate_model(
    model_name="Tuned Logistic Regression",
    y_true=y_val,
    y_pred=y_pred,
    y_score=y_score,
    dataset_name="validation"
)


# 19. Analyze overfitting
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

print(
    f"F1 Gap: "
    f"{train_f1 - results['F1_Score']:.4f}"
)


# 20. Create output directories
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

ARTIFACTS_DIR.mkdir(
    parents=True,
    exist_ok=True
)


# 21. Save complete grid search results
cv_results.to_csv(
    metrics_dir /
    "logistic_regression_grid_search_results.csv",
    index=False
)

cv_results[display_columns].head(10).to_csv(
    metrics_dir /
    "logistic_regression_top_configurations.csv",
    index=False
)


# 22. Save best parameters
with open(
    metrics_dir /
    "logistic_regression_best_params.json",
    "w"
) as file:

    json.dump(
        grid_search.best_params_,
        file,
        indent=4
    )


# 23. Save complete fitted pipeline
model_path = (
    ARTIFACTS_DIR /
    "tuned_logistic_regression_pipeline.joblib"
)

joblib.dump(
    best_pipeline,
    model_path
)

print("\nTuned Pipeline Saved At:")
print(model_path)


# 24. Save tuning summary
tuning_summary = {
    "Model": "Tuned Logistic Regression",

    "Parameter_Combinations": total_combinations,

    "CV_Training_Runs": (
        total_combinations * cv.n_splits
    ),

    "Best_CV_F1": grid_search.best_score_,

    "Best_CV_F1_Std": best_cv_results[
        "std_test_f1"
    ][best_index],

    "Best_CV_Recall": best_cv_results[
        "mean_test_recall"
    ][best_index],

    "Best_CV_Precision": best_cv_results[
        "mean_test_precision"
    ][best_index],

    "Best_CV_ROC_AUC": best_cv_results[
        "mean_test_roc_auc"
    ][best_index],

    "Best_CV_AP": best_cv_results[
        "mean_test_average_precision"
    ][best_index],

    "Training_Accuracy": train_accuracy,

    "Training_F1": train_f1,

    "Validation_Accuracy": results["Accuracy"],

    "Validation_Precision": results["Precision"],

    "Validation_Recall": results["Recall"],

    "Validation_F1": results["F1_Score"],

    "Validation_ROC_AUC": results["ROC_AUC"],

    "Validation_AP": results["Average_Precision"],

    "F1_Gap": (
        train_f1 - results["F1_Score"]
    ),

    "Tuning_Time_Seconds": tuning_time
}

pd.DataFrame([tuning_summary]).to_csv(
    metrics_dir /
    "logistic_regression_tuning_summary.csv",
    index=False
)


# 25. Compare previous Logistic Regression models
previous_results = pd.read_csv(
    REPORTS_DIR /
    "metrics" /
    "all_model_comparison.csv"
)

previous_names = [
    "Logistic Regression",
    "Weighted Logistic Regression",
    "ROS Logistic Regression",
    "SMOTENC Logistic Regression"
]

previous_lr = previous_results.loc[
    previous_results["Model"].isin(
        previous_names
    )
].copy()

comparison = pd.concat(
    [
        previous_lr,
        pd.DataFrame([results])
    ],
    ignore_index=True
)

comparison = comparison.sort_values(
    by="F1_Score",
    ascending=False
).reset_index(drop=True)

comparison.to_csv(
    metrics_dir /
    "logistic_regression_optimization_comparison.csv",
    index=False
)

print("\nLogistic Regression Optimization Comparison:")

print(
    comparison[[
        "Model",
        "Accuracy",
        "Precision",
        "Recall",
        "F1_Score",
        "ROC_AUC",
        "Average_Precision"
    ]].round(4).to_string(index=False)
)


# 26. Compare tuned and weighted models
previous_weighted = previous_lr.loc[
    previous_lr["Model"]
    == "Weighted Logistic Regression"
].iloc[0]

print("\nImprovement Over Weighted Logistic Regression:")

for metric in [
    "Accuracy",
    "Precision",
    "Recall",
    "F1_Score",
    "ROC_AUC",
    "Average_Precision"
]:

    difference = (
        results[metric]
        - previous_weighted[metric]
    )

    print(
        f"{metric:20s}: "
        f"{difference:+.4f}"
    )

print("\nFraud Detection Comparison:")

print(
    comparison[[
        "Model",
        "True_Positives",
        "False_Negatives",
        "False_Positives"
    ]].to_string(index=False)
)


# 27. Generate top configurations chart
top_results = cv_results.head(10).copy()

labels = [
    f"Configuration {i}"
    for i in range(1, len(top_results) + 1)
]

plt.figure(figsize=(11, 7))

plt.barh(
    labels,
    top_results["mean_test_f1"],
    xerr=top_results["std_test_f1"],
    capsize=4,
    color="steelblue"
)

plt.gca().invert_yaxis()

plt.title(
    "Logistic Regression - Top 10 Configurations"
)

plt.xlabel(
    "Mean CV F1-Score +/- Standard Deviation"
)

plt.xlim(left=0)

plt.tight_layout()

plt.savefig(
    figures_dir /
    "06_logistic_regression_top_configurations.png",
    dpi=300,
    bbox_inches="tight"
)

plt.close()


# 28. Generate regularization and class weight heatmap
heatmap_data = cv_results.copy()

heatmap_data["Class_Weight"] = (
    heatmap_data["param_model__class_weight"]
    .apply(
        lambda value:
        str(value[1])
        if isinstance(value, dict)
        else str(value)
    )
)

best_solver = grid_search.best_params_[
    "model__solver"
]

heatmap_data = heatmap_data.loc[
    heatmap_data["param_model__solver"]
    == best_solver
]

heatmap_table = heatmap_data.pivot_table(
    index="Class_Weight",
    columns="param_model__alpha",
    values="mean_test_f1",
    aggfunc="mean"
)

weight_order = [
    "None",
    "2",
    "4",
    "6",
    "8",
    "10",
    "balanced",
    "15",
    "20"
]

heatmap_table = heatmap_table.reindex(
    weight_order
)

plt.figure(figsize=(12, 8))

sns.heatmap(
    heatmap_table,
    annot=True,
    fmt=".4f",
    cmap="YlGnBu"
)

plt.title(
    f"Logistic Regression Grid Search - {best_solver}"
)

plt.xlabel("Alpha")

plt.ylabel("Fraud Class Weight")

plt.tight_layout()

plt.savefig(
    figures_dir /
    "07_logistic_regression_parameter_heatmap.png",
    dpi=300,
    bbox_inches="tight"
)

plt.close()


# 29. Generate model comparison chart
ax = comparison.set_index("Model")[
    ["Precision", "Recall", "F1_Score"]
].plot(
    kind="barh",
    figsize=(12, 7)
)

ax.invert_yaxis()

ax.set_xlim(0, 1)

ax.set_title(
    "Logistic Regression - Optimization Comparison"
)

ax.set_xlabel("Metric Score")

ax.legend([
    "Precision",
    "Recall",
    "F1-Score"
])

plt.tight_layout()

plt.savefig(
    figures_dir /
    "08_logistic_regression_optimization_comparison.png",
    dpi=300,
    bbox_inches="tight"
)

plt.close()


# 30. Generate fraud detection comparison chart
ax = comparison.set_index("Model")[
    [
        "True_Positives",
        "False_Negatives",
        "False_Positives"
    ]
].plot(
    kind="barh",
    figsize=(12, 7)
)

ax.invert_yaxis()

ax.set_title(
    "Logistic Regression - Fraud Detection Comparison"
)

ax.set_xlabel("Number of Transactions")

ax.legend([
    "Fraud Detected",
    "Fraud Missed",
    "False Positives"
])

plt.tight_layout()

plt.savefig(
    figures_dir /
    "09_logistic_regression_fraud_detection.png",
    dpi=300,
    bbox_inches="tight"
)

plt.close()


# 31. Verify saved pipeline
loaded_pipeline = joblib.load(
    model_path
)

loaded_predictions = loaded_pipeline.predict(
    X_val
)

loaded_scores = loaded_pipeline.predict_proba(
    X_val
)[:, fraud_index]

assert np.array_equal(
    loaded_predictions,
    y_pred
)

assert np.allclose(
    loaded_scores,
    y_score
)

print("\nSaved pipeline verification passed!")


# 32. Completion message
print("\n" + "=" * 70)

print("Logistic Regression tuning completed successfully!")

print("\nParameter Combinations:", total_combinations)

print(
    "CV Training Runs:",
    total_combinations * cv.n_splits
)

print("Generated Optimization Reports: 5")

print("Generated Optimization Charts: 4")

print("\nReports saved at:")
print(metrics_dir)

print("\nCharts saved at:")
print(figures_dir)

print("\nBest fitted pipeline saved at:")
print(model_path)

print("\nPreprocessing fitted independently in each fold.")

print("External validation was not used during grid search.")

print("Test dataset remains untouched.")

print("Original model artifacts remain unchanged.")
