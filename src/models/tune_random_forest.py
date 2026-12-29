
import pandas as pd
import numpy as np
import joblib
import time
import json

import matplotlib
matplotlib.use("Agg")

import matplotlib.pyplot as plt

from sklearn.base import clone
from sklearn.pipeline import Pipeline
from sklearn.ensemble import RandomForestClassifier

from sklearn.model_selection import (
    RandomizedSearchCV,
    StratifiedKFold,
    ParameterGrid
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


# 1. Load training and validation datasets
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
print("\nFraudShield AI - Random Forest Tuning")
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
        RandomForestClassifier(
            random_state=RANDOM_STATE,
            n_jobs=1,
            bootstrap=True
        )
    )
])


# 6. Define hyperparameter search space
param_distributions = {

    "model__n_estimators": [
        100, 200, 300
    ],

    "model__max_depth": [
        3, 5, 8, 12, 16, None
    ],

    "model__min_samples_split": [
        2, 10, 20, 40
    ],

    "model__min_samples_leaf": [
        1, 5, 10, 20, 40
    ],

    "model__max_features": [
        "sqrt", "log2", 0.5, None
    ],

    "model__criterion": [
        "gini", "entropy"
    ],

    "model__class_weight": [
        None,
        {0: 1, 1: 4},
        {0: 1, 1: 6},
        {0: 1, 1: 8},
        {0: 1, 1: 10},
        "balanced",
        "balanced_subsample"
    ],

    "model__ccp_alpha": [
        0.0, 0.0001, 0.001
    ]
}


# 7. Configure search size
total_combinations = len(
    ParameterGrid(param_distributions)
)

n_iterations = 100

print("\nParameter Search Space:")

for parameter, values in (
    param_distributions.items()
):
    print(f"\n{parameter}:")
    print(values)

print("\nTotal Possible Combinations:")
print(total_combinations)

print("\nSelected Random Combinations:")
print(n_iterations)


# 8. Configure cross-validation
cv = StratifiedKFold(
    n_splits=5,
    shuffle=True,
    random_state=RANDOM_STATE
)

print("\nCross-Validation Folds:", cv.n_splits)

print(
    "Total CV Training Runs:",
    n_iterations * cv.n_splits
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


# 10. Configure RandomizedSearchCV
random_search = RandomizedSearchCV(
    estimator=pipeline,
    param_distributions=param_distributions,
    n_iter=n_iterations,
    scoring=scoring,
    refit="f1",
    cv=cv,
    random_state=RANDOM_STATE,
    n_jobs=-1,
    verbose=1,
    return_train_score=True,
    error_score="raise"
)


# 11. Run hyperparameter tuning
print("\nStarting RandomizedSearchCV...")

start_time = time.perf_counter()

random_search.fit(
    X_train,
    y_train
)

tuning_time = (
    time.perf_counter() - start_time
)

print("\nRandomizedSearchCV completed successfully!")

print(
    f"Total Tuning Time: "
    f"{tuning_time:.4f} seconds"
)


# 12. Display best hyperparameters
print("\nBest Hyperparameters:")

for parameter, value in (
    random_search.best_params_.items()
):
    print(f"{parameter}: {value}")

print(
    f"\nBest Mean CV F1-Score: "
    f"{random_search.best_score_:.4f}"
)


# 13. Extract search results
cv_results = pd.DataFrame(
    random_search.cv_results_
)

cv_results = cv_results.sort_values(
    by="rank_test_f1"
).reset_index(drop=True)

assert len(cv_results) == n_iterations

assert np.isfinite(
    cv_results["mean_test_f1"]
).all()


# 14. Display top 10 configurations
display_columns = [
    "rank_test_f1",
    "param_model__n_estimators",
    "param_model__max_depth",
    "param_model__min_samples_split",
    "param_model__min_samples_leaf",
    "param_model__max_features",
    "param_model__criterion",
    "param_model__class_weight",
    "param_model__ccp_alpha",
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
best_pipeline = random_search.best_estimator_

best_forest = best_pipeline.named_steps[
    "model"
]

best_preprocessor = best_pipeline.named_steps[
    "preprocessor"
]

best_index = random_search.best_index_

best_cv_results = random_search.cv_results_


# 16. Display best CV performance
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


# 17. Load original Random Forest
original_forest = joblib.load(
    ARTIFACTS_DIR / "random_forest_model.joblib"
)


# 18. Analyze forest complexity
def forest_structure(model, model_name):

    depths = [
        tree.get_depth()
        for tree in model.estimators_
    ]

    leaves = [
        tree.get_n_leaves()
        for tree in model.estimators_
    ]

    nodes = [
        tree.tree_.node_count
        for tree in model.estimators_
    ]

    return {
        "Model": model_name,
        "Number_of_Trees": len(model.estimators_),
        "Average_Depth": np.mean(depths),
        "Minimum_Depth": np.min(depths),
        "Maximum_Depth": np.max(depths),
        "Average_Leaves": np.mean(leaves),
        "Average_Nodes": np.mean(nodes),
        "Total_Nodes": np.sum(nodes)
    }


structure_comparison = pd.DataFrame([
    forest_structure(
        original_forest,
        "Original Random Forest"
    ),
    forest_structure(
        best_forest,
        "Tuned Random Forest"
    )
])

print("\nForest Complexity Comparison:")

print(
    structure_comparison
    .round(2)
    .to_string(index=False)
)


# 19. Evaluate training performance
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


# 20. Evaluate external validation dataset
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
    model_name="Tuned Random Forest",
    y_true=y_val,
    y_pred=y_pred,
    y_score=y_score,
    dataset_name="validation"
)


# 21. Analyze overfitting
f1_gap = (
    train_f1 - results["F1_Score"]
)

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

print(f"F1 Gap: {f1_gap:.4f}")


# 22. Create output directories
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


# 23. Save complete search results
cv_results.to_csv(
    metrics_dir /
    "random_forest_random_search_results.csv",
    index=False
)

cv_results[display_columns].head(10).to_csv(
    metrics_dir /
    "random_forest_top_configurations.csv",
    index=False
)


# 24. Save best hyperparameters
with open(
    metrics_dir /
    "random_forest_best_params.json",
    "w"
) as file:

    json.dump(
        random_search.best_params_,
        file,
        indent=4
    )


# 25. Save complete fitted pipeline
model_path = (
    ARTIFACTS_DIR /
    "tuned_random_forest_pipeline.joblib"
)

joblib.dump(
    best_pipeline,
    model_path
)

print("\nTuned Pipeline Saved At:")
print(model_path)


# 26. Save forest complexity comparison
structure_comparison.to_csv(
    metrics_dir /
    "random_forest_complexity_comparison.csv",
    index=False
)


# 27. Analyze feature importance
feature_names = (
    best_preprocessor.get_feature_names_out()
)

importance_df = pd.DataFrame({
    "Feature": feature_names,
    "Importance": best_forest.feature_importances_
})

importance_df = importance_df.sort_values(
    by="Importance",
    ascending=False
).reset_index(drop=True)

print("\nTuned Random Forest Feature Importance:")

print(
    importance_df.round(4)
    .to_string(index=False)
)

importance_df.to_csv(
    metrics_dir /
    "tuned_random_forest_feature_importance.csv",
    index=False
)


# 28. Save tuning summary
tuning_summary = {
    "Model": "Tuned Random Forest",

    "Total_Possible_Combinations": total_combinations,

    "Evaluated_Combinations": n_iterations,

    "CV_Training_Runs": (
        n_iterations * cv.n_splits
    ),

    "Best_CV_F1": random_search.best_score_,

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

    "F1_Gap": f1_gap,

    "Number_of_Trees": len(
        best_forest.estimators_
    ),

    "Average_Tree_Depth": np.mean([
        tree.get_depth()
        for tree in best_forest.estimators_
    ]),

    "Tuning_Time_Seconds": tuning_time
}

pd.DataFrame([tuning_summary]).to_csv(
    metrics_dir /
    "random_forest_tuning_summary.csv",
    index=False
)


# 29. Compare previous Random Forest models
previous_results = pd.read_csv(
    REPORTS_DIR /
    "metrics" /
    "all_model_comparison.csv"
)

previous_names = [
    "Random Forest",
    "Weighted Random Forest",
    "ROS Random Forest",
    "SMOTENC Random Forest"
]

previous_rf = previous_results.loc[
    previous_results["Model"].isin(
        previous_names
    )
].copy()

comparison = pd.concat(
    [
        previous_rf,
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
    "random_forest_optimization_comparison.csv",
    index=False
)

print("\nRandom Forest Optimization Comparison:")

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


# 30. Compare original and tuned performance
previous_original = previous_rf.loc[
    previous_rf["Model"] == "Random Forest"
].iloc[0]

print("\nImprovement Over Original Random Forest:")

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
        - previous_original[metric]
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


# 31. Generate top configurations chart
top_results = cv_results.head(10)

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
    "Random Forest - Top 10 Configurations"
)

plt.xlabel(
    "Mean CV F1-Score +/- Standard Deviation"
)

plt.xlim(left=0)
plt.tight_layout()

plt.savefig(
    figures_dir /
    "16_random_forest_top_configurations.png",
    dpi=300,
    bbox_inches="tight"
)

plt.close()


# 32. Generate feature importance chart
top_features = importance_df.head(10)

plt.figure(figsize=(11, 7))

plt.barh(
    top_features["Feature"],
    top_features["Importance"],
    color="steelblue"
)

plt.gca().invert_yaxis()

plt.title(
    "Tuned Random Forest - Feature Importance"
)

plt.xlabel("Importance")
plt.tight_layout()

plt.savefig(
    figures_dir /
    "17_tuned_random_forest_feature_importance.png",
    dpi=300,
    bbox_inches="tight"
)

plt.close()


# 33. Generate tree depth distribution chart
original_depths = [
    tree.get_depth()
    for tree in original_forest.estimators_
]

tuned_depths = [
    tree.get_depth()
    for tree in best_forest.estimators_
]

all_depths = original_depths + tuned_depths

bins = np.arange(
    min(all_depths) - 0.5,
    max(all_depths) + 1.5,
    1
)

plt.figure(figsize=(11, 7))

plt.hist(
    original_depths,
    bins=bins,
    density=True,
    alpha=0.6,
    label="Original Random Forest"
)

plt.hist(
    tuned_depths,
    bins=bins,
    density=True,
    alpha=0.6,
    label="Tuned Random Forest"
)

plt.title(
    "Random Forest - Tree Depth Distribution"
)

plt.xlabel("Tree Depth")
plt.ylabel("Density")
plt.legend()
plt.tight_layout()

plt.savefig(
    figures_dir /
    "18_random_forest_depth_comparison.png",
    dpi=300,
    bbox_inches="tight"
)

plt.close()


# 34. Generate complexity comparison chart
ax = structure_comparison.set_index("Model")[
    [
        "Average_Depth",
        "Average_Leaves",
        "Average_Nodes"
    ]
].plot(
    kind="bar",
    figsize=(11, 7)
)

ax.set_yscale("log")

ax.set_title(
    "Random Forest - Complexity Comparison"
)

ax.set_ylabel("Count (Log Scale)")

plt.xticks(rotation=0)
plt.tight_layout()

plt.savefig(
    figures_dir /
    "19_random_forest_complexity_comparison.png",
    dpi=300,
    bbox_inches="tight"
)

plt.close()


# 35. Generate overfitting comparison chart
original_train_f1 = 0.9991

overfitting_df = pd.DataFrame({
    "Model": [
        "Original Random Forest",
        "Tuned Random Forest"
    ],

    "Training_F1": [
        original_train_f1,
        train_f1
    ],

    "Validation_F1": [
        previous_original["F1_Score"],
        results["F1_Score"]
    ]
})

ax = overfitting_df.set_index("Model").plot(
    kind="bar",
    figsize=(11, 7),
    color=["steelblue", "tomato"]
)

ax.set_ylim(0, 1.05)

ax.set_title(
    "Random Forest - Overfitting Comparison"
)

ax.set_ylabel("F1-Score")

plt.xticks(rotation=0)
plt.tight_layout()

plt.savefig(
    figures_dir /
    "20_random_forest_overfitting_comparison.png",
    dpi=300,
    bbox_inches="tight"
)

plt.close()


# 36. Generate performance comparison chart
ax = comparison.set_index("Model")[
    ["Precision", "Recall", "F1_Score"]
].plot(
    kind="barh",
    figsize=(12, 7)
)

ax.invert_yaxis()
ax.set_xlim(0, 1)

ax.set_title(
    "Random Forest - Optimization Comparison"
)

ax.set_xlabel("Metric Score")

plt.tight_layout()

plt.savefig(
    figures_dir /
    "21_random_forest_optimization_comparison.png",
    dpi=300,
    bbox_inches="tight"
)

plt.close()


# 37. Generate fraud detection comparison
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
    "Random Forest - Fraud Detection Comparison"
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
    "22_random_forest_fraud_detection.png",
    dpi=300,
    bbox_inches="tight"
)

plt.close()


# 38. Verify saved pipeline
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


# 39. Completion message
print("\n" + "=" * 70)

print("Random Forest tuning completed successfully!")

print(
    "\nTotal Possible Combinations:",
    total_combinations
)

print(
    "Evaluated Combinations:",
    n_iterations
)

print(
    "CV Training Runs:",
    n_iterations * cv.n_splits
)

print("Generated Optimization Reports: 7")

print("Generated Optimization Charts: 7")

print("\nReports saved at:")
print(metrics_dir)

print("\nCharts saved at:")
print(figures_dir)

print("\nBest fitted pipeline saved at:")
print(model_path)

print("\nPreprocessing fitted independently in each fold.")

print("External validation was not used during random search.")

print("Test dataset remains untouched.")

print("Original model artifacts remain unchanged.")
