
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
from sklearn.tree import DecisionTreeClassifier, plot_tree

from sklearn.model_selection import (
    GridSearchCV,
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


# 3. Separate features and target
X_train = train_df[input_features].copy()
y_train = train_df[TARGET_COLUMN].copy()

X_val = val_df[input_features].copy()
y_val = val_df[TARGET_COLUMN].copy()


# 4. Display dataset information
print("\nFraudShield AI - Decision Tree Tuning")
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
        DecisionTreeClassifier(
            random_state=RANDOM_STATE
        )
    )
])


# 6. Define parameter grid
param_grid = {

    "model__criterion": [
        "gini",
        "entropy"
    ],

    "model__max_depth": [
        3,
        5,
        8,
        12,
        None
    ],

    "model__min_samples_split": [
        2,
        10,
        30
    ],

    "model__min_samples_leaf": [
        1,
        10,
        25
    ],

    "model__class_weight": [
        None,
        {0: 1, 1: 4},
        {0: 1, 1: 8},
        "balanced"
    ],

    "model__ccp_alpha": [
        0.0,
        0.001
    ]
}


# 7. Calculate parameter combinations
total_combinations = len(
    ParameterGrid(param_grid)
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


# 12. Display best hyperparameters
print("\nBest Hyperparameters:")

for parameter, value in (
    grid_search.best_params_.items()
):
    print(f"{parameter}: {value}")

print(
    f"\nBest Mean CV F1-Score: "
    f"{grid_search.best_score_:.4f}"
)


# 13. Extract grid search results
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
    "param_model__criterion",
    "param_model__max_depth",
    "param_model__min_samples_split",
    "param_model__min_samples_leaf",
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
best_pipeline = grid_search.best_estimator_

best_tree = best_pipeline.named_steps[
    "model"
]

best_preprocessor = best_pipeline.named_steps[
    "preprocessor"
]

best_index = grid_search.best_index_

best_cv_results = grid_search.cv_results_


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


# 17. Analyze optimized tree structure
original_tree = joblib.load(
    ARTIFACTS_DIR / "decision_tree_model.joblib"
)

structure_comparison = pd.DataFrame([
    {
        "Model": "Original Decision Tree",
        "Tree_Depth": original_tree.get_depth(),
        "Leaf_Nodes": original_tree.get_n_leaves(),
        "Total_Nodes": original_tree.tree_.node_count
    },
    {
        "Model": "Tuned Decision Tree",
        "Tree_Depth": best_tree.get_depth(),
        "Leaf_Nodes": best_tree.get_n_leaves(),
        "Total_Nodes": best_tree.tree_.node_count
    }
])

print("\nTree Complexity Comparison:")

print(
    structure_comparison.to_string(
        index=False
    )
)


# 18. Evaluate training performance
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


# 19. Evaluate external validation dataset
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
    model_name="Tuned Decision Tree",
    y_true=y_val,
    y_pred=y_pred,
    y_score=y_score,
    dataset_name="validation"
)


# 20. Analyze overfitting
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


# 21. Create output directories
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


# 22. Save grid search results
cv_results.to_csv(
    metrics_dir /
    "decision_tree_grid_search_results.csv",
    index=False
)

cv_results[display_columns].head(10).to_csv(
    metrics_dir /
    "decision_tree_top_configurations.csv",
    index=False
)


# 23. Save best parameters
with open(
    metrics_dir /
    "decision_tree_best_params.json",
    "w"
) as file:

    json.dump(
        grid_search.best_params_,
        file,
        indent=4
    )


# 24. Save complete fitted pipeline
model_path = (
    ARTIFACTS_DIR /
    "tuned_decision_tree_pipeline.joblib"
)

joblib.dump(
    best_pipeline,
    model_path
)

print("\nTuned Pipeline Saved At:")
print(model_path)


# 25. Save tree complexity comparison
structure_comparison.to_csv(
    metrics_dir /
    "decision_tree_complexity_comparison.csv",
    index=False
)


# 26. Analyze feature importance
feature_names = (
    best_preprocessor.get_feature_names_out()
)

importance_df = pd.DataFrame({
    "Feature": feature_names,

    "Importance": (
        best_tree.feature_importances_
    )
})

importance_df = importance_df.sort_values(
    by="Importance",
    ascending=False
).reset_index(drop=True)

print("\nTuned Decision Tree Feature Importance:")

print(
    importance_df.round(4)
    .to_string(index=False)
)

importance_df.to_csv(
    metrics_dir /
    "tuned_decision_tree_feature_importance.csv",
    index=False
)


# 27. Save tuning summary
tuning_summary = {
    "Model": "Tuned Decision Tree",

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

    "F1_Gap": f1_gap,

    "Tree_Depth": best_tree.get_depth(),

    "Leaf_Nodes": best_tree.get_n_leaves(),

    "Total_Nodes": best_tree.tree_.node_count,

    "Tuning_Time_Seconds": tuning_time
}

pd.DataFrame([tuning_summary]).to_csv(
    metrics_dir /
    "decision_tree_tuning_summary.csv",
    index=False
)


# 28. Compare previous Decision Tree models
previous_results = pd.read_csv(
    REPORTS_DIR /
    "metrics" /
    "all_model_comparison.csv"
)

previous_names = [
    "Decision Tree",
    "Weighted Decision Tree",
    "ROS Decision Tree",
    "SMOTENC Decision Tree"
]

previous_dt = previous_results.loc[
    previous_results["Model"].isin(
        previous_names
    )
].copy()

comparison = pd.concat(
    [
        previous_dt,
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
    "decision_tree_optimization_comparison.csv",
    index=False
)

print("\nDecision Tree Optimization Comparison:")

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


# 29. Compare original and tuned performance
previous_original = previous_dt.loc[
    previous_dt["Model"] == "Decision Tree"
].iloc[0]

print("\nImprovement Over Original Decision Tree:")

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


# 30. Generate top configurations chart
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
    "Decision Tree - Top 10 Configurations"
)

plt.xlabel(
    "Mean CV F1-Score +/- Standard Deviation"
)

plt.xlim(left=0)

plt.tight_layout()

plt.savefig(
    figures_dir /
    "10_decision_tree_top_configurations.png",
    dpi=300,
    bbox_inches="tight"
)

plt.close()


# 31. Generate optimized tree diagram
plt.figure(figsize=(24, 13))

plot_tree(
    best_tree,
    feature_names=list(feature_names),
    class_names=["Legitimate", "Fraudulent"],
    filled=True,
    rounded=True,
    max_depth=3,
    fontsize=9
)

plt.title(
    "Tuned Decision Tree - First Four Levels"
)

plt.tight_layout()

plt.savefig(
    figures_dir /
    "11_tuned_decision_tree_structure.png",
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
    "Tuned Decision Tree - Feature Importance"
)

plt.xlabel("Importance")

plt.tight_layout()

plt.savefig(
    figures_dir /
    "12_tuned_decision_tree_feature_importance.png",
    dpi=300,
    bbox_inches="tight"
)

plt.close()


# 33. Generate complexity comparison chart
ax = structure_comparison.set_index("Model")[
    ["Tree_Depth", "Leaf_Nodes", "Total_Nodes"]
].plot(
    kind="bar",
    figsize=(11, 7)
)

ax.set_yscale("log")

ax.set_title(
    "Decision Tree - Complexity Comparison"
)

ax.set_ylabel("Count (Log Scale)")

plt.xticks(rotation=0)

plt.tight_layout()

plt.savefig(
    figures_dir /
    "13_decision_tree_complexity_comparison.png",
    dpi=300,
    bbox_inches="tight"
)

plt.close()


# 34. Generate overfitting comparison chart
original_train_f1 = 1.0

overfitting_df = pd.DataFrame({
    "Model": [
        "Original Decision Tree",
        "Tuned Decision Tree"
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
    figsize=(10, 7),
    color=["steelblue", "tomato"]
)

ax.set_ylim(0, 1.05)

ax.set_title(
    "Decision Tree - Overfitting Comparison"
)

ax.set_ylabel("F1-Score")

plt.xticks(rotation=0)

plt.tight_layout()

plt.savefig(
    figures_dir /
    "14_decision_tree_overfitting_comparison.png",
    dpi=300,
    bbox_inches="tight"
)

plt.close()


# 35. Generate performance comparison chart
ax = comparison.set_index("Model")[
    ["Precision", "Recall", "F1_Score"]
].plot(
    kind="barh",
    figsize=(12, 7)
)

ax.invert_yaxis()

ax.set_xlim(0, 1)

ax.set_title(
    "Decision Tree - Optimization Comparison"
)

ax.set_xlabel("Metric Score")

plt.tight_layout()

plt.savefig(
    figures_dir /
    "15_decision_tree_optimization_comparison.png",
    dpi=300,
    bbox_inches="tight"
)

plt.close()


# 36. Verify saved pipeline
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


# 37. Completion message
print("\n" + "=" * 70)

print("Decision Tree tuning completed successfully!")

print("\nParameter Combinations:", total_combinations)

print(
    "CV Training Runs:",
    total_combinations * cv.n_splits
)

print("Generated Optimization Reports: 7")

print("Generated Optimization Charts: 6")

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
