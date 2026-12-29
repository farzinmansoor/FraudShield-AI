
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
from sklearn.ensemble import IsolationForest

from sklearn.model_selection import (
    RandomizedSearchCV,
    StratifiedKFold,
    ParameterGrid
)

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    average_precision_score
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


# 1. Custom prediction conversion
def fraud_predictions(estimator, X):

    predictions = estimator.predict(X)

    return np.where(
        predictions == -1,
        1,
        0
    )


# 2. Custom anomaly score conversion
def fraud_scores(estimator, X):

    return -estimator.score_samples(X)


# 3. Custom evaluation functions
def accuracy_scorer(estimator, X, y):

    return accuracy_score(
        y,
        fraud_predictions(estimator, X)
    )


def precision_scorer(estimator, X, y):

    return precision_score(
        y,
        fraud_predictions(estimator, X),
        zero_division=0
    )


def recall_scorer(estimator, X, y):

    return recall_score(
        y,
        fraud_predictions(estimator, X),
        zero_division=0
    )


def f1_scorer(estimator, X, y):

    return f1_score(
        y,
        fraud_predictions(estimator, X),
        zero_division=0
    )


def roc_auc_scorer(estimator, X, y):

    return roc_auc_score(
        y,
        fraud_scores(estimator, X)
    )


def average_precision_scorer(estimator, X, y):

    return average_precision_score(
        y,
        fraud_scores(estimator, X)
    )


def main():

    # 4. Load training and validation datasets
    train_df = pd.read_csv(
        PROCESSED_DATA_DIR / "train.csv"
    )

    val_df = pd.read_csv(
        PROCESSED_DATA_DIR / "validation.csv"
    )


    # 5. Load existing preprocessor
    saved_preprocessor = joblib.load(
        ARTIFACTS_DIR / "preprocessor.joblib"
    )

    input_features = list(
        saved_preprocessor.feature_names_in_
    )


    # 6. Separate features and target
    X_train = train_df[input_features].copy()
    y_train = train_df[TARGET_COLUMN].copy()

    X_val = val_df[input_features].copy()
    y_val = val_df[TARGET_COLUMN].copy()


    # 7. Display dataset information
    print("\nFraudShield AI - Isolation Forest Tuning")
    print("=" * 70)

    print("\nTraining Dataset:", X_train.shape)
    print("Validation Dataset:", X_val.shape)

    print("\nTraining Class Distribution:")
    print(y_train.value_counts().sort_index())


    # 8. Create leakage-safe pipeline
    pipeline = Pipeline([
        (
            "preprocessor",
            clone(saved_preprocessor)
        ),
        (
            "model",
            IsolationForest(
                random_state=RANDOM_STATE,
                n_jobs=1
            )
        )
    ])


    # 9. Define hyperparameter search space
    param_distributions = {

        "model__n_estimators": [
            100, 200, 300
        ],

        "model__max_samples": [
            128, 256, 512, 1024
        ],

        "model__contamination": [
            0.05, 0.078, 0.10,
            0.15, 0.20, 0.25
        ],

        "model__max_features": [
            0.5, 0.75, 1.0
        ],

        "model__bootstrap": [
            True, False
        ]
    }


    # 10. Configure search size
    total_combinations = len(
        ParameterGrid(param_distributions)
    )

    n_iterations = 60

    print("\nParameter Search Space:")

    for parameter, values in (
        param_distributions.items()
    ):
        print(f"\n{parameter}:")
        print(values)

    print(
        "\nTotal Possible Combinations:",
        total_combinations
    )

    print(
        "Selected Random Combinations:",
        n_iterations
    )


    # 11. Configure stratified cross-validation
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


    # 12. Configure custom evaluation metrics
    scoring = {
        "accuracy": accuracy_scorer,
        "precision": precision_scorer,
        "recall": recall_scorer,
        "f1": f1_scorer,
        "roc_auc": roc_auc_scorer,
        "average_precision": average_precision_scorer
    }


    # 13. Configure RandomizedSearchCV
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


    # 14. Run hyperparameter tuning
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


    # 15. Display best hyperparameters
    print("\nBest Hyperparameters:")

    for parameter, value in (
        random_search.best_params_.items()
    ):
        print(f"{parameter}: {value}")

    print(
        f"\nBest Mean CV F1-Score: "
        f"{random_search.best_score_:.4f}"
    )


    # 16. Extract cross-validation results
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


    # 17. Display top 10 configurations
    display_columns = [
        "rank_test_f1",
        "param_model__n_estimators",
        "param_model__max_samples",
        "param_model__contamination",
        "param_model__max_features",
        "param_model__bootstrap",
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


    # 18. Extract best fitted pipeline
    best_pipeline = random_search.best_estimator_

    best_model = best_pipeline.named_steps[
        "model"
    ]

    best_index = random_search.best_index_

    best_cv_results = random_search.cv_results_


    # 19. Display best CV performance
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


    # 20. Evaluate training performance
    y_train_pred = fraud_predictions(
        best_pipeline,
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


    # 21. Evaluate external validation dataset
    y_pred = fraud_predictions(
        best_pipeline,
        X_val
    )

    y_score = fraud_scores(
        best_pipeline,
        X_val
    )

    anomaly_threshold = -best_model.offset_

    print("\nValidation Prediction Distribution:")

    print(
        pd.Series(y_pred)
        .value_counts()
        .sort_index()
    )

    print(
        f"\nAnomaly Threshold: "
        f"{anomaly_threshold:.4f}"
    )

    print(
        f"Validation Anomaly Rate: "
        f"{np.mean(y_pred) * 100:.2f}%"
    )

    results = evaluate_model(
        model_name="Tuned Isolation Forest",
        y_true=y_val,
        y_pred=y_pred,
        y_score=y_score,
        dataset_name="validation"
    )


    # 22. Analyze training-validation gap
    f1_gap = (
        train_f1 - results["F1_Score"]
    )

    print("\nTraining-Validation Analysis:")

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


    # 23. Create output directories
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


    # 24. Save complete search results
    cv_results.to_csv(
        metrics_dir /
        "isolation_forest_random_search_results.csv",
        index=False
    )

    cv_results[display_columns].head(10).to_csv(
        metrics_dir /
        "isolation_forest_top_configurations.csv",
        index=False
    )


    # 25. Save best hyperparameters
    with open(
        metrics_dir /
        "isolation_forest_best_params.json",
        "w"
    ) as file:

        json.dump(
            random_search.best_params_,
            file,
            indent=4
        )


    # 26. Save complete fitted pipeline
    model_path = (
        ARTIFACTS_DIR /
        "tuned_isolation_forest_pipeline.joblib"
    )

    joblib.dump(
        best_pipeline,
        model_path
    )

    print("\nTuned Pipeline Saved At:")
    print(model_path)


    # 27. Save anomaly scores
    anomaly_df = pd.DataFrame({
        "Actual_Class": y_val.to_numpy(),
        "Predicted_Class": y_pred,
        "Anomaly_Score": y_score
    })

    anomaly_df.to_csv(
        metrics_dir /
        "tuned_isolation_forest_anomaly_scores.csv",
        index=False
    )

    print("\nAnomaly Score Statistics:")

    print(
        anomaly_df["Anomaly_Score"]
        .describe()
        .round(4)
    )

    print("\nMean Anomaly Score by Actual Class:")

    print(
        anomaly_df.groupby("Actual_Class")[
            "Anomaly_Score"
        ].mean().round(4)
    )


    # 28. Save tuning summary
    tuning_summary = {
        "Model": "Tuned Isolation Forest",

        "Total_Possible_Combinations":
            total_combinations,

        "Evaluated_Combinations":
            n_iterations,

        "CV_Training_Runs":
            n_iterations * cv.n_splits,

        "Best_CV_F1":
            random_search.best_score_,

        "Best_CV_F1_Std":
            best_cv_results["std_test_f1"][best_index],

        "Best_CV_Recall":
            best_cv_results["mean_test_recall"][best_index],

        "Best_CV_Precision":
            best_cv_results["mean_test_precision"][best_index],

        "Best_CV_ROC_AUC":
            best_cv_results["mean_test_roc_auc"][best_index],

        "Best_CV_AP":
            best_cv_results["mean_test_average_precision"][best_index],

        "Training_Accuracy": train_accuracy,
        "Training_F1": train_f1,

        "Validation_Accuracy":
            results["Accuracy"],

        "Validation_Precision":
            results["Precision"],

        "Validation_Recall":
            results["Recall"],

        "Validation_F1":
            results["F1_Score"],

        "Validation_ROC_AUC":
            results["ROC_AUC"],

        "Validation_AP":
            results["Average_Precision"],

        "F1_Gap": f1_gap,

        "Contamination":
            best_model.contamination,

        "Anomaly_Threshold":
            anomaly_threshold,

        "Validation_Anomaly_Rate":
            np.mean(y_pred),

        "Number_of_Trees":
            len(best_model.estimators_),

        "Samples_Per_Tree":
            best_model.max_samples_,

        "Tuning_Time_Seconds":
            tuning_time
    }

    pd.DataFrame([tuning_summary]).to_csv(
        metrics_dir /
        "isolation_forest_tuning_summary.csv",
        index=False
    )


    # 29. Compare original and tuned models
    previous_results = pd.read_csv(
        REPORTS_DIR /
        "metrics" /
        "all_model_comparison.csv"
    )

    previous_if = previous_results.loc[
        previous_results["Model"] ==
        "Isolation Forest"
    ].copy()

    assert len(previous_if) == 1

    comparison = pd.concat(
        [
            previous_if,
            pd.DataFrame([results])
        ],
        ignore_index=True
    )

    comparison.to_csv(
        metrics_dir /
        "isolation_forest_optimization_comparison.csv",
        index=False
    )

    print("\nIsolation Forest Optimization Comparison:")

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


    # 30. Display performance differences
    previous_original = previous_if.iloc[0]

    print("\nImprovement Over Original Isolation Forest:")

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
        "Isolation Forest - Top 10 Configurations"
    )

    plt.xlabel(
        "Mean CV F1-Score +/- Standard Deviation"
    )

    plt.xlim(left=0)
    plt.tight_layout()

    plt.savefig(
        figures_dir /
        "23_isolation_forest_top_configurations.png",
        dpi=300,
        bbox_inches="tight"
    )

    plt.close()


    # 32. Generate anomaly distribution chart
    plt.figure(figsize=(11, 7))

    sns.histplot(
        data=anomaly_df,
        x="Anomaly_Score",
        hue="Actual_Class",
        bins=40,
        stat="density",
        common_norm=False,
        element="step"
    )

    plt.axvline(
        anomaly_threshold,
        color="red",
        linestyle="--",
        linewidth=2
    )

    plt.title(
        "Tuned Isolation Forest - Anomaly Distribution"
    )

    plt.xlabel("Anomaly Score")
    plt.ylabel("Density")

    plt.text(
        anomaly_threshold,
        plt.ylim()[1] * 0.9,
        " Threshold",
        color="red"
    )

    plt.tight_layout()

    plt.savefig(
        figures_dir /
        "24_tuned_isolation_forest_anomaly_distribution.png",
        dpi=300,
        bbox_inches="tight"
    )

    plt.close()


    # 33. Generate contamination analysis chart
    contamination_results = cv_results.groupby(
        "param_model__contamination"
    )["mean_test_f1"].agg(
        ["mean", "max"]
    ).reset_index()

    contamination_results.to_csv(
        metrics_dir /
        "isolation_forest_contamination_analysis.csv",
        index=False
    )

    plt.figure(figsize=(10, 6))

    plt.plot(
        contamination_results[
            "param_model__contamination"
        ],
        contamination_results["mean"],
        marker="o",
        label="Mean F1"
    )

    plt.plot(
        contamination_results[
            "param_model__contamination"
        ],
        contamination_results["max"],
        marker="s",
        label="Best F1"
    )

    plt.title(
        "Isolation Forest - Contamination Analysis"
    )

    plt.xlabel("Contamination")
    plt.ylabel("Cross-Validation F1-Score")
    plt.legend()
    plt.grid(alpha=0.3)
    plt.tight_layout()

    plt.savefig(
        figures_dir /
        "25_isolation_forest_contamination_analysis.png",
        dpi=300,
        bbox_inches="tight"
    )

    plt.close()


    # 34. Generate performance comparison chart
    ax = comparison.set_index("Model")[
        [
            "Precision",
            "Recall",
            "F1_Score",
            "ROC_AUC",
            "Average_Precision"
        ]
    ].plot(
        kind="bar",
        figsize=(12, 7)
    )

    ax.set_ylim(0, 1)

    ax.set_title(
        "Isolation Forest - Optimization Comparison"
    )

    ax.set_ylabel("Metric Score")

    plt.xticks(rotation=0)
    plt.tight_layout()

    plt.savefig(
        figures_dir /
        "26_isolation_forest_optimization_comparison.png",
        dpi=300,
        bbox_inches="tight"
    )

    plt.close()


    # 35. Generate fraud detection comparison
    ax = comparison.set_index("Model")[
        [
            "True_Positives",
            "False_Negatives",
            "False_Positives"
        ]
    ].plot(
        kind="bar",
        figsize=(11, 7)
    )

    ax.set_title(
        "Isolation Forest - Fraud Detection Comparison"
    )

    ax.set_ylabel("Number of Transactions")

    ax.legend([
        "Fraud Detected",
        "Fraud Missed",
        "False Positives"
    ])

    plt.xticks(rotation=0)
    plt.tight_layout()

    plt.savefig(
        figures_dir /
        "27_isolation_forest_fraud_detection.png",
        dpi=300,
        bbox_inches="tight"
    )

    plt.close()


    # 36. Verify saved pipeline
    loaded_pipeline = joblib.load(
        model_path
    )

    loaded_predictions = fraud_predictions(
        loaded_pipeline,
        X_val
    )

    loaded_scores = fraud_scores(
        loaded_pipeline,
        X_val
    )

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

    print(
        "Isolation Forest tuning completed successfully!"
    )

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
    print("Generated Optimization Charts: 5")

    print("\nReports saved at:")
    print(metrics_dir)

    print("\nCharts saved at:")
    print(figures_dir)

    print("\nBest fitted pipeline saved at:")
    print(model_path)

    print("\nPreprocessing fitted independently in each fold.")

    print("Fraud labels used for scoring and model selection.")

    print("Isolation Forest fitting does not use fraud labels.")

    print("External validation was not used during random search.")

    print("Test dataset remains untouched.")

    print("Original model artifacts remain unchanged.")


if __name__ == "__main__":
    main()
