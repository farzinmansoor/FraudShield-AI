
import pandas as pd
import numpy as np
import joblib
import time

import matplotlib
matplotlib.use("Agg")

import matplotlib.pyplot as plt

from sklearn.base import clone
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline

from sklearn.preprocessing import (
    StandardScaler,
    OneHotEncoder,
    FunctionTransformer
)

from sklearn.model_selection import (
    StratifiedKFold,
    cross_validate
)

from sklearn.metrics import (
    make_scorer,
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

from src.models.tune_isolation_forest import (
    fraud_predictions,
    fraud_scores,
    accuracy_scorer,
    precision_scorer,
    recall_scorer,
    f1_scorer,
    roc_auc_scorer,
    average_precision_scorer
)


def main():

    # 1. Load datasets
    train_df = pd.read_csv(
        PROCESSED_DATA_DIR / "train.csv"
    )

    val_df = pd.read_csv(
        PROCESSED_DATA_DIR / "validation.csv"
    )


    # 2. Load original preprocessor
    original_preprocessor = joblib.load(
        ARTIFACTS_DIR / "preprocessor.joblib"
    )

    input_features = list(
        original_preprocessor.feature_names_in_
    )


    # 3. Separate features and target
    X_train = train_df[input_features].copy()
    y_train = train_df[TARGET_COLUMN].copy()

    X_val = val_df[input_features].copy()
    y_val = val_df[TARGET_COLUMN].copy()


    # 4. Display dataset information
    print("\nFraudShield AI - Feature Transformation")
    print("=" * 70)

    print("\nTraining Dataset:", X_train.shape)
    print("Validation Dataset:", X_val.shape)

    print("\nTraining Class Distribution:")
    print(y_train.value_counts().sort_index())


    # 5. Validate transaction amounts
    assert X_train["Transaction_Amount"].ge(0).all()
    assert X_val["Transaction_Amount"].ge(0).all()

    assert not X_train.isna().any().any()
    assert not X_val.isna().any().any()

    print("\nDataset validation checks passed!")


    # 6. Analyze transaction amount skewness
    original_amount = X_train[
        "Transaction_Amount"
    ]

    log_amount = np.log1p(
        original_amount
    )

    original_skewness = original_amount.skew()
    log_skewness = log_amount.skew()

    print("\nOriginal Amount Statistics:")
    print(original_amount.describe().round(4))

    print("\nLog Amount Statistics:")
    print(log_amount.describe().round(4))

    print("\nSkewness Comparison:")

    print(
        f"Original Amount: "
        f"{original_skewness:.4f}"
    )

    print(
        f"Log Amount: "
        f"{log_skewness:.4f}"
    )


    # 7. Define feature groups
    amount_feature = [
        "Transaction_Amount"
    ]

    other_numerical_features = [
        "Account_Age",
        "Transaction_Frequency",
        "Previous_Fraud_Count",
        "Transaction_Hour",
        "Transaction_DayOfWeek"
    ]

    categorical_features = [
        "Transaction_Type",
        "Location_Category",
        "Device_Type"
    ]

    binary_features = [
        "Is_Weekend",
        "Is_Night_Transaction",
        "Is_New_Account"
    ]


    # 8. Create log transformation pipeline
    amount_pipeline = Pipeline([
        (
            "log_transform",
            FunctionTransformer(
                np.log1p,
                feature_names_out="one-to-one"
            )
        ),
        (
            "scaler",
            StandardScaler()
        )
    ])


    # 9. Create experimental preprocessor
    log_preprocessor = ColumnTransformer(
        transformers=[
            (
                "amount",
                amount_pipeline,
                amount_feature
            ),
            (
                "numerical",
                StandardScaler(),
                other_numerical_features
            ),
            (
                "categorical",
                OneHotEncoder(
                    handle_unknown="ignore",
                    sparse_output=False
                ),
                categorical_features
            ),
            (
                "binary",
                "passthrough",
                binary_features
            )
        ],
        remainder="drop",
        verbose_feature_names_out=False
    )


    # 10. Define preprocessing experiments
    preprocessors = {
        "Original": original_preprocessor,
        "Log": log_preprocessor
    }


    # 11. Load tuned model pipelines
    model_files = {
        "Logistic Regression":
            "tuned_logistic_regression_pipeline.joblib",

        "Decision Tree":
            "tuned_decision_tree_pipeline.joblib",

        "Random Forest":
            "tuned_random_forest_pipeline.joblib",

        "Isolation Forest":
            "tuned_isolation_forest_pipeline.joblib"
    }


    # 12. Configure cross-validation
    cv = StratifiedKFold(
        n_splits=5,
        shuffle=True,
        random_state=RANDOM_STATE
    )

    print("\nExperiment Configuration:")

    print("Models:", len(model_files))
    print("Preprocessing Methods:", len(preprocessors))
    print("CV Folds:", cv.n_splits)

    print(
        "Total CV Training Runs:",
        len(model_files)
        * len(preprocessors)
        * cv.n_splits
    )


    # 13. Define supervised evaluation metrics
    supervised_scoring = {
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

        "average_precision":
            "average_precision"
    }


    # 14. Define Isolation Forest metrics
    isolation_scoring = {
        "accuracy": accuracy_scorer,
        "precision": precision_scorer,
        "recall": recall_scorer,
        "f1": f1_scorer,
        "roc_auc": roc_auc_scorer,
        "average_precision":
            average_precision_scorer
    }


    # 15. Create output directories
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


    # 16. Initialize experiment storage
    cv_summary = []
    fold_results = []
    validation_results = []

    total_start_time = time.perf_counter()


    # 17. Run all feature transformation experiments
    for model_name, filename in model_files.items():

        saved_pipeline = joblib.load(
            ARTIFACTS_DIR / filename
        )

        saved_model = saved_pipeline.named_steps[
            "model"
        ]

        is_isolation = (
            model_name == "Isolation Forest"
        )

        scoring = (
            isolation_scoring
            if is_isolation
            else supervised_scoring
        )

        for method, preprocessor in (
            preprocessors.items()
        ):

            experiment_name = (
                f"{method} Features - {model_name}"
            )

            print("\n" + "=" * 70)
            print("Experiment:", experiment_name)
            print("=" * 70)


            # 18. Create leakage-safe pipeline
            model = clone(saved_model)

            if "n_jobs" in model.get_params():

                model.set_params(
                    n_jobs=1
                )

            pipeline = Pipeline([
                (
                    "preprocessor",
                    clone(preprocessor)
                ),
                (
                    "model",
                    model
                )
            ])


            # 19. Perform cross-validation
            start_time = time.perf_counter()

            scores = cross_validate(
                estimator=pipeline,
                X=X_train,
                y=y_train,
                scoring=scoring,
                cv=cv,
                n_jobs=-1,
                return_train_score=True,
                error_score="raise"
            )

            cv_time = (
                time.perf_counter() - start_time
            )


            # 20. Collect CV summary
            summary = {
                "Model": model_name,
                "Transformation": method,
                "Experiment": experiment_name,
                "CV_Time_Seconds": cv_time
            }

            print("\nCross-Validation Performance:")

            for metric in scoring:

                metric_scores = scores[
                    f"test_{metric}"
                ]

                mean_score = np.mean(
                    metric_scores
                )

                std_score = np.std(
                    metric_scores
                )

                summary[
                    f"Mean_{metric}"
                ] = mean_score

                summary[
                    f"Std_{metric}"
                ] = std_score

                print(
                    f"{metric.upper():20s}: "
                    f"{mean_score:.4f} "
                    f"+/- {std_score:.4f}"
                )

            summary["Mean_Train_f1"] = np.mean(
                scores["train_f1"]
            )

            summary["F1_Gap"] = (
                summary["Mean_Train_f1"]
                - summary["Mean_f1"]
            )

            cv_summary.append(summary)


            # 21. Store individual fold results
            for fold_index in range(cv.n_splits):

                fold_row = {
                    "Model": model_name,
                    "Transformation": method,
                    "Fold": fold_index + 1
                }

                for metric in scoring:

                    fold_row[metric] = scores[
                        f"test_{metric}"
                    ][fold_index]

                fold_results.append(
                    fold_row
                )


            # 22. Fit pipeline on full training data
            pipeline.fit(
                X_train,
                y_train
            )


            # 23. Generate validation predictions
            if is_isolation:

                y_pred = fraud_predictions(
                    pipeline,
                    X_val
                )

                y_score = fraud_scores(
                    pipeline,
                    X_val
                )

            else:

                y_pred = pipeline.predict(
                    X_val
                )

                fraud_index = list(
                    pipeline.classes_
                ).index(1)

                y_score = pipeline.predict_proba(
                    X_val
                )[:, fraud_index]


            # 24. Evaluate validation performance
            result = evaluate_model(
                model_name=experiment_name,
                y_true=y_val,
                y_pred=y_pred,
                y_score=y_score,
                dataset_name="validation"
            )

            result["Algorithm"] = model_name
            result["Transformation"] = method

            validation_results.append(
                result
            )


            # 25. Save experimental pipeline
            if method == "Log":

                model_slug = (
                    model_name.lower()
                    .replace(" ", "_")
                )

                model_path = (
                    ARTIFACTS_DIR /
                    f"log_{model_slug}_pipeline.joblib"
                )

                joblib.dump(
                    pipeline,
                    model_path
                )

                print("\nLog Pipeline Saved At:")
                print(model_path)


                # 26. Verify saved pipeline
                loaded_pipeline = joblib.load(
                    model_path
                )

                if is_isolation:

                    loaded_predictions = (
                        fraud_predictions(
                            loaded_pipeline,
                            X_val
                        )
                    )

                    loaded_scores = fraud_scores(
                        loaded_pipeline,
                        X_val
                    )

                else:

                    loaded_predictions = (
                        loaded_pipeline.predict(
                            X_val
                        )
                    )

                    loaded_scores = (
                        loaded_pipeline.predict_proba(
                            X_val
                        )[:, fraud_index]
                    )

                assert np.array_equal(
                    loaded_predictions,
                    y_pred
                )

                assert np.allclose(
                    loaded_scores,
                    y_score
                )

                print(
                    "Saved pipeline verification passed!"
                )


    # 27. Convert results into DataFrames
    cv_df = pd.DataFrame(
        cv_summary
    )

    folds_df = pd.DataFrame(
        fold_results
    )

    validation_df = pd.DataFrame(
        validation_results
    )

    assert len(cv_df) == 8
    assert len(folds_df) == 40
    assert len(validation_df) == 8

    assert np.isfinite(
        cv_df["Mean_f1"]
    ).all()


    # 28. Save cross-validation results
    cv_df.to_csv(
        metrics_dir /
        "feature_transformation_cv_summary.csv",
        index=False
    )

    folds_df.to_csv(
        metrics_dir /
        "feature_transformation_fold_results.csv",
        index=False
    )


    # 29. Save validation results
    validation_df.to_csv(
        metrics_dir /
        "feature_transformation_validation_results.csv",
        index=False
    )


    # 30. Compare original and log features
    comparison_rows = []

    for model_name in model_files:

        original_cv = cv_df.loc[
            (cv_df["Model"] == model_name)
            & (
                cv_df["Transformation"]
                == "Original"
            )
        ].iloc[0]

        log_cv = cv_df.loc[
            (cv_df["Model"] == model_name)
            & (
                cv_df["Transformation"]
                == "Log"
            )
        ].iloc[0]

        original_val = validation_df.loc[
            (validation_df["Algorithm"] == model_name)
            & (
                validation_df["Transformation"]
                == "Original"
            )
        ].iloc[0]

        log_val = validation_df.loc[
            (validation_df["Algorithm"] == model_name)
            & (
                validation_df["Transformation"]
                == "Log"
            )
        ].iloc[0]

        comparison_rows.append({
            "Model": model_name,

            "Original_CV_F1":
                original_cv["Mean_f1"],

            "Log_CV_F1":
                log_cv["Mean_f1"],

            "CV_F1_Change":
                log_cv["Mean_f1"]
                - original_cv["Mean_f1"],

            "Original_Validation_F1":
                original_val["F1_Score"],

            "Log_Validation_F1":
                log_val["F1_Score"],

            "Validation_F1_Change":
                log_val["F1_Score"]
                - original_val["F1_Score"],

            "Original_CV_AP":
                original_cv["Mean_average_precision"],

            "Log_CV_AP":
                log_cv["Mean_average_precision"],

            "Original_Validation_AP":
                original_val["Average_Precision"],

            "Log_Validation_AP":
                log_val["Average_Precision"]
        })


    comparison_df = pd.DataFrame(
        comparison_rows
    )

    comparison_df.to_csv(
        metrics_dir /
        "feature_transformation_comparison.csv",
        index=False
    )

    print("\n" + "=" * 70)
    print("FEATURE TRANSFORMATION COMPARISON")
    print("=" * 70)

    print(
        comparison_df.round(4)
        .to_string(index=False)
    )


    # 31. Save skewness statistics
    skewness_df = pd.DataFrame([
        {
            "Transformation": "Original",
            "Skewness": original_skewness
        },
        {
            "Transformation": "Log",
            "Skewness": log_skewness
        }
    ])

    skewness_df.to_csv(
        metrics_dir /
        "transaction_amount_skewness.csv",
        index=False
    )


    # 32. Generate original distribution chart
    plt.figure(figsize=(10, 6))

    plt.hist(
        original_amount,
        bins=50,
        color="steelblue",
        edgecolor="white"
    )

    plt.title(
        "Original Transaction Amount Distribution"
    )

    plt.xlabel("Transaction Amount")
    plt.ylabel("Frequency")
    plt.tight_layout()

    plt.savefig(
        figures_dir /
        "28_original_amount_distribution.png",
        dpi=300,
        bbox_inches="tight"
    )

    plt.close()


    # 33. Generate log distribution chart
    plt.figure(figsize=(10, 6))

    plt.hist(
        log_amount,
        bins=50,
        color="teal",
        edgecolor="white"
    )

    plt.title(
        "Log-Transformed Transaction Amount Distribution"
    )

    plt.xlabel("Log Transaction Amount")
    plt.ylabel("Frequency")
    plt.tight_layout()

    plt.savefig(
        figures_dir /
        "29_log_amount_distribution.png",
        dpi=300,
        bbox_inches="tight"
    )

    plt.close()


    # 34. Generate skewness comparison chart
    plt.figure(figsize=(8, 6))

    plt.bar(
        skewness_df["Transformation"],
        skewness_df["Skewness"],
        color=["steelblue", "teal"]
    )

    plt.axhline(
        0,
        color="gray",
        linestyle="--"
    )

    plt.title(
        "Transaction Amount Skewness Comparison"
    )

    plt.ylabel("Skewness")
    plt.tight_layout()

    plt.savefig(
        figures_dir /
        "30_amount_skewness_comparison.png",
        dpi=300,
        bbox_inches="tight"
    )

    plt.close()


    # 35. Generate CV F1 comparison chart
    ax = comparison_df.set_index("Model")[
        [
            "Original_CV_F1",
            "Log_CV_F1"
        ]
    ].plot(
        kind="bar",
        figsize=(12, 7),
        color=["steelblue", "teal"]
    )

    ax.set_title(
        "Feature Transformation - CV F1 Comparison"
    )

    ax.set_ylabel("Mean CV F1-Score")
    ax.set_ylim(bottom=0)

    plt.xticks(
        rotation=15,
        ha="right"
    )

    plt.tight_layout()

    plt.savefig(
        figures_dir /
        "31_feature_transformation_cv_f1.png",
        dpi=300,
        bbox_inches="tight"
    )

    plt.close()


    # 36. Generate validation F1 comparison
    ax = comparison_df.set_index("Model")[
        [
            "Original_Validation_F1",
            "Log_Validation_F1"
        ]
    ].plot(
        kind="bar",
        figsize=(12, 7),
        color=["steelblue", "teal"]
    )

    ax.set_title(
        "Feature Transformation - Validation F1"
    )

    ax.set_ylabel("Validation F1-Score")
    ax.set_ylim(bottom=0)

    plt.xticks(
        rotation=15,
        ha="right"
    )

    plt.tight_layout()

    plt.savefig(
        figures_dir /
        "32_feature_transformation_validation_f1.png",
        dpi=300,
        bbox_inches="tight"
    )

    plt.close()


    # 37. Generate Average Precision comparison
    ax = comparison_df.set_index("Model")[
        [
            "Original_Validation_AP",
            "Log_Validation_AP"
        ]
    ].plot(
        kind="bar",
        figsize=(12, 7),
        color=["steelblue", "teal"]
    )

    ax.set_title(
        "Feature Transformation - Average Precision"
    )

    ax.set_ylabel("Average Precision")
    ax.set_ylim(bottom=0)

    plt.xticks(
        rotation=15,
        ha="right"
    )

    plt.tight_layout()

    plt.savefig(
        figures_dir /
        "33_feature_transformation_average_precision.png",
        dpi=300,
        bbox_inches="tight"
    )

    plt.close()


    # 38. Identify leading CV configuration
    ranked_cv = cv_df.sort_values(
        by="Mean_f1",
        ascending=False
    )

    print("\nCross-Validation Leaderboard:")

    print(
        ranked_cv[[
            "Model",
            "Transformation",
            "Mean_precision",
            "Mean_recall",
            "Mean_f1",
            "Std_f1",
            "Mean_roc_auc",
            "Mean_average_precision"
        ]].round(4).to_string(index=False)
    )

    print("\nValidation Leaderboard:")

    print(
        validation_df.sort_values(
            by="F1_Score",
            ascending=False
        )[[
            "Algorithm",
            "Transformation",
            "Accuracy",
            "Precision",
            "Recall",
            "F1_Score",
            "ROC_AUC",
            "Average_Precision"
        ]].round(4).to_string(index=False)
    )

    best_cv = ranked_cv.iloc[0]

    print("\nLeading Configuration by Mean CV F1:")

    print("Model:", best_cv["Model"])

    print(
        "Transformation:",
        best_cv["Transformation"]
    )

    print(
        f"Mean CV F1: "
        f"{best_cv['Mean_f1']:.4f}"
    )


    # 39. Completion message
    total_time = (
        time.perf_counter() - total_start_time
    )

    print("\n" + "=" * 70)

    print(
        "Feature transformation experiments "
        "completed successfully!"
    )

    print("\nModels Evaluated: 4")
    print("Preprocessing Methods: 2")
    print("Total Configurations: 8")
    print("CV Training Runs: 40")
    print("Experimental Pipelines Saved: 4")
    print("Generated Optimization Reports: 5")
    print("Generated Optimization Charts: 6")

    print(
        f"\nTotal Execution Time: "
        f"{total_time:.4f} seconds"
    )

    print("\nReports saved at:")
    print(metrics_dir)

    print("\nCharts saved at:")
    print(figures_dir)

    print("\nPreprocessing fitted independently in each fold.")

    print("Original tuned pipelines remain unchanged.")

    print("Test dataset remains untouched.")

    print("Final model selection is still pending.")


if __name__ == "__main__":
    main()
