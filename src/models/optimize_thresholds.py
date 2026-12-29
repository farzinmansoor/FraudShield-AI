
import pandas as pd
import numpy as np
import joblib
import json
import time

import matplotlib
matplotlib.use("Agg")

import matplotlib.pyplot as plt

from sklearn.base import clone
from sklearn.model_selection import StratifiedKFold

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
    precision_recall_curve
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


# 1. Generate fraud or anomaly scores
def get_scores(pipeline, X, is_isolation):

    if is_isolation:

        return -pipeline.score_samples(X)

    fraud_index = list(
        pipeline.classes_
    ).index(1)

    return pipeline.predict_proba(
        X
    )[:, fraud_index]


# 2. Generate predictions using a threshold
def threshold_predictions(scores, threshold):

    return (
        scores >= threshold
    ).astype(int)


# 3. Calculate threshold performance
def calculate_metrics(y_true, scores, threshold):

    predictions = threshold_predictions(
        scores,
        threshold
    )

    tn, fp, fn, tp = confusion_matrix(
        y_true,
        predictions,
        labels=[0, 1]
    ).ravel()

    return {
        "Threshold": float(threshold),

        "Accuracy": accuracy_score(
            y_true,
            predictions
        ),

        "Precision": precision_score(
            y_true,
            predictions,
            zero_division=0
        ),

        "Recall": recall_score(
            y_true,
            predictions,
            zero_division=0
        ),

        "F1_Score": f1_score(
            y_true,
            predictions,
            zero_division=0
        ),

        "True_Negatives": int(tn),
        "False_Positives": int(fp),
        "False_Negatives": int(fn),
        "True_Positives": int(tp),

        "Flagged_Rate": float(
            predictions.mean()
        )
    }


# 4. Generate out-of-fold scores
def generate_oof_scores(
    pipeline,
    X,
    y,
    cv,
    is_isolation
):

    oof_scores = np.full(
        len(X),
        np.nan
    )

    fold_assignments = np.zeros(
        len(X),
        dtype=int
    )

    for fold, (train_idx, val_idx) in enumerate(
        cv.split(X, y),
        start=1
    ):

        fold_pipeline = clone(
            pipeline
        )

        X_fold_train = X.iloc[
            train_idx
        ]

        y_fold_train = y.iloc[
            train_idx
        ]

        X_fold_val = X.iloc[
            val_idx
        ]

        if is_isolation:

            fold_pipeline.fit(
                X_fold_train
            )

        else:

            fold_pipeline.fit(
                X_fold_train,
                y_fold_train
            )

        fold_scores = get_scores(
            fold_pipeline,
            X_fold_val,
            is_isolation
        )

        assert np.isnan(
            oof_scores[val_idx]
        ).all()

        oof_scores[val_idx] = fold_scores

        fold_assignments[val_idx] = fold

        print(
            f"Fold {fold}: "
            f"{len(train_idx)} training, "
            f"{len(val_idx)} held-out samples"
        )

    assert np.isfinite(
        oof_scores
    ).all()

    assert (
        fold_assignments > 0
    ).all()

    return oof_scores, fold_assignments


# 5. Evaluate all distinct score thresholds
def create_threshold_table(y_true, scores):

    precision, recall, thresholds = (
        precision_recall_curve(
            y_true,
            scores
        )
    )

    precision = precision[:-1]
    recall = recall[:-1]

    f1 = np.divide(
        2 * precision * recall,
        precision + recall,

        out=np.zeros_like(
            precision
        ),

        where=(
            precision + recall
        ) > 0
    )

    threshold_df = pd.DataFrame({
        "Threshold": thresholds,
        "Precision": precision,
        "Recall": recall,
        "F1_Score": f1
    })

    assert not threshold_df.empty

    assert np.isfinite(
        threshold_df.to_numpy()
    ).all()

    return threshold_df


# 6. Select maximum-F1 threshold
def select_best_threshold(threshold_df):

    ranked = threshold_df.sort_values(
        by=[
            "F1_Score",
            "Precision",
            "Threshold"
        ],

        ascending=[
            False,
            False,
            False
        ]
    )

    return ranked.iloc[0]


# 7. Select recall-oriented threshold
def select_recall_threshold(
    threshold_df,
    target_recall=0.70
):

    eligible = threshold_df.loc[
        threshold_df["Recall"]
        >= target_recall
    ]

    if eligible.empty:

        return None

    ranked = eligible.sort_values(
        by=[
            "Precision",
            "F1_Score",
            "Threshold"
        ],

        ascending=[
            False,
            False,
            False
        ]
    )

    return ranked.iloc[0]


def main():

    total_start_time = time.perf_counter()

    # 8. Load datasets
    train_df = pd.read_csv(
        PROCESSED_DATA_DIR / "train.csv"
    )

    val_df = pd.read_csv(
        PROCESSED_DATA_DIR / "validation.csv"
    )

    preprocessor = joblib.load(
        ARTIFACTS_DIR / "preprocessor.joblib"
    )

    input_features = list(
        preprocessor.feature_names_in_
    )

    X_train = train_df[input_features].copy()
    y_train = train_df[TARGET_COLUMN].copy()

    X_val = val_df[input_features].copy()
    y_val = val_df[TARGET_COLUMN].copy()

    assert set(
        train_df["Transaction_ID"]
    ).isdisjoint(
        val_df["Transaction_ID"]
    )

    assert not X_train.isna().any().any()
    assert not X_val.isna().any().any()

    print("\nFraudShield AI - Threshold Optimization")
    print("=" * 70)

    print("\nTraining Dataset:", X_train.shape)
    print("Validation Dataset:", X_val.shape)

    print("\nTraining Class Distribution:")
    print(y_train.value_counts().sort_index())

    print("\nDataset validation checks passed!")


    # 9. Define model configurations
    model_configs = [
        {
            "name": "Tuned Logistic Regression",
            "slug": "tuned_logistic_regression",
            "file": "tuned_logistic_regression_pipeline.joblib",
            "is_isolation": False
        },
        {
            "name": "Log Logistic Regression",
            "slug": "log_logistic_regression",
            "file": "log_logistic_regression_pipeline.joblib",
            "is_isolation": False
        },
        {
            "name": "Tuned Decision Tree",
            "slug": "tuned_decision_tree",
            "file": "tuned_decision_tree_pipeline.joblib",
            "is_isolation": False
        },
        {
            "name": "Tuned Random Forest",
            "slug": "tuned_random_forest",
            "file": "tuned_random_forest_pipeline.joblib",
            "is_isolation": False
        },
        {
            "name": "Tuned Isolation Forest",
            "slug": "tuned_isolation_forest",
            "file": "tuned_isolation_forest_pipeline.joblib",
            "is_isolation": True
        }
    ]


    # 10. Configure cross-validation
    cv = StratifiedKFold(
        n_splits=5,
        shuffle=True,
        random_state=RANDOM_STATE
    )

    target_recall = 0.70

    print("\nModel Configurations:", len(model_configs))
    print("CV Folds:", cv.n_splits)

    print(
        "Total CV Training Runs:",
        len(model_configs) * cv.n_splits
    )

    print(
        f"Exploratory Recall Target: "
        f"{target_recall:.0%}"
    )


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


    # 12. Initialize result storage
    summary_rows = []
    threshold_configs = {}
    all_threshold_results = []
    all_oof_results = []


    # 13. Optimize each model
    for config in model_configs:

        model_name = config["name"]
        slug = config["slug"]

        is_isolation = config[
            "is_isolation"
        ]

        pipeline = joblib.load(
            ARTIFACTS_DIR / config["file"]
        )

        print("\n" + "=" * 70)
        print("Optimizing:", model_name)
        print("=" * 70)


        # 14. Generate OOF scores
        oof_scores, fold_assignments = (
            generate_oof_scores(
                pipeline,
                X_train,
                y_train,
                cv,
                is_isolation
            )
        )

        print("\nOOF Scores Generated:", len(oof_scores))

        print("\nOOF Score Statistics:")

        print(
            pd.Series(oof_scores)
            .describe()
            .round(4)
        )

        oof_df = pd.DataFrame({
            "Model": model_name,

            "Transaction_ID":
                train_df["Transaction_ID"],

            "Fold": fold_assignments,

            "Actual_Class":
                y_train.to_numpy(),

            "Score": oof_scores
        })

        all_oof_results.append(
            oof_df
        )


        # 15. Evaluate candidate thresholds
        threshold_df = create_threshold_table(
            y_train,
            oof_scores
        )

        print(
            "\nCandidate Thresholds:",
            len(threshold_df)
        )

        best_row = select_best_threshold(
            threshold_df
        )

        recall_row = select_recall_threshold(
            threshold_df,
            target_recall
        )

        best_threshold = float(
            best_row["Threshold"]
        )


        # 16. Display best OOF threshold
        print("\nBest F1 Threshold:")

        print(
            f"Threshold: "
            f"{best_threshold:.6f}"
        )

        print(
            f"OOF Precision: "
            f"{best_row['Precision']:.4f}"
        )

        print(
            f"OOF Recall: "
            f"{best_row['Recall']:.4f}"
        )

        print(
            f"OOF F1-Score: "
            f"{best_row['F1_Score']:.4f}"
        )

        recall_threshold = None

        if recall_row is not None:

            recall_threshold = float(
                recall_row["Threshold"]
            )

            print("\nRecall-Oriented Threshold:")

            print(
                f"Threshold: "
                f"{recall_threshold:.6f}"
            )

            print(
                f"OOF Precision: "
                f"{recall_row['Precision']:.4f}"
            )

            print(
                f"OOF Recall: "
                f"{recall_row['Recall']:.4f}"
            )

            print(
                f"OOF F1-Score: "
                f"{recall_row['F1_Score']:.4f}"
            )


        # 17. Identify original model threshold
        if is_isolation:

            default_threshold = float(
                -pipeline.named_steps[
                    "model"
                ].offset_
            )

        else:

            default_threshold = 0.5


        # 18. Score external validation dataset
        # The saved pipeline was fitted on training data.
        val_scores = get_scores(
            pipeline,
            X_val,
            is_isolation
        )

        assert np.isfinite(
            val_scores
        ).all()


        # 19. Obtain native default predictions
        native_predictions = pipeline.predict(
            X_val
        )

        if is_isolation:

            default_predictions = np.where(
                native_predictions == -1,
                1,
                0
            )

        else:

            default_predictions = native_predictions


        # 20. Evaluate default threshold
        default_result = evaluate_model(
            model_name=f"Default Threshold - {model_name}",
            y_true=y_val,
            y_pred=default_predictions,
            y_score=val_scores,
            dataset_name="validation"
        )


        # 21. Evaluate optimized F1 threshold
        best_predictions = threshold_predictions(
            val_scores,
            best_threshold
        )

        best_result = evaluate_model(
            model_name=f"Optimized Threshold - {model_name}",
            y_true=y_val,
            y_pred=best_predictions,
            y_score=val_scores,
            dataset_name="validation"
        )


        # 22. Store default and optimized results
        for strategy, threshold, result in [
            (
                "Default",
                default_threshold,
                default_result
            ),
            (
                "Maximum OOF F1",
                best_threshold,
                best_result
            )
        ]:

            row = dict(result)

            row["Algorithm"] = model_name
            row["Strategy"] = strategy
            row["Threshold"] = threshold

            summary_rows.append(row)


        # 23. Evaluate recall-oriented threshold
        if recall_threshold is not None:

            recall_predictions = threshold_predictions(
                val_scores,
                recall_threshold
            )

            recall_result = evaluate_model(
                model_name=f"Recall Threshold - {model_name}",
                y_true=y_val,
                y_pred=recall_predictions,
                y_score=val_scores,
                dataset_name="validation"
            )

            row = dict(recall_result)

            row["Algorithm"] = model_name
            row["Strategy"] = "Recall Oriented"
            row["Threshold"] = recall_threshold

            summary_rows.append(row)


        # 24. Display improvement
        print("\nThreshold Optimization Comparison:")

        print(
            f"Default Threshold: "
            f"{default_threshold:.6f}"
        )

        print(
            f"Optimized Threshold: "
            f"{best_threshold:.6f}"
        )

        for metric in [
            "Accuracy",
            "Precision",
            "Recall",
            "F1_Score",
            "ROC_AUC",
            "Average_Precision"
        ]:

            before = default_result[metric]
            after = best_result[metric]

            print(
                f"{metric:20s}: "
                f"{before:.4f} -> {after:.4f} "
                f"({after - before:+.4f})"
            )

        print("\nFraud Detection:")

        for metric in [
            "True_Positives",
            "False_Negatives",
            "False_Positives"
        ]:

            print(
                f"{metric:20s}: "
                f"{default_result[metric]} -> "
                f"{best_result[metric]}"
            )


        # 25. Save threshold configuration
        threshold_configs[slug] = {
            "model_name": model_name,

            "pipeline_file":
                config["file"],

            "score_type": (
                "anomaly_score"
                if is_isolation
                else "classification_score"
            ),

            "default_threshold":
                default_threshold,

            "optimized_threshold":
                best_threshold,

            "recall_threshold":
                recall_threshold,

            "oof_precision":
                float(best_row["Precision"]),

            "oof_recall":
                float(best_row["Recall"]),

            "oof_f1":
                float(best_row["F1_Score"]),

            "selection_method":
                "Maximum F1 on out-of-fold scores",

            "prediction_rule":
                "score >= threshold"
        }


        # 26. Store threshold search results
        threshold_df["Model"] = model_name

        all_threshold_results.append(
            threshold_df
        )


        # 27. Generate threshold performance chart
        plt.figure(figsize=(11, 7))

        for metric in [
            "Precision",
            "Recall",
            "F1_Score"
        ]:

            plt.plot(
                threshold_df["Threshold"],
                threshold_df[metric],
                label=metric
            )

        plt.axvline(
            default_threshold,
            color="gray",
            linestyle="--",
            label="Default threshold"
        )

        plt.axvline(
            best_threshold,
            color="red",
            linestyle="--",
            label="Optimized threshold"
        )

        if recall_threshold is not None:

            plt.axvline(
                recall_threshold,
                color="green",
                linestyle=":",
                label="Recall-oriented threshold"
            )

        plt.title(
            f"{model_name} - OOF Threshold Analysis"
        )

        plt.xlabel("Classification / Anomaly Threshold")
        plt.ylabel("Metric Score")
        plt.ylim(0, 1.05)
        plt.legend()
        plt.grid(alpha=0.3)
        plt.tight_layout()

        plt.savefig(
            figures_dir /
            f"threshold_analysis_{slug}.png",
            dpi=300,
            bbox_inches="tight"
        )

        plt.close()


    # 28. Combine results
    summary_df = pd.DataFrame(
        summary_rows
    )

    oof_results_df = pd.concat(
        all_oof_results,
        ignore_index=True
    )

    threshold_results_df = pd.concat(
        all_threshold_results,
        ignore_index=True
    )

    assert len(oof_results_df) == (
        len(model_configs) * len(X_train)
    )

    assert len(threshold_configs) == 5

    assert np.isfinite(
        summary_df["F1_Score"]
    ).all()


    # 29. Save optimization reports
    summary_df.to_csv(
        metrics_dir /
        "threshold_optimization_results.csv",
        index=False
    )

    oof_results_df.to_csv(
        metrics_dir /
        "threshold_oof_predictions.csv",
        index=False
    )

    threshold_results_df.to_csv(
        metrics_dir /
        "threshold_search_results.csv",
        index=False
    )


    # 30. Save thresholds as JSON
    threshold_path = (
        ARTIFACTS_DIR /
        "optimized_thresholds.json"
    )

    with open(
        threshold_path,
        "w"
    ) as file:

        json.dump(
            threshold_configs,
            file,
            indent=4
        )


    # 31. Verify saved thresholds
    with open(
        threshold_path,
        "r"
    ) as file:

        loaded_thresholds = json.load(
            file
        )

    assert loaded_thresholds == threshold_configs

    print("\nSaved threshold verification passed!")


    # 32. Generate model comparison table
    default_df = summary_df.loc[
        summary_df["Strategy"] == "Default"
    ].set_index("Algorithm")

    optimized_df = summary_df.loc[
        summary_df["Strategy"] == "Maximum OOF F1"
    ].set_index("Algorithm")

    comparison_df = pd.DataFrame({
        "Default_Threshold":
            default_df["Threshold"],

        "Optimized_Threshold":
            optimized_df["Threshold"],

        "Default_F1":
            default_df["F1_Score"],

        "Optimized_F1":
            optimized_df["F1_Score"],

        "F1_Improvement":
            optimized_df["F1_Score"]
            - default_df["F1_Score"],

        "Default_Precision":
            default_df["Precision"],

        "Optimized_Precision":
            optimized_df["Precision"],

        "Default_Recall":
            default_df["Recall"],

        "Optimized_Recall":
            optimized_df["Recall"],

        "Default_Fraud_Detected":
            default_df["True_Positives"],

        "Optimized_Fraud_Detected":
            optimized_df["True_Positives"],

        "Default_False_Positives":
            default_df["False_Positives"],

        "Optimized_False_Positives":
            optimized_df["False_Positives"]
    })

    comparison_df = comparison_df.sort_values(
        by="Optimized_F1",
        ascending=False
    )

    comparison_df.to_csv(
        metrics_dir /
        "threshold_optimization_comparison.csv"
    )

    print("\n" + "=" * 70)
    print("THRESHOLD OPTIMIZATION COMPARISON")
    print("=" * 70)

    print(
        comparison_df.round(4)
        .to_string()
    )


    # 33. Generate comparison charts
    chart_configs = [
        (
            ["Default_F1", "Optimized_F1"],
            "Threshold Optimization - F1 Comparison",
            "F1-Score",
            "34_threshold_f1_comparison.png"
        ),
        (
            ["Default_Recall", "Optimized_Recall"],
            "Threshold Optimization - Recall Comparison",
            "Recall",
            "35_threshold_recall_comparison.png"
        ),
        (
            ["Default_Precision", "Optimized_Precision"],
            "Threshold Optimization - Precision Comparison",
            "Precision",
            "36_threshold_precision_comparison.png"
        ),
        (
            [
                "Default_Fraud_Detected",
                "Optimized_Fraud_Detected"
            ],
            "Threshold Optimization - Fraud Detection",
            "Fraudulent Transactions Detected",
            "37_threshold_fraud_detection.png"
        ),
        (
            [
                "Default_False_Positives",
                "Optimized_False_Positives"
            ],
            "Threshold Optimization - False Positives",
            "False Positive Count",
            "38_threshold_false_positives.png"
        )
    ]

    for columns, title, ylabel, filename in chart_configs:

        ax = comparison_df[columns].plot(
            kind="bar",
            figsize=(12, 7),
            color=["steelblue", "teal"]
        )

        ax.set_title(title)
        ax.set_ylabel(ylabel)
        ax.set_ylim(bottom=0)

        ax.legend([
            "Default",
            "Optimized"
        ])

        plt.xticks(
            rotation=15,
            ha="right"
        )

        plt.tight_layout()

        plt.savefig(
            figures_dir / filename,
            dpi=300,
            bbox_inches="tight"
        )

        plt.close()


    # 34. Generate optimized model leaderboard
    leaderboard = summary_df.loc[
        summary_df["Strategy"] == "Maximum OOF F1"
    ].sort_values(
        by="F1_Score",
        ascending=False
    )

    print("\nOptimized Threshold Leaderboard:")

    print(
        leaderboard[[
            "Algorithm",
            "Threshold",
            "Accuracy",
            "Precision",
            "Recall",
            "F1_Score",
            "ROC_AUC",
            "Average_Precision",
            "True_Positives",
            "False_Negatives",
            "False_Positives"
        ]].round(4).to_string(index=False)
    )

    leaderboard.to_csv(
        metrics_dir /
        "threshold_optimized_leaderboard.csv",
        index=False
    )


    # 35. Generate recall-oriented leaderboard
    recall_leaderboard = summary_df.loc[
        summary_df["Strategy"] == "Recall Oriented"
    ].sort_values(
        by="F1_Score",
        ascending=False
    )

    print("\nRecall-Oriented Leaderboard:")

    print(
        recall_leaderboard[[
            "Algorithm",
            "Threshold",
            "Precision",
            "Recall",
            "F1_Score",
            "True_Positives",
            "False_Negatives",
            "False_Positives"
        ]].round(4).to_string(index=False)
    )

    recall_leaderboard.to_csv(
        metrics_dir /
        "recall_oriented_leaderboard.csv",
        index=False
    )


    # 36. Display current leading model
    best_model = leaderboard.iloc[0]

    print("\nLeading Optimized Configuration:")

    print(
        "Model:",
        best_model["Algorithm"]
    )

    print(
        f"Threshold: "
        f"{best_model['Threshold']:.6f}"
    )

    print(
        f"Validation F1: "
        f"{best_model['F1_Score']:.4f}"
    )

    print(
        f"Validation Recall: "
        f"{best_model['Recall']:.4f}"
    )

    print(
        f"Validation Precision: "
        f"{best_model['Precision']:.4f}"
    )


    # 37. Completion message
    total_time = (
        time.perf_counter() - total_start_time
    )

    print("\n" + "=" * 70)

    print(
        "Threshold optimization completed successfully!"
    )

    print("\nModels Evaluated: 5")
    print("CV Training Runs: 25")
    print("OOF Predictions Generated:", len(oof_results_df))
    print("Generated Optimization CSV Reports: 6")
    print("Generated Optimization Charts: 10")

    print(
        f"\nTotal Execution Time: "
        f"{total_time:.4f} seconds"
    )

    print("\nThreshold Configuration Saved At:")
    print(threshold_path)

    print("\nReports saved at:")
    print(metrics_dir)

    print("\nCharts saved at:")
    print(figures_dir)

    print("\nThresholds selected using OOF predictions.")

    print("External validation was not used to select thresholds.")

    print("Original model pipelines remain unchanged.")

    print("Test dataset remains untouched.")

    print("Probability calibration is still pending.")

    print("Final model selection is still pending.")


if __name__ == "__main__":
    main()
