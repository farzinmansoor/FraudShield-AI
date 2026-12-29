
import json
import time
import joblib
import numpy as np
import pandas as pd

import matplotlib
matplotlib.use("Agg")

import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.base import clone

from sklearn.model_selection import (
    StratifiedKFold,
    cross_val_predict
)

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    average_precision_score,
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


# 1. Select thresholds using OOF predictions
def select_thresholds(y_true, scores):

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
        out=np.zeros_like(precision),
        where=(precision + recall) > 0
    )

    best_index = np.argmax(f1)

    eligible = np.flatnonzero(
        recall >= 0.70
    )

    recall_index = eligible[
        np.argmax(precision[eligible])
    ]

    return {
        "optimized": float(
            thresholds[best_index]
        ),

        "recall": float(
            thresholds[recall_index]
        ),

        "OOF_Best_F1": float(
            f1[best_index]
        ),

        "OOF_Recall_Target": float(
            recall[recall_index]
        )
    }


# 2. Calculate classification metrics
def calculate_metrics(
    model_name,
    y_true,
    scores,
    threshold
):

    predictions = (
        scores >= threshold
    ).astype(int)

    tn, fp, fn, tp = confusion_matrix(
        y_true,
        predictions,
        labels=[0, 1]
    ).ravel()

    return {
        "Model": model_name,
        "Dataset": "validation",

        "Accuracy": accuracy_score(
            y_true, predictions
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

        "ROC_AUC": roc_auc_score(
            y_true, scores
        ),

        "Average_Precision":
            average_precision_score(
                y_true, scores
            ),

        "True_Negatives": int(tn),
        "False_Positives": int(fp),
        "False_Negatives": int(fn),
        "True_Positives": int(tp),

        "Threshold": float(threshold)
    }


def main():

    start_time = time.perf_counter()

    print("\nFraudShield AI - Optimized Model Comparison")
    print("=" * 70)


    # 3. Load training and validation datasets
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

    assert set(y_train.unique()) == {0, 1}
    assert set(y_val.unique()) == {0, 1}

    print("\nTraining Dataset:", X_train.shape)
    print("Validation Dataset:", X_val.shape)

    print("\nDataset validation checks passed!")


    # 4. Create output directories
    metrics_dir = REPORTS_DIR / "metrics"

    optimization_dir = (
        metrics_dir / "optimization"
    )

    figures_dir = (
        FIGURES_DIR / "optimization"
    )

    optimization_dir.mkdir(
        parents=True,
        exist_ok=True
    )

    figures_dir.mkdir(
        parents=True,
        exist_ok=True
    )


    # 5. Load calibration registry
    with open(
        ARTIFACTS_DIR / "calibration_registry.json"
    ) as file:

        registry = json.load(file)

    assert len(registry) == 8

    calibration_results = pd.read_csv(
        optimization_dir /
        "probability_calibration_results.csv"
    )

    print("\nCalibrated Pipelines:", len(registry))


    # 6. Define outer cross-validation
    # Each outer fold fits its own calibration
    # using only the outer training partition.
    cv = StratifiedKFold(
        n_splits=5,
        shuffle=True,
        random_state=RANDOM_STATE
    )

    calibrated_metrics = []
    calibrated_thresholds = {}

    print("\nStarting calibrated threshold optimization...")


    # 7. Evaluate calibrated models
    for key, config in registry.items():

        model_name = config["model_name"]

        method = config[
            "calibration_method"
        ].capitalize()

        artifact_name = config["artifact"]

        display_name = (
            f"{method} - {model_name}"
        )

        print("\n" + "=" * 70)
        print("Model:", display_name)
        print("=" * 70)

        model = joblib.load(
            ARTIFACTS_DIR / artifact_name
        )

        # 8. Generate nested OOF probabilities
        oof_probabilities = cross_val_predict(
            clone(model),
            X_train,
            y_train,
            cv=cv,
            method="predict_proba",
            n_jobs=1
        )[:, 1]

        assert len(oof_probabilities) == len(y_train)

        assert np.isfinite(
            oof_probabilities
        ).all()

        assert (
            (oof_probabilities >= 0)
            & (oof_probabilities <= 1)
        ).all()

        print(
            "\nOOF Predictions:",
            len(oof_probabilities)
        )


        # 9. Select new calibrated thresholds
        thresholds = select_thresholds(
            y_train,
            oof_probabilities
        )

        print(
            f"Optimized Threshold: "
            f"{thresholds['optimized']:.6f}"
        )

        print(
            f"Recall-Oriented Threshold: "
            f"{thresholds['recall']:.6f}"
        )

        print(
            f"OOF Best F1: "
            f"{thresholds['OOF_Best_F1']:.4f}"
        )


        # 10. Generate validation probabilities
        fraud_index = list(
            model.classes_
        ).index(1)

        val_probabilities = model.predict_proba(
            X_val
        )[:, fraud_index]

        assert np.isfinite(
            val_probabilities
        ).all()

        assert (
            (val_probabilities >= 0)
            & (val_probabilities <= 1)
        ).all()


        # 11. Retrieve calibration metrics
        calibration_row = calibration_results.loc[
            (
                calibration_results["Model"]
                == model_name
            )
            &
            (
                calibration_results["Calibration"]
                == method
            )
        ].iloc[0]


        # 12. Evaluate three threshold strategies
        strategies = {
            "Default": 0.5,

            "Optimized":
                thresholds["optimized"],

            "Recall":
                thresholds["recall"]
        }

        for strategy, threshold in strategies.items():

            results = calculate_metrics(
                f"{strategy} - {display_name}",
                y_val,
                val_probabilities,
                threshold
            )

            results["Stage"] = (
                "Probability Calibration"
            )

            results["Algorithm"] = model_name
            results["Calibration"] = method
            results["Strategy"] = strategy
            results["Artifact"] = artifact_name

            results["Brier_Score"] = float(
                calibration_row["Brier_Score"]
            )

            results["Log_Loss"] = float(
                calibration_row["Log_Loss"]
            )

            results["ECE"] = float(
                calibration_row["ECE"]
            )

            calibrated_metrics.append(results)

            print(f"\n{strategy} Threshold Results:")

            print(
                f"Accuracy:  "
                f"{results['Accuracy']:.4f}"
            )

            print(
                f"Precision: "
                f"{results['Precision']:.4f}"
            )

            print(
                f"Recall:    "
                f"{results['Recall']:.4f}"
            )

            print(
                f"F1-Score:  "
                f"{results['F1_Score']:.4f}"
            )

            print(
                "Fraud Detected:",
                results["True_Positives"]
            )

            print(
                "False Positives:",
                results["False_Positives"]
            )


        # 13. Store calibrated thresholds
        calibrated_thresholds[key] = {
            "model_name": model_name,
            "calibration_method": method,
            "artifact": artifact_name,
            "score_type": "calibrated_probability",
            "default_threshold": 0.5,

            "optimized_threshold":
                thresholds["optimized"],

            "recall_threshold":
                thresholds["recall"],

            "oof_best_f1":
                thresholds["OOF_Best_F1"],

            "oof_recall_target":
                thresholds["OOF_Recall_Target"]
        }


    # 14. Save calibrated threshold results
    calibrated_df = pd.DataFrame(
        calibrated_metrics
    )

    assert len(calibrated_df) == 24

    calibrated_df.to_csv(
        optimization_dir /
        "calibrated_threshold_comparison.csv",
        index=False
    )

    threshold_path = (
        ARTIFACTS_DIR /
        "calibrated_thresholds.json"
    )

    with open(threshold_path, "w") as file:

        json.dump(
            calibrated_thresholds,
            file,
            indent=4
        )

    with open(threshold_path) as file:

        assert json.load(file) == calibrated_thresholds

    print("\nCalibrated threshold verification passed!")


    # 15. Load previous validation results
    required_columns = [
        "Model",
        "Dataset",
        "Accuracy",
        "Precision",
        "Recall",
        "F1_Score",
        "ROC_AUC",
        "Average_Precision",
        "True_Negatives",
        "False_Positives",
        "False_Negatives",
        "True_Positives"
    ]

    previous_results = []

    metric_files = sorted(
        metrics_dir.glob(
            "*_validation_metrics.csv"
        )
    )

    for path in metric_files:

        df = pd.read_csv(path)

        if not set(required_columns).issubset(
            df.columns
        ):
            continue

        df = df.loc[
            df["Dataset"].str.lower()
            == "validation"
        ].copy()

        for _, row in df.iterrows():

            name = str(row["Model"])
            lower_name = name.lower()

            if lower_name.startswith(
                (
                    "default threshold",
                    "optimized threshold",
                    "recall threshold"
                )
            ):

                stage = "Threshold Optimization"

            elif lower_name.startswith("log "):

                stage = "Feature Transformation"

            elif lower_name.startswith("tuned "):

                stage = "Hyperparameter Tuning"

            elif lower_name.startswith(
                (
                    "weighted ",
                    "ros ",
                    "smotenc "
                )
            ):

                stage = "Imbalance Handling"

            else:

                stage = "Original ML"

            result = row.to_dict()
            result["Stage"] = stage
            result["Source_File"] = path.name

            previous_results.append(result)

    previous_df = pd.DataFrame(
        previous_results
    )

    assert not previous_df.empty

    print(
        "\nPrevious Validation Reports Loaded:",
        len(previous_df)
    )


    # 16. Combine all model results
    combined_df = pd.concat(
        [
            previous_df,
            calibrated_df
        ],
        ignore_index=True
    )

    combined_df = combined_df.drop_duplicates(
        subset=["Model", "Dataset"]
    )

    # Confirm every result uses the same
    # validation sample size and class counts.
    total_samples = (
        combined_df["True_Negatives"]
        + combined_df["False_Positives"]
        + combined_df["False_Negatives"]
        + combined_df["True_Positives"]
    )

    fraud_samples = (
        combined_df["True_Positives"]
        + combined_df["False_Negatives"]
    )

    assert (total_samples == len(y_val)).all()

    assert (
        fraud_samples == y_val.sum()
    ).all()

    assert np.isfinite(
        combined_df[
            [
                "Accuracy",
                "Precision",
                "Recall",
                "F1_Score",
                "ROC_AUC",
                "Average_Precision"
            ]
        ].to_numpy()
    ).all()

    combined_df = combined_df.sort_values(
        ["F1_Score", "Average_Precision"],
        ascending=False
    ).reset_index(drop=True)

    combined_df.insert(
        0,
        "Rank",
        np.arange(1, len(combined_df) + 1)
    )

    combined_df.to_csv(
        optimization_dir /
        "complete_optimized_model_comparison.csv",
        index=False
    )

    print("\nCombined result validation passed!")


    # 17. Create metric leaderboards
    leaderboard_metrics = [
        "F1_Score",
        "Precision",
        "Recall",
        "ROC_AUC",
        "Average_Precision",
        "Accuracy"
    ]

    leaderboard_rows = []

    for metric in leaderboard_metrics:

        ranked = combined_df.sort_values(
            metric,
            ascending=False
        ).head(5)

        for rank, (_, row) in enumerate(
            ranked.iterrows(),
            start=1
        ):

            leaderboard_rows.append({
                "Metric": metric,
                "Rank": rank,
                "Model": row["Model"],
                "Value": row[metric],
                "Stage": row["Stage"]
            })

    leaderboard_df = pd.DataFrame(
        leaderboard_rows
    )

    leaderboard_df.to_csv(
        optimization_dir /
        "optimized_metric_leaderboards.csv",
        index=False
    )


    # 18. Find best configuration per stage
    best_stage_df = (
        combined_df
        .groupby("Stage", sort=False)
        .head(1)
        .reset_index(drop=True)
    )

    best_stage_df.to_csv(
        optimization_dir /
        "best_model_per_optimization_stage.csv",
        index=False
    )


    # 19. Create calibrated model shortlist
    # Keep the best F1 strategy for each
    # calibrated artifact.
    shortlist_df = (
        calibrated_df
        .sort_values(
            ["F1_Score", "Average_Precision"],
            ascending=False
        )
        .groupby("Artifact", sort=False)
        .head(1)
        .reset_index(drop=True)
    )

    shortlist_df.to_csv(
        optimization_dir /
        "calibrated_model_shortlist.csv",
        index=False
    )


    # 20. Identify leading configurations
    best_f1 = combined_df.iloc[0]

    best_recall = combined_df.loc[
        combined_df["Recall"].idxmax()
    ]

    best_roc = combined_df.loc[
        combined_df["ROC_AUC"].idxmax()
    ]

    best_ap = combined_df.loc[
        combined_df["Average_Precision"].idxmax()
    ]

    best_calibration = calibration_results.sort_values(
        "Brier_Score"
    ).iloc[0]

    best_calibrated_f1 = shortlist_df.iloc[0]

    candidates = {
        "best_validation_f1": {
            "model": str(best_f1["Model"]),
            "f1": float(best_f1["F1_Score"])
        },

        "best_validation_recall": {
            "model": str(best_recall["Model"]),
            "recall": float(best_recall["Recall"])
        },

        "best_validation_roc_auc": {
            "model": str(best_roc["Model"]),
            "roc_auc": float(best_roc["ROC_AUC"])
        },

        "best_validation_average_precision": {
            "model": str(best_ap["Model"]),
            "average_precision":
                float(best_ap["Average_Precision"])
        },

        "best_calibration": {
            "model": str(best_calibration["Model"]),
            "method": str(
                best_calibration["Calibration"]
            ),
            "artifact": str(
                best_calibration["Artifact"]
            ),
            "brier_score": float(
                best_calibration["Brier_Score"]
            )
        },

        "best_calibrated_f1": {
            "model": str(
                best_calibrated_f1["Model"]
            ),
            "artifact": str(
                best_calibrated_f1["Artifact"]
            ),
            "threshold": float(
                best_calibrated_f1["Threshold"]
            ),
            "f1": float(
                best_calibrated_f1["F1_Score"]
            )
        },

        "selection_status":
            "Provisional - ANN comparison pending"
    }

    candidates_path = (
        ARTIFACTS_DIR /
        "optimized_model_candidates.json"
    )

    with open(candidates_path, "w") as file:

        json.dump(
            candidates,
            file,
            indent=4
        )


    # 21. Chart: Top 15 configurations
    top_models = combined_df.head(15)

    plt.figure(figsize=(13, 9))

    sns.barplot(
        data=top_models,
        x="F1_Score",
        y="Model",
        color="teal"
    )

    plt.title("Top 15 ML Configurations by F1-Score")
    plt.xlabel("Validation F1-Score")
    plt.ylabel("Model Configuration")
    plt.tight_layout()

    plt.savefig(
        figures_dir /
        "45_optimized_top_15_f1.png",
        dpi=300,
        bbox_inches="tight"
    )

    plt.close()


    # 22. Chart: Best model per stage
    plt.figure(figsize=(11, 6))

    sns.barplot(
        data=best_stage_df,
        x="F1_Score",
        y="Stage",
        color="steelblue"
    )

    plt.title("Best F1-Score per Optimization Stage")
    plt.tight_layout()

    plt.savefig(
        figures_dir /
        "46_best_optimization_stage.png",
        dpi=300,
        bbox_inches="tight"
    )

    plt.close()


    # 23. Chart: Precision-recall trade-off
    plt.figure(figsize=(11, 8))

    sns.scatterplot(
        data=combined_df,
        x="Recall",
        y="Precision",
        hue="Stage",
        s=85,
        alpha=0.8
    )

    plt.title("All Models - Precision Recall Trade-off")
    plt.xlim(0, 1)
    plt.ylim(0, 1)
    plt.grid(alpha=0.3)
    plt.tight_layout()

    plt.savefig(
        figures_dir /
        "47_optimized_precision_recall.png",
        dpi=300,
        bbox_inches="tight"
    )

    plt.close()


    # 24. Chart: Performance heatmap
    heatmap_columns = [
        "Accuracy",
        "Precision",
        "Recall",
        "F1_Score",
        "ROC_AUC",
        "Average_Precision"
    ]

    plt.figure(figsize=(12, 10))

    sns.heatmap(
        top_models.set_index("Model")[
            heatmap_columns
        ],
        annot=True,
        fmt=".3f",
        cmap="YlGnBu",
        vmin=0,
        vmax=1
    )

    plt.title("Top 15 Model Performance Heatmap")
    plt.tight_layout()

    plt.savefig(
        figures_dir /
        "48_optimized_performance_heatmap.png",
        dpi=300,
        bbox_inches="tight"
    )

    plt.close()


    # 25. Chart: Fraud detection comparison
    fraud_comparison = (
        top_models.set_index("Model")[
            [
                "True_Positives",
                "False_Negatives"
            ]
        ]
    )

    fraud_comparison.plot(
        kind="barh",
        stacked=True,
        figsize=(13, 9),
        color=["seagreen", "indianred"]
    )

    plt.title("Fraud Detected vs Fraud Missed")
    plt.xlabel("Number of Fraudulent Transactions")
    plt.gca().invert_yaxis()
    plt.tight_layout()

    plt.savefig(
        figures_dir /
        "49_optimized_fraud_detection.png",
        dpi=300,
        bbox_inches="tight"
    )

    plt.close()


    # 26. Chart: Calibrated model strategies
    calibrated_df["Configuration"] = (
        calibrated_df["Calibration"]
        + " - "
        + calibrated_df["Algorithm"]
    )

    pivot = calibrated_df.pivot(
        index="Configuration",
        columns="Strategy",
        values="F1_Score"
    )

    pivot[
        ["Default", "Optimized", "Recall"]
    ].plot(
        kind="barh",
        figsize=(12, 8)
    )

    plt.title("Calibrated Model Threshold Strategies")
    plt.xlabel("Validation F1-Score")
    plt.tight_layout()

    plt.savefig(
        figures_dir /
        "50_calibrated_threshold_strategies.png",
        dpi=300,
        bbox_inches="tight"
    )

    plt.close()


    # 27. Chart: Calibration vs classification
    plt.figure(figsize=(11, 7))

    sns.scatterplot(
        data=shortlist_df,
        x="Brier_Score",
        y="F1_Score",
        hue="Algorithm",
        style="Calibration",
        s=140
    )

    plt.title("Probability Quality vs Classification F1")
    plt.grid(alpha=0.3)
    plt.tight_layout()

    plt.savefig(
        figures_dir /
        "51_calibration_vs_classification.png",
        dpi=300,
        bbox_inches="tight"
    )

    plt.close()


    # 28. Display complete leaderboard
    display_columns = [
        "Rank",
        "Model",
        "Accuracy",
        "Precision",
        "Recall",
        "F1_Score",
        "ROC_AUC",
        "Average_Precision"
    ]

    print("\n" + "=" * 70)
    print("COMPLETE OPTIMIZED MODEL LEADERBOARD")
    print("=" * 70)

    print(
        combined_df[display_columns]
        .round(4)
        .to_string(index=False)
    )

    print("\nBest Model Per Optimization Stage:")

    print(
        best_stage_df[
            [
                "Stage",
                "Model",
                "Precision",
                "Recall",
                "F1_Score"
            ]
        ]
        .round(4)
        .to_string(index=False)
    )

    print("\nCalibrated Model Shortlist:")

    print(
        shortlist_df[
            [
                "Model",
                "Threshold",
                "Precision",
                "Recall",
                "F1_Score",
                "Brier_Score"
            ]
        ]
        .round(6)
        .to_string(index=False)
    )


    # 29. Display leading candidates
    print("\nLeading Model Candidates:")

    print(
        json.dumps(
            candidates,
            indent=4
        )
    )


    # 30. Final completion summary
    elapsed = time.perf_counter() - start_time

    print("\n" + "=" * 70)
    print("Optimized model comparison completed successfully!")

    print(
        "\nPrevious Configurations:",
        len(previous_df)
    )

    print("Calibrated Pipelines: 8")
    print("Calibrated Threshold Configurations: 24")
    print("Outer CV Runs: 40")

    print(
        "OOF Predictions Generated:",
        8 * len(X_train)
    )

    print(
        "Total Unique Configurations:",
        len(combined_df)
    )

    print("Generated CSV Reports: 5")
    print("Generated JSON Files: 2")
    print("Generated Comparison Charts: 7")

    print(
        f"\nTotal Execution Time: "
        f"{elapsed:.4f} seconds"
    )

    print("\nReports saved at:")
    print(optimization_dir)

    print("\nCharts saved at:")
    print(figures_dir)

    print("\nCalibrated thresholds saved at:")
    print(threshold_path)

    print("\nModel candidates saved at:")
    print(candidates_path)

    print("\nCalibrated thresholds selected using training OOF predictions.")
    print("External validation used for comparison only.")
    print("Original model artifacts remain unchanged.")
    print("Test dataset remains untouched.")
    print("ANN comparison is still pending.")
    print("Final model selection is still pending.")


if __name__ == "__main__":
    main()
