
import json
import time
import joblib
import numpy as np
import pandas as pd

import matplotlib
matplotlib.use("Agg")

import matplotlib.pyplot as plt

from sklearn.base import clone
from sklearn.calibration import (
    CalibratedClassifierCV,
    calibration_curve
)

from sklearn.model_selection import StratifiedKFold

from sklearn.metrics import (
    brier_score_loss,
    log_loss,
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


# 1. Calculate Expected Calibration Error
def calculate_ece(y_true, probabilities, n_bins=10):

    y_true = np.asarray(y_true)
    probabilities = np.asarray(probabilities)

    bin_indices = np.minimum(
        (probabilities * n_bins).astype(int),
        n_bins - 1
    )

    ece = 0.0

    for i in range(n_bins):

        mask = bin_indices == i

        if not mask.any():
            continue

        actual_rate = y_true[mask].mean()
        predicted_rate = probabilities[mask].mean()

        bin_weight = mask.mean()

        ece += bin_weight * abs(
            actual_rate - predicted_rate
        )

    return float(ece)


# 2. Generate positive-class probabilities
def get_probabilities(model, X):

    fraud_index = list(
        model.classes_
    ).index(1)

    probabilities = model.predict_proba(
        X
    )[:, fraud_index]

    assert np.isfinite(probabilities).all()

    assert (
        (probabilities >= 0)
        & (probabilities <= 1)
    ).all()

    return probabilities


# 3. Calculate calibration metrics
def evaluate_calibration(
    model_name,
    method,
    y_true,
    probabilities
):

    actual_rate = float(
        np.mean(y_true)
    )

    mean_probability = float(
        np.mean(probabilities)
    )

    results = {
        "Model": model_name,
        "Calibration": method,

        "Brier_Score": brier_score_loss(
            y_true,
            probabilities
        ),

        "Log_Loss": log_loss(
            y_true,
            probabilities,
            labels=[0, 1]
        ),

        "ECE": calculate_ece(
            y_true,
            probabilities
        ),

        "ROC_AUC": roc_auc_score(
            y_true,
            probabilities
        ),

        "Average_Precision": average_precision_score(
            y_true,
            probabilities
        ),

        "Mean_Predicted_Probability":
            mean_probability,

        "Actual_Fraud_Rate":
            actual_rate,

        "Calibration_Bias":
            mean_probability - actual_rate
    }

    print("\nCalibration Method:", method)

    for key, value in results.items():

        if isinstance(
            value,
            (float, np.floating)
        ):

            print(
                f"{key:30s}: {value:.6f}"
            )

    return results


def main():

    start_time = time.perf_counter()

    # 4. Load training and validation data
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

    print("\nFraudShield AI - Probability Calibration")
    print("=" * 70)

    print("\nTraining Dataset:", X_train.shape)
    print("Validation Dataset:", X_val.shape)

    print(
        f"\nTraining Fraud Rate: "
        f"{y_train.mean():.4%}"
    )

    print(
        f"Validation Fraud Rate: "
        f"{y_val.mean():.4%}"
    )

    print("\nDataset validation checks passed!")


    # 5. Create output directories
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


    # 6. Define supervised models
    model_configs = [
        {
            "name": "Tuned Logistic Regression",
            "slug": "tuned_logistic_regression",
            "file": "tuned_logistic_regression_pipeline.joblib"
        },
        {
            "name": "Log Logistic Regression",
            "slug": "log_logistic_regression",
            "file": "log_logistic_regression_pipeline.joblib"
        },
        {
            "name": "Tuned Decision Tree",
            "slug": "tuned_decision_tree",
            "file": "tuned_decision_tree_pipeline.joblib"
        },
        {
            "name": "Tuned Random Forest",
            "slug": "tuned_random_forest",
            "file": "tuned_random_forest_pipeline.joblib"
        }
    ]

    calibration_methods = [
        "sigmoid",
        "isotonic"
    ]

    cv = StratifiedKFold(
        n_splits=5,
        shuffle=True,
        random_state=RANDOM_STATE
    )

    print("\nModels:", len(model_configs))
    print("Calibration Methods:", calibration_methods)
    print("CV Folds:", cv.n_splits)
    print("Total Configurations: 12")

    print(
        "Calibration Fold Training Runs:",
        len(model_configs)
        * len(calibration_methods)
        * cv.n_splits
    )


    # 7. Calculate constant probability baseline
    baseline_probabilities = np.full(
        len(y_val),
        y_train.mean()
    )

    baseline_results = evaluate_calibration(
        "Constant Probability Baseline",
        "Training Prevalence",
        y_val,
        baseline_probabilities
    )

    baseline_brier = baseline_results[
        "Brier_Score"
    ]

    pd.DataFrame(
        [baseline_results]
    ).to_csv(
        metrics_dir /
        "calibration_baseline.csv",
        index=False
    )


    # 8. Initialize result storage
    all_results = []
    all_predictions = []
    all_curve_results = []
    saved_artifacts = {}


    # 9. Evaluate each supervised model
    for config in model_configs:

        model_name = config["name"]
        slug = config["slug"]

        print("\n" + "=" * 70)
        print("Model:", model_name)
        print("=" * 70)

        original_pipeline = joblib.load(
            ARTIFACTS_DIR / config["file"]
        )

        probability_sets = {}

        # 10. Evaluate uncalibrated probabilities
        original_probabilities = get_probabilities(
            original_pipeline,
            X_val
        )

        original_results = evaluate_calibration(
            model_name,
            "Uncalibrated",
            y_val,
            original_probabilities
        )

        original_results["Artifact"] = config["file"]

        original_results["Training_Time"] = 0.0

        all_results.append(
            original_results
        )

        probability_sets[
            "Uncalibrated"
        ] = original_probabilities


        # 11. Train calibrated models
        for method in calibration_methods:

            print(
                f"\nTraining {method} calibration..."
            )

            calibration_start = time.perf_counter()

            calibrated_model = CalibratedClassifierCV(
                estimator=clone(
                    original_pipeline
                ),
                method=method,
                cv=cv,
                n_jobs=1,
                ensemble=False
            )

            calibrated_model.fit(
                X_train,
                y_train
            )

            training_time = (
                time.perf_counter()
                - calibration_start
            )

            probabilities = get_probabilities(
                calibrated_model,
                X_val
            )

            results = evaluate_calibration(
                model_name,
                method.capitalize(),
                y_val,
                probabilities
            )

            artifact_name = (
                f"calibrated_{method}_{slug}.joblib"
            )

            artifact_path = (
                ARTIFACTS_DIR / artifact_name
            )

            joblib.dump(
                calibrated_model,
                artifact_path
            )

            # 12. Verify saved calibrated model
            loaded_model = joblib.load(
                artifact_path
            )

            loaded_probabilities = get_probabilities(
                loaded_model,
                X_val
            )

            assert np.allclose(
                probabilities,
                loaded_probabilities
            )

            print(
                "\nSaved calibrated pipeline:",
                artifact_path
            )

            print(
                "Saved pipeline verification passed!"
            )

            results["Artifact"] = artifact_name

            results["Training_Time"] = training_time

            all_results.append(results)

            probability_sets[
                method.capitalize()
            ] = probabilities

            saved_artifacts[
                f"{slug}_{method}"
            ] = {
                "model_name": model_name,
                "calibration_method": method,
                "artifact": artifact_name,
                "score_type": "calibrated_probability"
            }


        # 13. Generate calibration curves
        plt.figure(figsize=(8, 7))

        plt.plot(
            [0, 1],
            [0, 1],
            linestyle="--",
            color="gray",
            label="Perfect Calibration"
        )

        for method, probabilities in probability_sets.items():

            actual_rates, predicted_rates = (
                calibration_curve(
                    y_val,
                    probabilities,
                    n_bins=10,
                    strategy="quantile"
                )
            )

            plt.plot(
                predicted_rates,
                actual_rates,
                marker="o",
                linewidth=2,
                label=method
            )

            curve_df = pd.DataFrame({
                "Model": model_name,
                "Calibration": method,
                "Mean_Predicted_Probability":
                    predicted_rates,
                "Actual_Fraud_Rate":
                    actual_rates
            })

            all_curve_results.append(
                curve_df
            )

            prediction_df = pd.DataFrame({
                "Model": model_name,
                "Calibration": method,
                "Transaction_ID":
                    val_df["Transaction_ID"],
                "Actual_Class":
                    y_val.to_numpy(),
                "Predicted_Probability":
                    probabilities
            })

            all_predictions.append(
                prediction_df
            )

        plt.title(
            f"{model_name} - Calibration Curve"
        )

        plt.xlabel("Mean Predicted Probability")
        plt.ylabel("Actual Fraud Rate")

        plt.xlim(0, 1)
        plt.ylim(0, 1)

        plt.legend()
        plt.grid(alpha=0.3)
        plt.tight_layout()

        plt.savefig(
            figures_dir /
            f"calibration_curve_{slug}.png",
            dpi=300,
            bbox_inches="tight"
        )

        plt.close()


        # 14. Generate probability distributions
        plt.figure(figsize=(10, 6))

        for method, probabilities in probability_sets.items():

            plt.hist(
                probabilities,
                bins=np.linspace(0, 1, 31),
                alpha=0.45,
                label=method
            )

        plt.axvline(
            y_train.mean(),
            linestyle="--",
            color="black",
            label="Training Fraud Rate"
        )

        plt.title(
            f"{model_name} - Probability Distribution"
        )

        plt.xlabel("Predicted Fraud Probability")
        plt.ylabel("Transaction Count")

        plt.legend()
        plt.grid(alpha=0.3)
        plt.tight_layout()

        plt.savefig(
            figures_dir /
            f"calibration_distribution_{slug}.png",
            dpi=300,
            bbox_inches="tight"
        )

        plt.close()


    # 15. Combine calibration results
    results_df = pd.DataFrame(
        all_results
    )

    predictions_df = pd.concat(
        all_predictions,
        ignore_index=True
    )

    curves_df = pd.concat(
        all_curve_results,
        ignore_index=True
    )

    assert len(results_df) == 12

    assert len(predictions_df) == (
        12 * len(X_val)
    )

    assert len(saved_artifacts) == 8

    assert np.isfinite(
        results_df[
            [
                "Brier_Score",
                "Log_Loss",
                "ECE",
                "ROC_AUC",
                "Average_Precision"
            ]
        ].to_numpy()
    ).all()


    # 16. Calculate Brier Skill Score
    results_df["Brier_Skill_Score"] = (
        1
        - results_df["Brier_Score"]
        / baseline_brier
    )

    results_df = results_df.sort_values(
        "Brier_Score",
        ascending=True
    )


    # 17. Save complete reports
    results_df.to_csv(
        metrics_dir /
        "probability_calibration_results.csv",
        index=False
    )

    predictions_df.to_csv(
        metrics_dir /
        "calibration_validation_predictions.csv",
        index=False
    )

    curves_df.to_csv(
        metrics_dir /
        "calibration_curve_data.csv",
        index=False
    )


    # 18. Compare original and calibrated results
    comparison_rows = []

    for model_name in results_df["Model"].unique():

        model_results = results_df.loc[
            results_df["Model"] == model_name
        ]

        original = model_results.loc[
            model_results["Calibration"]
            == "Uncalibrated"
        ].iloc[0]

        for _, row in model_results.iterrows():

            comparison_rows.append({
                "Model": model_name,

                "Calibration":
                    row["Calibration"],

                "Original_Brier":
                    original["Brier_Score"],

                "Current_Brier":
                    row["Brier_Score"],

                "Brier_Improvement":
                    original["Brier_Score"]
                    - row["Brier_Score"],

                "Original_Log_Loss":
                    original["Log_Loss"],

                "Current_Log_Loss":
                    row["Log_Loss"],

                "Log_Loss_Improvement":
                    original["Log_Loss"]
                    - row["Log_Loss"],

                "Original_ECE":
                    original["ECE"],

                "Current_ECE":
                    row["ECE"],

                "ECE_Improvement":
                    original["ECE"]
                    - row["ECE"],

                "ROC_AUC_Change":
                    row["ROC_AUC"]
                    - original["ROC_AUC"],

                "Average_Precision_Change":
                    row["Average_Precision"]
                    - original["Average_Precision"]
            })

    comparison_df = pd.DataFrame(
        comparison_rows
    )

    comparison_df.to_csv(
        metrics_dir /
        "calibration_improvement_comparison.csv",
        index=False
    )


    # 19. Identify best calibration per model
    best_per_model = (
        results_df
        .sort_values("Brier_Score")
        .groupby("Model", sort=False)
        .head(1)
        .reset_index(drop=True)
    )

    best_per_model.to_csv(
        metrics_dir /
        "best_calibration_per_model.csv",
        index=False
    )


    # 20. Save calibrated artifact registry
    registry_path = (
        ARTIFACTS_DIR /
        "calibration_registry.json"
    )

    with open(
        registry_path,
        "w"
    ) as file:

        json.dump(
            saved_artifacts,
            file,
            indent=4
        )

    with open(
        registry_path,
        "r"
    ) as file:

        loaded_registry = json.load(file)

    assert loaded_registry == saved_artifacts

    print("\nCalibration registry verification passed!")


    # 21. Generate comparison charts
    chart_configs = [
        (
            "Brier_Score",
            "Calibration - Brier Score Comparison",
            "39_calibration_brier_comparison.png"
        ),
        (
            "Log_Loss",
            "Calibration - Log Loss Comparison",
            "40_calibration_log_loss_comparison.png"
        ),
        (
            "ECE",
            "Calibration - ECE Comparison",
            "41_calibration_ece_comparison.png"
        ),
        (
            "ROC_AUC",
            "Calibration - ROC-AUC Comparison",
            "42_calibration_roc_auc_comparison.png"
        ),
        (
            "Average_Precision",
            "Calibration - Average Precision Comparison",
            "43_calibration_ap_comparison.png"
        ),
        (
            "Mean_Predicted_Probability",
            "Calibration - Mean Predicted Probability",
            "44_calibration_probability_comparison.png"
        )
    ]

    for metric, title, filename in chart_configs:

        pivot = results_df.pivot(
            index="Model",
            columns="Calibration",
            values=metric
        )

        pivot = pivot[
            [
                "Uncalibrated",
                "Sigmoid",
                "Isotonic"
            ]
        ]

        ax = pivot.plot(
            kind="bar",
            figsize=(12, 7),
            color=[
                "steelblue",
                "teal",
                "darkorange"
            ]
        )

        if metric == "Mean_Predicted_Probability":

            ax.axhline(
                y_val.mean(),
                linestyle="--",
                color="black",
                label="Actual Fraud Rate"
            )

        if metric == "Brier_Score":

            ax.axhline(
                baseline_brier,
                linestyle="--",
                color="black",
                label="Constant Baseline"
            )

        ax.set_title(title)
        ax.set_ylabel(metric.replace("_", " "))
        ax.set_ylim(bottom=0)
        ax.legend()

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


    # 22. Display final calibration leaderboard
    display_columns = [
        "Model",
        "Calibration",
        "Brier_Score",
        "Log_Loss",
        "ECE",
        "ROC_AUC",
        "Average_Precision",
        "Mean_Predicted_Probability",
        "Brier_Skill_Score"
    ]

    print("\n" + "=" * 70)
    print("PROBABILITY CALIBRATION LEADERBOARD")
    print("=" * 70)

    print(
        results_df[display_columns]
        .round(6)
        .to_string(index=False)
    )

    print("\nBest Calibration Per Model:")

    print(
        best_per_model[display_columns]
        .round(6)
        .to_string(index=False)
    )


    # 23. Display calibration improvements
    print("\nCalibration Improvement Comparison:")

    print(
        comparison_df.round(6)
        .to_string(index=False)
    )


    # 24. Display leading configuration
    best_result = results_df.iloc[0]

    print("\nLeading Calibration Configuration:")

    print("Model:", best_result["Model"])

    print(
        "Calibration:",
        best_result["Calibration"]
    )

    print(
        f"Brier Score: "
        f"{best_result['Brier_Score']:.6f}"
    )

    print(
        f"Log Loss: "
        f"{best_result['Log_Loss']:.6f}"
    )

    print(
        f"ECE: "
        f"{best_result['ECE']:.6f}"
    )

    print(
        f"Mean Predicted Probability: "
        f"{best_result['Mean_Predicted_Probability']:.4%}"
    )

    print(
        f"Actual Fraud Rate: "
        f"{y_val.mean():.4%}"
    )

    print(
        f"Constant Baseline Brier Score: "
        f"{baseline_brier:.6f}"
    )


    # 25. Completion message
    total_time = (
        time.perf_counter()
        - start_time
    )

    print("\n" + "=" * 70)

    print(
        "Probability calibration completed successfully!"
    )

    print("\nSupervised Models Evaluated: 4")
    print("Total Configurations: 12")
    print("Calibration Fold Training Runs: 40")
    print("Additional Full Training Fits: 8")
    print("Calibrated Pipelines Saved: 8")
    print("Generated CSV Reports: 6")
    print("Generated Calibration Charts: 14")

    print(
        f"\nTotal Execution Time: "
        f"{total_time:.4f} seconds"
    )

    print("\nCalibration Registry:")
    print(registry_path)

    print("\nReports saved at:")
    print(metrics_dir)

    print("\nCharts saved at:")
    print(figures_dir)

    print("\nCalibration fitted using training data only.")

    print("External validation used for assessment.")

    print("Original model pipelines remain unchanged.")

    print("Original optimized thresholds remain unchanged.")

    print("Isolation Forest retained as anomaly detection.")

    print("Test dataset remains untouched.")

    print("Final model selection is still pending.")


if __name__ == "__main__":
    main()
