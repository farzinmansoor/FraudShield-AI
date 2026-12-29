
import json
import time
import joblib
import numpy as np
import pandas as pd

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from sklearn.base import clone
from sklearn.model_selection import StratifiedKFold

from src.config import (
    PROCESSED_DATA_DIR,
    ARTIFACTS_DIR,
    REPORTS_DIR,
    FIGURES_DIR,
    TARGET_COLUMN,
    RANDOM_STATE
)

from src.utils.evaluation import evaluate_model

from src.models.ann.calibrate_ann import (
    score_to_logit,
    apply_calibration
)

from src.models.ann.optimize_ann_thresholds import (
    select_thresholds
)


# 1. Configuration

N_SPLITS = 5
DEFAULT_THRESHOLD = 0.5
RECALL_TARGET = 0.70


# 2. Generate cross-fitted calibrated probabilities

def cross_fit_calibration(
    calibrator,
    scores,
    labels,
    method
):

    cv = StratifiedKFold(
        n_splits=N_SPLITS,
        shuffle=True,
        random_state=RANDOM_STATE
    )

    probabilities = np.full(
        len(labels),
        np.nan,
        dtype=np.float64
    )

    assignment_count = np.zeros(
        len(labels),
        dtype=int
    )

    for fit_index, holdout_index in cv.split(
        scores.reshape(-1, 1),
        labels
    ):

        fold_calibrator = clone(calibrator)

        fit_scores = scores[fit_index]

        holdout_scores = scores[holdout_index]

        if method == "sigmoid":

            fold_calibrator.fit(
                score_to_logit(fit_scores),
                labels[fit_index]
            )

        elif method == "isotonic":

            fold_calibrator.fit(
                fit_scores,
                labels[fit_index]
            )

        else:

            raise ValueError(
                f"Unknown method: {method}"
            )

        probabilities[holdout_index] = (
            apply_calibration(
                fold_calibrator,
                holdout_scores,
                method
            )
        )

        assignment_count[holdout_index] += 1

    assert np.all(assignment_count == 1)

    assert np.isfinite(probabilities).all()

    assert (
        (probabilities >= 0)
        & (probabilities <= 1)
    ).all()

    return probabilities


# 3. Main function

def main():

    start_time = time.perf_counter()

    print("\nFraudShield AI - Final ANN Comparison")
    print("=" * 65)

    artifacts_dir = ARTIFACTS_DIR / "ann"

    metrics_dir = (
        REPORTS_DIR / "metrics" / "ann"
    )

    figures_dir = (
        FIGURES_DIR / "ann" / "comparison"
    )

    figures_dir.mkdir(
        parents=True,
        exist_ok=True
    )


    # 4. Load calibration registry

    with open(
        artifacts_dir /
        "ann_calibration_registry.json"
    ) as file:

        calibration_registry = json.load(file)

    assert len(calibration_registry) == 20

    print(
        "\nCalibrated ANN Candidates:",
        len(calibration_registry)
    )


    # 5. Load training and validation labels

    train_df = pd.read_csv(
        PROCESSED_DATA_DIR / "train.csv"
    )

    val_df = pd.read_csv(
        PROCESSED_DATA_DIR / "validation.csv"
    )

    y_train = train_df[
        TARGET_COLUMN
    ].to_numpy(dtype=int)

    y_val = val_df[
        TARGET_COLUMN
    ].to_numpy(dtype=int)

    assert len(y_train) == 7000
    assert len(y_val) == 1500

    assert set(
        train_df["Transaction_ID"]
    ).isdisjoint(
        val_df["Transaction_ID"]
    )


    # 6. Load existing prediction reports

    oof_df = pd.read_csv(
        metrics_dir /
        "ann_oof_predictions.csv"
    )

    validation_predictions = pd.read_csv(
        metrics_dir /
        "ann_calibrated_validation_predictions.csv"
    )

    calibration_results = pd.read_csv(
        metrics_dir /
        "ann_calibration_comparison.csv"
    )

    assert len(oof_df) == 70000

    assert len(validation_predictions) == 15000

    assert not oof_df.duplicated(
        ["Candidate_ID", "Transaction_ID"]
    ).any()

    assert not validation_predictions.duplicated(
        ["Candidate_ID", "Transaction_ID"]
    ).any()

    print("\nPrediction reports verified!")

    all_results = []
    threshold_rows = []
    cross_fitted_reports = []

    final_registry = {}


    # 7. Optimize calibrated thresholds

    for number, (key, entry) in enumerate(
        calibration_registry.items(),
        start=1
    ):

        candidate_id = entry["candidate_id"]

        method = entry["calibration_method"]

        model_name = entry["model_name"]

        print("\n" + "=" * 65)

        print(
            f"Candidate {number}/20: "
            f"{model_name} - {method}"
        )


        # 8. Align training OOF predictions

        candidate_oof = oof_df.loc[
            oof_df["Candidate_ID"] == candidate_id
        ].set_index("Transaction_ID")

        candidate_oof = candidate_oof.loc[
            train_df["Transaction_ID"]
        ]

        scores = candidate_oof[
            "OOF_Score"
        ].to_numpy(dtype=np.float64)

        labels = candidate_oof[
            "Actual_Class"
        ].to_numpy(dtype=int)

        assert np.array_equal(
            labels,
            y_train
        )

        assert np.isfinite(scores).all()


        # 9. Load existing calibrator

        calibrator_path = (
            artifacts_dir /
            entry["calibrator_artifact"]
        )

        assert calibrator_path.exists()

        calibrator = joblib.load(
            calibrator_path
        )


        # 10. Cross-fit calibration mappings

        calibrated_oof = cross_fit_calibration(
            calibrator=calibrator,
            scores=scores,
            labels=labels,
            method=method
        )

        cross_fitted_reports.append(
            pd.DataFrame({
                "Registry_Key": key,
                "Candidate_ID": candidate_id,
                "Transaction_ID":
                    train_df["Transaction_ID"],
                "Actual_Class": labels,
                "Calibrated_OOF_Probability":
                    calibrated_oof
            })
        )


        # 11. Select classification thresholds

        best_f1, best_recall, _ = (
            select_thresholds(
                labels,
                calibrated_oof
            )
        )

        optimized_threshold = float(
            best_f1["Threshold"]
        )

        recall_threshold = float(
            best_recall["Threshold"]
        )

        print(
            "F1 Optimized Threshold:",
            round(optimized_threshold, 6)
        )

        print(
            "Recall Oriented Threshold:",
            round(recall_threshold, 6)
        )

        print(
            "OOF Best F1:",
            round(float(best_f1["F1_Score"]), 4)
        )


        # 12. Load external validation probabilities

        candidate_val = validation_predictions.loc[
            validation_predictions["Candidate_ID"]
            == candidate_id
        ].set_index("Transaction_ID")

        candidate_val = candidate_val.loc[
            val_df["Transaction_ID"]
        ]

        assert np.array_equal(
            candidate_val["Actual_Class"].to_numpy(),
            y_val
        )

        probability_column = (
            "Sigmoid_Probability"
            if method == "sigmoid"
            else "Isotonic_Probability"
        )

        probabilities = candidate_val[
            probability_column
        ].to_numpy(dtype=np.float64)

        assert np.isfinite(probabilities).all()

        # Verify saved calibration mapping

        recalculated = apply_calibration(
            calibrator,
            candidate_val["Raw_Score"].to_numpy(),
            method
        )

        assert np.allclose(
            probabilities,
            recalculated,
            atol=1e-7
        )


        # 13. Retrieve probability metrics

        calibration_row = calibration_results.loc[
            (
                calibration_results["Candidate_ID"]
                == candidate_id
            )
            &
            (
                calibration_results["Calibration"]
                == method.capitalize()
            )
        ].iloc[0]


        # 14. Evaluate threshold strategies

        strategies = {
            "Default": DEFAULT_THRESHOLD,
            "F1 Optimized": optimized_threshold,
            "Recall Oriented": recall_threshold
        }

        for strategy, threshold in strategies.items():

            predictions = (
                probabilities >= threshold
            ).astype(int)

            name = (
                f"{model_name} - "
                f"{method.capitalize()} - "
                f"{strategy}"
            )

            results = evaluate_model(
                model_name=name,
                y_true=y_val,
                y_pred=predictions,
                y_score=probabilities,
                dataset_name="validation"
            )

            row = dict(results)

            row.update({
                "Registry_Key": key,
                "Candidate_ID": candidate_id,
                "Base_Model": model_name,
                "Calibration": method,
                "Strategy": strategy,
                "Threshold": threshold,
                "Brier_Score":
                    calibration_row["Brier_Score"],
                "Log_Loss":
                    calibration_row["Log_Loss"],
                "ECE":
                    calibration_row["ECE"],
                "ANN_Artifact":
                    entry["ann_artifact"],
                "Calibrator_Artifact":
                    entry["calibrator_artifact"],
                "Score_Type":
                    "calibrated_probability"
            })

            all_results.append(row)


        # 15. Store calibrated threshold details

        threshold_rows.append({
            "Registry_Key": key,
            "Model": model_name,
            "Calibration": method,
            "Default_Threshold":
                DEFAULT_THRESHOLD,
            "Optimized_Threshold":
                optimized_threshold,
            "Recall_Threshold":
                recall_threshold,
            "OOF_Best_F1":
                float(best_f1["F1_Score"]),
            "OOF_Optimized_Precision":
                float(best_f1["Precision"]),
            "OOF_Optimized_Recall":
                float(best_f1["Recall"]),
            "OOF_Recall_Target_Precision":
                float(best_recall["Precision"]),
            "OOF_Recall_Target_Recall":
                float(best_recall["Recall"])
        })

        final_registry[key] = {
            **entry,
            "threshold": optimized_threshold,
            "default_threshold":
                DEFAULT_THRESHOLD,
            "optimized_threshold":
                optimized_threshold,
            "recall_threshold":
                recall_threshold,
            "oof_best_f1":
                float(best_f1["F1_Score"]),
            "oof_recall_target":
                RECALL_TARGET,
            "threshold_status":
                "Optimized using cross-fitted calibration",
            "prediction_rule":
                "probability >= threshold"
        }


    # 16. Save calibrated threshold comparison

    results_df = pd.DataFrame(
        all_results
    ).sort_values(
        ["F1_Score", "Average_Precision"],
        ascending=False
    ).reset_index(drop=True)

    results_df.insert(
        0,
        "Rank",
        np.arange(1, len(results_df) + 1)
    )

    assert len(results_df) == 60

    assert (
        results_df.groupby(
            "Registry_Key"
        ).size() == 3
    ).all()

    assert (
        results_df["True_Positives"]
        + results_df["False_Negatives"]
        == 117
    ).all()

    assert (
        results_df["True_Negatives"]
        + results_df["False_Positives"]
        == 1383
    ).all()

    results_df.to_csv(
        metrics_dir /
        "ann_calibrated_threshold_comparison.csv",
        index=False
    )

    pd.DataFrame(
        threshold_rows
    ).to_csv(
        metrics_dir /
        "ann_calibrated_thresholds.csv",
        index=False
    )

    cross_fitted_df = pd.concat(
        cross_fitted_reports,
        ignore_index=True
    )

    assert len(cross_fitted_df) == 140000

    cross_fitted_df.to_csv(
        metrics_dir /
        "ann_cross_fitted_calibration_predictions.csv",
        index=False
    )


    # 17. Save calibrated threshold registry

    registry_path = (
        artifacts_dir /
        "ann_calibrated_thresholds.json"
    )

    with open(registry_path, "w") as file:

        json.dump(
            final_registry,
            file,
            indent=4
        )

    assert len(final_registry) == 20

    for entry in final_registry.values():

        assert (
            artifacts_dir /
            entry["ann_artifact"]
        ).exists()

        assert (
            artifacts_dir /
            entry["calibrator_artifact"]
        ).exists()

        assert (
            ARTIFACTS_DIR /
            entry["preprocessor"]
        ).exists()

        for threshold_key in [
            "default_threshold",
            "optimized_threshold",
            "recall_threshold"
        ]:

            assert 0 <= entry[threshold_key] <= 1

    print("\nCalibrated threshold registry verified!")


    # 18. Compare all ANN development stages

    baseline_df = pd.read_csv(
        REPORTS_DIR / "metrics" /
        "baseline_ann_validation_metrics.csv"
    )

    weighted_df = pd.read_csv(
        REPORTS_DIR / "metrics" /
        "weighted_ann_validation_metrics.csv"
    )

    architecture_df = pd.read_csv(
        metrics_dir /
        "ann_architecture_comparison.csv"
    )

    tuned_df = pd.read_csv(
        metrics_dir /
        "ann_tuned_model_comparison.csv"
    )

    regularized_df = pd.read_csv(
        metrics_dir /
        "ann_regularization_comparison.csv"
    )

    threshold_df = pd.read_csv(
        metrics_dir /
        "ann_threshold_comparison.csv"
    )

    stages = {
        "Baseline ANN": baseline_df,
        "Class Weighting": weighted_df,
        "Architecture Experiment": architecture_df,
        "Hyperparameter Optimization": tuned_df,
        "Regularization": regularized_df,
        "Threshold Optimization": threshold_df,
        "Probability Calibration": results_df
    }

    stage_rows = []
    combined_frames = []

    for stage, frame in stages.items():

        frame = frame.copy()

        frame = frame.drop(
            columns=["Rank"],
            errors="ignore"
        )

        frame["Development_Stage"] = stage

        combined_frames.append(frame)

        best = frame.sort_values(
            ["F1_Score", "Average_Precision"],
            ascending=False
        ).iloc[0]

        stage_rows.append({
            "Development_Stage": stage,
            "Model": best["Model"],
            "Accuracy": best["Accuracy"],
            "Precision": best["Precision"],
            "Recall": best["Recall"],
            "F1_Score": best["F1_Score"],
            "ROC_AUC": best["ROC_AUC"],
            "Average_Precision":
                best["Average_Precision"]
        })

    stage_df = pd.DataFrame(stage_rows)

    stage_df.to_csv(
        metrics_dir /
        "ann_development_progression.csv",
        index=False
    )

    complete_df = pd.concat(
        combined_frames,
        ignore_index=True,
        sort=False
    )

    complete_df = complete_df.sort_values(
        ["F1_Score", "Average_Precision"],
        ascending=False
    ).reset_index(drop=True)

    complete_df.insert(
        0,
        "Rank",
        np.arange(1, len(complete_df) + 1)
    )

    complete_df.to_csv(
        metrics_dir /
        "complete_ann_model_comparison.csv",
        index=False
    )


    # 19. Identify best ANN candidates

    best_calibrated_f1 = results_df.iloc[0]

    best_recall = results_df.sort_values(
        ["Recall", "Precision"],
        ascending=False
    ).iloc[0]

    best_roc_auc = results_df.sort_values(
        ["ROC_AUC", "F1_Score"],
        ascending=False
    ).iloc[0]

    best_ap = results_df.sort_values(
        ["Average_Precision", "F1_Score"],
        ascending=False
    ).iloc[0]

    best_probability = results_df.sort_values(
        ["Brier_Score", "Log_Loss", "F1_Score"],
        ascending=[True, True, False]
    ).iloc[0]

    best_log_loss = results_df.sort_values(
        ["Log_Loss", "F1_Score"],
        ascending=[True, False]
    ).iloc[0]


    # 20. Build candidate selection metadata

    def candidate_metadata(row):

        return {
            "registry_key":
                row["Registry_Key"],
            "model_name":
                row["Base_Model"],
            "calibration":
                row["Calibration"],
            "strategy":
                row["Strategy"],
            "threshold":
                float(row["Threshold"]),
            "validation_accuracy":
                float(row["Accuracy"]),
            "validation_precision":
                float(row["Precision"]),
            "validation_recall":
                float(row["Recall"]),
            "validation_f1":
                float(row["F1_Score"]),
            "validation_roc_auc":
                float(row["ROC_AUC"]),
            "validation_average_precision":
                float(row["Average_Precision"]),
            "validation_brier_score":
                float(row["Brier_Score"]),
            "validation_log_loss":
                float(row["Log_Loss"]),
            "ann_artifact":
                row["ANN_Artifact"],
            "calibrator_artifact":
                row["Calibrator_Artifact"],
            "preprocessor":
                "preprocessor.joblib",
            "score_type":
                "calibrated_probability"
        }

    candidates = {
        "best_calibrated_f1":
            candidate_metadata(best_calibrated_f1),

        "best_recall":
            candidate_metadata(best_recall),

        "best_roc_auc":
            candidate_metadata(best_roc_auc),

        "best_average_precision":
            candidate_metadata(best_ap),

        "best_probability_calibration":
            candidate_metadata(best_probability),

        "best_log_loss":
            candidate_metadata(best_log_loss),

        "best_overall_ann_validation": {
            "model":
                str(complete_df.iloc[0]["Model"]),
            "development_stage":
                str(
                    complete_df.iloc[0][
                        "Development_Stage"
                    ]
                ),
            "validation_f1":
                float(
                    complete_df.iloc[0]["F1_Score"]
                )
        },

        "selection_status":
            "Provisional candidates - final selection pending",

        "test_evaluation":
            "Not performed"
    }

    with open(
        artifacts_dir /
        "final_ann_candidates.json",
        "w"
    ) as file:

        json.dump(
            candidates,
            file,
            indent=4
        )


    # 21. Save candidate shortlist

    shortlist_df = results_df.drop_duplicates(
        subset=["Registry_Key"]
    )

    shortlist_df.to_csv(
        metrics_dir /
        "final_ann_shortlist.csv",
        index=False
    )

    leaderboard_rows = []

    for metric, row in [
        ("F1_Score", best_calibrated_f1),
        ("Recall", best_recall),
        ("ROC_AUC", best_roc_auc),
        ("Average_Precision", best_ap),
        ("Brier_Score", best_probability),
        ("Log_Loss", best_log_loss)
    ]:

        leaderboard_rows.append({
            "Metric": metric,
            "Model": row["Base_Model"],
            "Calibration": row["Calibration"],
            "Strategy": row["Strategy"],
            "Threshold": row["Threshold"],
            "Value": row[metric]
        })

    leaderboard_df = pd.DataFrame(
        leaderboard_rows
    )

    leaderboard_df.to_csv(
        metrics_dir /
        "final_ann_leaderboards.csv",
        index=False
    )


    # 22. Chart helper

    def save_chart(filename):

        plt.tight_layout()

        plt.savefig(
            figures_dir / filename,
            dpi=300,
            bbox_inches="tight"
        )

        plt.close()


    # 23. ANN development progression

    plt.figure(figsize=(12, 6))

    plt.plot(
        stage_df["Development_Stage"],
        stage_df["F1_Score"],
        marker="o",
        linewidth=2
    )

    for index, value in enumerate(
        stage_df["F1_Score"]
    ):

        plt.annotate(
            f"{value:.4f}",
            (index, value),
            xytext=(0, 8),
            textcoords="offset points",
            ha="center"
        )

    plt.title("FraudShield AI - ANN Development Progression")

    plt.ylabel("Best Validation F1-Score")

    plt.xticks(rotation=25, ha="right")

    plt.grid(alpha=0.3)

    save_chart(
        "01_ann_development_progression.png"
    )


    # 24. Compare top calibrated candidates

    top_models = shortlist_df.head(10).copy()

    top_models["Label"] = (
        top_models["Base_Model"]
        + " - "
        + top_models["Calibration"]
    )

    top_models.set_index("Label")[[
        "Precision",
        "Recall",
        "F1_Score"
    ]].plot(
        kind="barh",
        figsize=(13, 8)
    )

    plt.title("Top Calibrated ANN Candidates")

    plt.xlabel("Validation Score")

    plt.grid(axis="x", alpha=0.3)

    save_chart(
        "02_top_calibrated_ann_models.png"
    )


    # 25. Threshold strategy comparison

    for metric, filename in [
        ("F1_Score", "03_calibrated_threshold_f1.png"),
        ("Recall", "04_calibrated_threshold_recall.png"),
        ("Precision", "05_calibrated_threshold_precision.png")
    ]:

        results_df.pivot(
            index="Registry_Key",
            columns="Strategy",
            values=metric
        ).plot(
            kind="barh",
            figsize=(14, 12)
        )

        plt.title(
            "Calibrated ANN Thresholds - " + metric
        )

        plt.xlabel(metric)

        plt.grid(axis="x", alpha=0.3)

        save_chart(filename)


    # 26. Probability quality comparison

    probability_df = shortlist_df.sort_values(
        "Brier_Score"
    ).head(10)

    probability_df.set_index(
        "Registry_Key"
    )["Brier_Score"].plot(
        kind="barh",
        figsize=(12, 7)
    )

    plt.axvline(
        float(y_train.mean() * (1 - y_train.mean())),
        linestyle="--",
        label="Constant Probability Baseline"
    )

    plt.title("Top ANN Probability Calibration Candidates")

    plt.xlabel("Brier Score - Lower is Better")

    plt.legend()

    plt.grid(axis="x", alpha=0.3)

    save_chart(
        "06_ann_probability_quality.png"
    )


    # 27. Compare leading ANN with traditional ML

    comparison_df = pd.DataFrame([
        {
            "Model": "Best Traditional ML F1",
            "F1_Score": 0.29577464788732394
        },
        {
            "Model": "Best Uncalibrated ANN",
            "F1_Score":
                float(threshold_df["F1_Score"].max())
        },
        {
            "Model": "Best Calibrated ANN",
            "F1_Score":
                float(best_calibrated_f1["F1_Score"])
        }
    ])

    comparison_df.to_csv(
        metrics_dir /
        "ann_vs_traditional_ml_preview.csv",
        index=False
    )

    comparison_df.set_index(
        "Model"
    )["F1_Score"].plot(
        kind="bar",
        figsize=(10, 6)
    )

    plt.title("ANN vs Traditional ML - Validation F1")

    plt.ylabel("F1-Score")

    plt.xticks(rotation=15)

    plt.grid(axis="y", alpha=0.3)

    save_chart(
        "07_ann_vs_traditional_ml.png"
    )


    # 28. Display final ANN results

    print("\n" + "=" * 65)

    print("FINAL ANN DEVELOPMENT PROGRESSION")

    print("=" * 65)

    print(
        stage_df[[
            "Development_Stage",
            "F1_Score",
            "ROC_AUC",
            "Average_Precision"
        ]].round(4).to_string(index=False)
    )

    print("\nTOP 10 CALIBRATED ANN CANDIDATES:")

    print(
        results_df.head(10)[[
            "Rank",
            "Base_Model",
            "Calibration",
            "Strategy",
            "Threshold",
            "Precision",
            "Recall",
            "F1_Score",
            "ROC_AUC",
            "Average_Precision",
            "Brier_Score"
        ]].round(6).to_string(index=False)
    )

    print("\nFINAL ANN LEADERBOARDS:")

    print(
        leaderboard_df.round(6)
        .to_string(index=False)
    )

    print("\nANN vs Traditional ML:")

    print(
        comparison_df.round(6)
        .to_string(index=False)
    )

    baseline_f1 = float(
        baseline_df.iloc[0]["F1_Score"]
    )

    best_overall_f1 = float(
        complete_df.iloc[0]["F1_Score"]
    )

    improvement = (
        (best_overall_f1 - baseline_f1)
        / baseline_f1
        * 100
    )

    print("\nOverall ANN Improvement:")

    print(
        "Baseline F1:",
        round(baseline_f1, 6)
    )

    print(
        "Best Overall ANN F1:",
        round(best_overall_f1, 6)
    )

    print(
        f"Relative F1 Improvement: "
        f"{improvement:.2f}%"
    )


    # 29. Final verification

    with open(
        artifacts_dir /
        "final_ann_candidates.json"
    ) as file:

        saved_candidates = json.load(file)

    for key in [
        "best_calibrated_f1",
        "best_recall",
        "best_roc_auc",
        "best_average_precision",
        "best_probability_calibration",
        "best_log_loss"
    ]:

        entry = saved_candidates[key]

        assert (
            artifacts_dir /
            entry["ann_artifact"]
        ).exists()

        assert (
            artifacts_dir /
            entry["calibrator_artifact"]
        ).exists()

        assert 0 <= entry["threshold"] <= 1


    # 30. Execution summary

    elapsed = time.perf_counter() - start_time

    print("\n" + "=" * 65)

    print("FINAL ANN COMPARISON COMPLETED SUCCESSFULLY!")

    print("\nCalibrated ANN Candidates: 20")

    print("Calibration CV Fits: 100")

    print(
        "Cross-Fitted Probabilities:",
        len(cross_fitted_df)
    )

    print(
        "New Threshold Evaluations:",
        len(results_df)
    )

    print(
        "Total ANN Evaluation Rows:",
        len(complete_df)
    )

    print("ANN Retraining Runs: 0")

    print("Final Candidate Registries Saved: 2")

    print("ANN Summary CSV Reports Generated: 8")

    print("ANN Comparison Charts Generated: 7")

    print(
        f"\nTotal Execution Time: "
        f"{elapsed:.4f} seconds"
    )

    print("\nAll candidate verification checks passed.")

    print("Existing ANN models remain unchanged.")

    print("Calibrated thresholds successfully optimized.")

    print("External validation used for evaluation only.")

    print("Test dataset remains untouched.")

    print("Final project model selection remains pending.")

    print("\nDAY 6 - ANN DEVELOPMENT COMPLETED!")

    print("\nReady for Day 7 - Final Model Selection and Testing!")


if __name__ == "__main__":
    main()
