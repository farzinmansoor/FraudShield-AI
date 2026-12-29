
import json
import time
import joblib
import numpy as np
import pandas as pd
import tensorflow as tf

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from sklearn.linear_model import LogisticRegression
from sklearn.isotonic import IsotonicRegression
from sklearn.calibration import calibration_curve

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


# 1. Configuration

EPSILON = 1e-7
N_BINS = 10


# 2. Convert sigmoid scores to logits

def score_to_logit(scores):

    scores = np.clip(
        np.asarray(scores, dtype=np.float64),
        EPSILON,
        1 - EPSILON
    )

    return np.log(
        scores / (1 - scores)
    ).reshape(-1, 1)


# 3. Expected Calibration Error

def calculate_ece(y_true, probabilities):

    boundaries = np.linspace(
        0, 1, N_BINS + 1
    )

    bin_ids = np.digitize(
        probabilities,
        boundaries[1:-1]
    )

    ece = 0.0

    for bin_number in range(N_BINS):

        mask = bin_ids == bin_number

        if not np.any(mask):
            continue

        observed_rate = np.mean(
            y_true[mask]
        )

        predicted_rate = np.mean(
            probabilities[mask]
        )

        ece += (
            np.mean(mask)
            * abs(observed_rate - predicted_rate)
        )

    return float(ece)


# 4. Apply saved calibration mapping

def apply_calibration(
    calibrator,
    scores,
    method
):

    if method == "sigmoid":

        probabilities = calibrator.predict_proba(
            score_to_logit(scores)
        )[:, 1]

    elif method == "isotonic":

        probabilities = calibrator.predict(
            scores
        )

    else:

        raise ValueError(
            f"Unknown calibration method: {method}"
        )

    return np.clip(
        probabilities,
        EPSILON,
        1 - EPSILON
    )


# 5. Calculate calibration metrics

def calculate_calibration_metrics(
    y_true,
    probabilities
):

    probabilities = np.asarray(
        probabilities,
        dtype=np.float64
    )

    assert np.isfinite(probabilities).all()

    assert (
        (probabilities >= 0)
        & (probabilities <= 1)
    ).all()

    clipped = np.clip(
        probabilities,
        EPSILON,
        1 - EPSILON
    )

    return {
        "Brier_Score": brier_score_loss(
            y_true,
            probabilities
        ),

        "Log_Loss": log_loss(
            y_true,
            clipped,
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

        "Average_Precision":
            average_precision_score(
                y_true,
                probabilities
            ),

        "Mean_Predicted_Probability":
            float(probabilities.mean()),

        "Observed_Fraud_Rate":
            float(y_true.mean())
    }


# 6. Main function

def main():

    start_time = time.perf_counter()

    print("\nFraudShield AI - ANN Probability Calibration")
    print("=" * 65)

    artifacts_dir = ARTIFACTS_DIR / "ann"

    calibration_dir = (
        artifacts_dir / "calibrated"
    )

    metrics_dir = (
        REPORTS_DIR / "metrics" / "ann"
    )

    figures_dir = (
        FIGURES_DIR / "ann" / "calibration"
    )

    for directory in [
        calibration_dir,
        metrics_dir,
        figures_dir
    ]:

        directory.mkdir(
            parents=True,
            exist_ok=True
        )


    # 7. Load existing ANN threshold registry

    with open(
        artifacts_dir /
        "ann_optimized_thresholds.json"
    ) as file:

        candidates = json.load(file)

    assert len(candidates) == 10

    print("\nANN Candidates:", len(candidates))


    # 8. Load training and validation datasets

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

    X_val = preprocessor.transform(
        val_df[input_features]
    ).astype(np.float32)

    y_train = train_df[
        TARGET_COLUMN
    ].to_numpy(dtype=int)

    y_val = val_df[
        TARGET_COLUMN
    ].to_numpy(dtype=int)

    assert len(y_train) == 7000
    assert len(y_val) == 1500

    assert X_val.shape == (1500, 17)

    assert np.isfinite(X_val).all()

    assert set(
        train_df["Transaction_ID"]
    ).isdisjoint(
        val_df["Transaction_ID"]
    )


    # 9. Load existing OOF predictions

    oof_df = pd.read_csv(
        metrics_dir /
        "ann_oof_predictions.csv"
    )

    assert len(oof_df) == 70000

    assert set(
        oof_df["Candidate_ID"]
    ) == set(candidates)

    assert (
        oof_df.groupby(
            "Candidate_ID"
        ).size() == 7000
    ).all()

    assert not oof_df.duplicated(
        subset=[
            "Candidate_ID",
            "Transaction_ID"
        ]
    ).any()

    assert np.isfinite(
        oof_df["OOF_Score"]
    ).all()

    assert oof_df["OOF_Score"].between(
        0, 1
    ).all()

    print("\nOOF Prediction Verification Passed!")

    print("Training Samples:", len(y_train))
    print("Validation Samples:", len(y_val))
    print("OOF Predictions:", len(oof_df))


    # 10. Constant probability reference

    baseline_probabilities = np.full(
        len(y_val),
        y_train.mean()
    )

    baseline_metrics = (
        calculate_calibration_metrics(
            y_val,
            baseline_probabilities
        )
    )

    print("\nConstant Probability Baseline:")

    print(
        f"Brier Score: "
        f"{baseline_metrics['Brier_Score']:.6f}"
    )

    print(
        f"Log Loss: "
        f"{baseline_metrics['Log_Loss']:.6f}"
    )

    print(
        f"ECE: "
        f"{baseline_metrics['ECE']:.6f}"
    )

    all_results = []
    prediction_reports = []
    reliability_reports = []

    registry = {}


    # 11. Calibrate each ANN candidate

    for number, (slug, entry) in enumerate(
        candidates.items(),
        start=1
    ):

        print("\n" + "=" * 65)

        print(
            f"Candidate {number}/"
            f"{len(candidates)}: "
            f"{entry['model_name']}"
        )

        candidate_oof = oof_df.loc[
            oof_df["Candidate_ID"] == slug
        ].set_index("Transaction_ID")

        assert set(
            candidate_oof.index
        ) == set(
            train_df["Transaction_ID"]
        )

        candidate_oof = candidate_oof.loc[
            train_df["Transaction_ID"]
        ]

        oof_scores = candidate_oof[
            "OOF_Score"
        ].to_numpy(dtype=np.float64)

        oof_labels = candidate_oof[
            "Actual_Class"
        ].to_numpy(dtype=int)

        assert np.array_equal(
            oof_labels,
            y_train
        )


        # 12. Load trained ANN

        model_path = (
            artifacts_dir / entry["artifact"]
        )

        model = tf.keras.models.load_model(
            model_path,
            compile=False
        )

        raw_scores = model.predict(
            X_val,
            verbose=0
        ).ravel().astype(np.float64)

        assert np.isfinite(raw_scores).all()

        assert (
            (raw_scores >= 0)
            & (raw_scores <= 1)
        ).all()


        # 13. Fit sigmoid calibration

        sigmoid_calibrator = LogisticRegression(
            max_iter=1000,
            random_state=RANDOM_STATE
        )

        sigmoid_calibrator.fit(
            score_to_logit(oof_scores),
            oof_labels
        )

        sigmoid_probabilities = (
            apply_calibration(
                sigmoid_calibrator,
                raw_scores,
                "sigmoid"
            )
        )


        # 14. Fit isotonic calibration

        isotonic_calibrator = IsotonicRegression(
            y_min=0,
            y_max=1,
            increasing=True,
            out_of_bounds="clip"
        )

        isotonic_calibrator.fit(
            oof_scores,
            oof_labels
        )

        isotonic_probabilities = (
            apply_calibration(
                isotonic_calibrator,
                raw_scores,
                "isotonic"
            )
        )


        # 15. Evaluate all calibration methods

        methods = {
            "Uncalibrated": raw_scores,
            "Sigmoid": sigmoid_probabilities,
            "Isotonic": isotonic_probabilities
        }

        plt.figure(figsize=(9, 7))

        plt.plot(
            [0, 1],
            [0, 1],
            linestyle="--",
            label="Perfect Calibration"
        )

        for method, probabilities in (
            methods.items()
        ):

            metrics = calculate_calibration_metrics(
                y_val,
                probabilities
            )

            all_results.append({
                "Candidate_ID": slug,
                "Model": entry["model_name"],
                "Calibration": method,
                **metrics
            })

            print(
                f"\n{method} Calibration:"
            )

            for metric, value in metrics.items():

                print(
                    f"{metric}: {value:.6f}"
                )

            observed, predicted = (
                calibration_curve(
                    y_val,
                    probabilities,
                    n_bins=N_BINS,
                    strategy="uniform"
                )
            )

            plt.plot(
                predicted,
                observed,
                marker="o",
                label=method
            )

            for predicted_rate, observed_rate in zip(
                predicted,
                observed
            ):

                reliability_reports.append({
                    "Candidate_ID": slug,
                    "Model": entry["model_name"],
                    "Calibration": method,

                    "Mean_Predicted_Probability":
                        predicted_rate,

                    "Observed_Fraud_Rate":
                        observed_rate
                })

        plt.title(
            entry["model_name"]
            + " - Reliability Diagram"
        )

        plt.xlabel(
            "Mean Predicted Probability"
        )

        plt.ylabel(
            "Observed Fraud Rate"
        )

        plt.legend()
        plt.grid(alpha=0.3)
        plt.tight_layout()

        plt.savefig(
            figures_dir /
            f"{slug}_reliability.png",
            dpi=300,
            bbox_inches="tight"
        )

        plt.close()


        # 16. Save validation predictions

        prediction_reports.append(
            pd.DataFrame({
                "Candidate_ID": slug,

                "Transaction_ID":
                    val_df["Transaction_ID"],

                "Actual_Class": y_val,

                "Raw_Score": raw_scores,

                "Sigmoid_Probability":
                    sigmoid_probabilities,

                "Isotonic_Probability":
                    isotonic_probabilities
            })
        )


        # 17. Save calibration mappings

        calibrators = {
            "sigmoid": sigmoid_calibrator,
            "isotonic": isotonic_calibrator
        }

        for method, calibrator in (
            calibrators.items()
        ):

            calibration_path = (
                calibration_dir /
                f"{slug}_{method}.joblib"
            )

            joblib.dump(
                calibrator,
                calibration_path
            )

            loaded_calibrator = joblib.load(
                calibration_path
            )

            loaded_probabilities = (
                apply_calibration(
                    loaded_calibrator,
                    raw_scores,
                    method
                )
            )

            expected = (
                sigmoid_probabilities
                if method == "sigmoid"
                else isotonic_probabilities
            )

            assert np.allclose(
                loaded_probabilities,
                expected
            )

            registry_key = (
                f"{slug}_{method}"
            )

            registry[registry_key] = {
                "candidate_id": slug,

                "model_name":
                    entry["model_name"],

                "ann_artifact":
                    entry["artifact"],

                "calibrator_artifact":
                    f"calibrated/"
                    f"{slug}_{method}.joblib",

                "calibration_method":
                    method,

                "preprocessor":
                    entry["preprocessor"],

                "feature_names":
                    entry["feature_names"],

                "score_type":
                    "calibrated_probability",

                "calibration_source":
                    "Training OOF predictions",

                "calibration_samples": 7000,

                "epsilon": EPSILON,

                "threshold": None,

                "threshold_status":
                    "Pending calibrated threshold selection"
            }

            print(
                "\nSaved and verified:",
                calibration_path
            )

        del model


    # 18. Save comparison results

    results_df = pd.DataFrame(
        all_results
    ).sort_values(
        ["Brier_Score", "Log_Loss"],
        ascending=True
    ).reset_index(drop=True)

    results_df.insert(
        0,
        "Rank",
        np.arange(1, len(results_df) + 1)
    )

    assert len(results_df) == 30

    assert (
        results_df.groupby(
            "Candidate_ID"
        ).size() == 3
    ).all()

    results_df.to_csv(
        metrics_dir /
        "ann_calibration_comparison.csv",
        index=False
    )

    predictions_df = pd.concat(
        prediction_reports,
        ignore_index=True
    )

    assert len(predictions_df) == 15000

    predictions_df.to_csv(
        metrics_dir /
        "ann_calibrated_validation_predictions.csv",
        index=False
    )

    pd.DataFrame(
        reliability_reports
    ).to_csv(
        metrics_dir /
        "ann_reliability_diagram_data.csv",
        index=False
    )

    pd.DataFrame([{
        "Model": "Constant Probability Baseline",
        **baseline_metrics
    }]).to_csv(
        metrics_dir /
        "ann_calibration_baseline.csv",
        index=False
    )


    # 19. Calculate calibration improvement

    impact_rows = []

    for slug in candidates:

        rows = results_df.loc[
            results_df["Candidate_ID"] == slug
        ]

        raw = rows.loc[
            rows["Calibration"] == "Uncalibrated"
        ].iloc[0]

        for method in ["Sigmoid", "Isotonic"]:

            calibrated = rows.loc[
                rows["Calibration"] == method
            ].iloc[0]

            for metric in [
                "Brier_Score",
                "Log_Loss",
                "ECE",
                "ROC_AUC",
                "Average_Precision"
            ]:

                impact_rows.append({
                    "Candidate_ID": slug,
                    "Model": raw["Model"],
                    "Calibration": method,
                    "Uncalibrated": raw[metric],
                    "Calibrated": calibrated[metric],

                    "Difference":
                        calibrated[metric]
                        - raw[metric]
                })

    impact_df = pd.DataFrame(
        impact_rows
    )

    impact_df.to_csv(
        metrics_dir /
        "ann_calibration_impact.csv",
        index=False
    )


    # 20. Save calibrated model shortlist

    calibrated_df = results_df.loc[
        results_df["Calibration"]
        != "Uncalibrated"
    ].copy()

    shortlist_df = calibrated_df.drop_duplicates(
        subset=["Candidate_ID"]
    )

    shortlist_df.to_csv(
        metrics_dir /
        "ann_calibration_shortlist.csv",
        index=False
    )


    # 21. Save calibration registry

    registry_path = (
        artifacts_dir /
        "ann_calibration_registry.json"
    )

    with open(registry_path, "w") as file:

        json.dump(
            registry,
            file,
            indent=4
        )

    with open(registry_path) as file:

        saved_registry = json.load(file)

    assert len(saved_registry) == 20

    for entry in saved_registry.values():

        assert (
            artifacts_dir /
            entry["ann_artifact"]
        ).exists()

        assert (
            artifacts_dir /
            entry["calibrator_artifact"]
        ).exists()

    print("\nCalibration Registry Verification Passed!")


    # 22. Generate comparison charts

    for metric in [
        "Brier_Score",
        "Log_Loss",
        "ECE",
        "ROC_AUC",
        "Average_Precision"
    ]:

        results_df.pivot(
            index="Model",
            columns="Calibration",
            values=metric
        ).plot(
            kind="barh",
            figsize=(13, 8)
        )

        plt.title(
            "ANN Calibration Comparison - "
            + metric
        )

        plt.xlabel(metric)
        plt.ylabel("ANN Model")
        plt.grid(axis="x", alpha=0.3)
        plt.tight_layout()

        plt.savefig(
            figures_dir /
            f"comparison_{metric.lower()}.png",
            dpi=300,
            bbox_inches="tight"
        )

        plt.close()


    # 23. Display final results

    print("\n" + "=" * 65)

    print("ANN PROBABILITY CALIBRATION COMPARISON")

    print("=" * 65)

    print(
        results_df[[
            "Rank",
            "Model",
            "Calibration",
            "Brier_Score",
            "Log_Loss",
            "ECE",
            "ROC_AUC",
            "Average_Precision",
            "Mean_Predicted_Probability"
        ]].round(6).to_string(index=False)
    )

    best_brier = calibrated_df.loc[
        calibrated_df["Brier_Score"].idxmin()
    ]

    best_log_loss = calibrated_df.loc[
        calibrated_df["Log_Loss"].idxmin()
    ]

    best_ece = calibrated_df.loc[
        calibrated_df["ECE"].idxmin()
    ]

    print("\nBest Calibrated ANN by Brier Score:")

    print("Model:", best_brier["Model"])
    print("Method:", best_brier["Calibration"])

    print(
        f"Brier Score: "
        f"{best_brier['Brier_Score']:.6f}"
    )

    print("\nBest Calibrated ANN by Log Loss:")

    print("Model:", best_log_loss["Model"])
    print("Method:", best_log_loss["Calibration"])

    print(
        f"Log Loss: "
        f"{best_log_loss['Log_Loss']:.6f}"
    )

    print("\nBest Calibrated ANN by ECE:")

    print("Model:", best_ece["Model"])
    print("Method:", best_ece["Calibration"])

    print(
        f"ECE: "
        f"{best_ece['ECE']:.6f}"
    )


    # 24. Final execution summary

    elapsed = time.perf_counter() - start_time

    print("\n" + "=" * 65)

    print(
        "ANN probability calibration "
        "completed successfully!"
    )

    print("\nANN Candidates:", len(candidates))

    print("OOF Predictions Reused:", len(oof_df))

    print("ANN Retraining Runs: 0")

    print("Calibration Mappings Saved: 20")

    print("Calibration Configurations Evaluated: 30")

    print("Calibration Registry Saved: 1")

    print("ANN CSV Reports Generated: 6")

    print("Calibration Charts Generated: 15")

    print(
        f"\nTotal Execution Time: "
        f"{elapsed:.4f} seconds"
    )

    print("\nCalibrators saved at:")
    print(calibration_dir)

    print("\nReports saved at:")
    print(metrics_dir)

    print("\nCharts saved at:")
    print(figures_dir)

    print("\nAll calibration verification checks passed.")

    print("Calibration fitted using training OOF scores.")

    print("External validation used for evaluation only.")

    print("Existing ANN models remain unchanged.")

    print("Test dataset remains untouched.")

    print("Calibrated threshold selection remains pending.")

    print("\nReady for final ANN comparison!")


if __name__ == "__main__":
    main()
