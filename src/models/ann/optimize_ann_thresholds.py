
import json
import time
import joblib
import numpy as np
import pandas as pd
import tensorflow as tf

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from sklearn.base import clone
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import precision_recall_curve

from src.config import (
    PROCESSED_DATA_DIR,
    ARTIFACTS_DIR,
    REPORTS_DIR,
    FIGURES_DIR,
    TARGET_COLUMN,
    RANDOM_STATE
)

from src.utils.evaluation import evaluate_model

from src.models.ann.tune_ann import (
    calculate_class_weights,
    build_model as build_tuned_model
)

from src.models.ann.regularize_ann import (
    build_model as build_regularized_model
)


# 1. Experiment configuration

N_SPLITS = 5
RECALL_TARGET = 0.70
DEFAULT_THRESHOLD = 0.5


# 2. Select thresholds from OOF predictions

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

    threshold_df = pd.DataFrame({
        "Threshold": thresholds,
        "Precision": precision,
        "Recall": recall,
        "F1_Score": f1
    })

    best_f1 = threshold_df.sort_values(
        ["F1_Score", "Precision", "Threshold"],
        ascending=False
    ).iloc[0]

    recall_candidates = threshold_df.loc[
        threshold_df["Recall"] >= RECALL_TARGET
    ]

    best_recall = recall_candidates.sort_values(
        ["Precision", "F1_Score", "Threshold"],
        ascending=False
    ).iloc[0]

    return best_f1, best_recall, threshold_df


# 3. Train a fresh model inside a CV fold

def train_fold_model(
    entry,
    X_train,
    y_train,
    is_regularized
):

    params = entry["hyperparameters"]

    if is_regularized:

        model = build_regularized_model(
            input_dim=X_train.shape[1],
            hidden_layers=entry["hidden_layers"],
            hyperparameters=params,
            regularization=entry["regularization"],
            y_train=y_train
        )

    else:

        model = build_tuned_model(
            input_dim=X_train.shape[1],
            hidden_layers=entry["hidden_layers"],
            params=params,
            y=y_train
        )

    class_weights = calculate_class_weights(
        y_train,
        params["fraud_weight_ratio"]
    )

    callbacks = [
        tf.keras.callbacks.TerminateOnNaN()
    ]

    if is_regularized:

        schedule = entry["learning_rate_schedule"]

        assert len(schedule) == entry["epochs"]

        def scheduled_lr(epoch, current_lr):

            return float(schedule[epoch])

        callbacks.append(
            tf.keras.callbacks.LearningRateScheduler(
                scheduled_lr,
                verbose=0
            )
        )

    history = model.fit(
        X_train,
        y_train,
        epochs=entry["epochs"],
        batch_size=params["batch_size"],
        class_weight=class_weights,
        shuffle=True,
        verbose=0,
        callbacks=callbacks
    )

    assert len(history.history["loss"]) == entry["epochs"]

    assert np.isfinite(
        history.history["loss"]
    ).all()

    return model


# 4. Main function

def main():

    start_time = time.perf_counter()

    print("\nFraudShield AI - ANN Threshold Optimization")
    print("=" * 65)

    tf.config.experimental.enable_op_determinism()

    artifacts_dir = ARTIFACTS_DIR / "ann"

    metrics_dir = REPORTS_DIR / "metrics" / "ann"

    figures_dir = FIGURES_DIR / "ann"

    for directory in [
        artifacts_dir,
        metrics_dir,
        figures_dir
    ]:

        directory.mkdir(
            parents=True,
            exist_ok=True
        )


    # 5. Load model registries

    with open(
        artifacts_dir / "ann_tuning_registry.json"
    ) as file:

        tuned_registry = json.load(file)

    with open(
        artifacts_dir / "ann_regularization_registry.json"
    ) as file:

        regularized_registry = json.load(file)

    candidates = {}

    for slug, entry in tuned_registry.items():

        candidates[f"tuned_{slug}"] = {
            **entry,
            "is_regularized": False
        }

    for slug, entry in regularized_registry.items():

        candidates[f"regularized_{slug}"] = {
            **entry,
            "is_regularized": True
        }

    assert len(candidates) == 10

    for entry in candidates.values():

        assert (
            artifacts_dir / entry["artifact"]
        ).exists()

    print("\nModel Candidates:", len(candidates))


    # 6. Load training and validation datasets

    train_df = pd.read_csv(
        PROCESSED_DATA_DIR / "train.csv"
    )

    val_df = pd.read_csv(
        PROCESSED_DATA_DIR / "validation.csv"
    )

    saved_preprocessor = joblib.load(
        ARTIFACTS_DIR / "preprocessor.joblib"
    )

    input_features = list(
        saved_preprocessor.feature_names_in_
    )

    X_train = train_df[input_features].copy()

    X_val = val_df[input_features].copy()

    y_train = train_df[
        TARGET_COLUMN
    ].to_numpy(dtype=np.float32)

    y_val = val_df[
        TARGET_COLUMN
    ].to_numpy(dtype=np.float32)

    assert len(X_train) == 7000
    assert len(X_val) == 1500

    assert set(
        train_df["Transaction_ID"]
    ).isdisjoint(
        val_df["Transaction_ID"]
    )

    X_val_processed = (
        saved_preprocessor.transform(X_val)
        .astype(np.float32)
    )

    assert X_val_processed.shape == (1500, 17)

    assert np.isfinite(X_val_processed).all()

    print("\nDataset verification passed!")


    # 7. Prepare fold-specific preprocessing

    cv = StratifiedKFold(
        n_splits=N_SPLITS,
        shuffle=True,
        random_state=RANDOM_STATE
    )

    prepared_folds = []

    for fold, (fit_index, holdout_index) in enumerate(
        cv.split(X_train, y_train),
        start=1
    ):

        preprocessor = clone(saved_preprocessor)

        X_fit = preprocessor.fit_transform(
            X_train.iloc[fit_index]
        ).astype(np.float32)

        X_holdout = preprocessor.transform(
            X_train.iloc[holdout_index]
        ).astype(np.float32)

        assert np.isfinite(X_fit).all()
        assert np.isfinite(X_holdout).all()

        prepared_folds.append({
            "fold": fold,
            "X_fit": X_fit,
            "X_holdout": X_holdout,
            "y_fit": y_train[fit_index],
            "holdout_index": holdout_index
        })

        print(
            f"Fold {fold}: "
            f"Train={len(fit_index)}, "
            f"Holdout={len(holdout_index)}"
        )

    print("\nFold-specific preprocessing verified!")

    print("Total CV Training Runs:", len(candidates) * N_SPLITS)

    all_results = []
    threshold_rows = []
    all_curves = []
    all_oof_scores = []
    registry = {}


    # 8. Optimize thresholds for every candidate

    for number, (slug, entry) in enumerate(
        candidates.items(),
        start=1
    ):

        print("\n" + "=" * 65)

        print(
            f"Candidate {number}/{len(candidates)}: "
            f"{entry['model_name']}"
        )

        oof_scores = np.full(
            len(y_train),
            np.nan,
            dtype=np.float64
        )

        assignment_count = np.zeros(
            len(y_train),
            dtype=int
        )


        # 9. Generate out-of-fold scores

        for fold_data in prepared_folds:

            model = train_fold_model(
                entry=entry,
                X_train=fold_data["X_fit"],
                y_train=fold_data["y_fit"],
                is_regularized=entry["is_regularized"]
            )

            scores = model.predict(
                fold_data["X_holdout"],
                verbose=0
            ).ravel()

            indices = fold_data["holdout_index"]

            oof_scores[indices] = scores

            assignment_count[indices] += 1

            print(
                f"Fold {fold_data['fold']} completed."
            )

            del model

        assert np.all(assignment_count == 1)

        assert np.isfinite(oof_scores).all()

        assert (
            (oof_scores >= 0)
            & (oof_scores <= 1)
        ).all()

        print("OOF prediction verification passed!")


        # 10. Select optimized thresholds

        best_f1, best_recall, curve_df = (
            select_thresholds(
                y_train,
                oof_scores
            )
        )

        optimized_threshold = float(
            best_f1["Threshold"]
        )

        recall_threshold = float(
            best_recall["Threshold"]
        )

        print(
            f"\nDefault Threshold: "
            f"{DEFAULT_THRESHOLD:.6f}"
        )

        print(
            f"F1 Optimized Threshold: "
            f"{optimized_threshold:.6f}"
        )

        print(
            f"Recall Oriented Threshold: "
            f"{recall_threshold:.6f}"
        )

        print(
            f"Best OOF F1: "
            f"{best_f1['F1_Score']:.4f}"
        )

        print(
            f"Recall Oriented OOF Recall: "
            f"{best_recall['Recall']:.4f}"
        )

        curve_df.insert(
            0,
            "Model",
            entry["model_name"]
        )

        all_curves.append(curve_df)

        all_oof_scores.append(
            pd.DataFrame({
                "Candidate_ID": slug,
                "Transaction_ID":
                    train_df["Transaction_ID"],
                "Actual_Class":
                    y_train.astype(int),
                "OOF_Score": oof_scores
            })
        )


        # 11. Load existing full-training ANN

        saved_model = tf.keras.models.load_model(
            artifacts_dir / entry["artifact"],
            compile=False
        )

        val_scores = saved_model.predict(
            X_val_processed,
            verbose=0
        ).ravel()

        assert np.isfinite(val_scores).all()

        assert (
            (val_scores >= 0)
            & (val_scores <= 1)
        ).all()


        # 12. Evaluate three threshold strategies

        strategies = {
            "Default": DEFAULT_THRESHOLD,
            "F1 Optimized": optimized_threshold,
            "Recall Oriented": recall_threshold
        }

        for strategy, threshold in strategies.items():

            predictions = (
                val_scores >= threshold
            ).astype(int)

            results = evaluate_model(
                model_name=(
                    entry["model_name"]
                    + " - "
                    + strategy
                ),
                y_true=y_val,
                y_pred=predictions,
                y_score=val_scores,
                dataset_name="validation"
            )

            row = dict(results)

            row.update({
                "Candidate_ID": slug,
                "Base_Model": entry["model_name"],
                "Strategy": strategy,
                "Threshold": threshold,
                "Artifact": entry["artifact"],
                "Score_Type":
                    "uncalibrated_weighted_score"
            })

            all_results.append(row)

        threshold_rows.append({
            "Candidate_ID": slug,
            "Model": entry["model_name"],
            "Default_Threshold": DEFAULT_THRESHOLD,
            "Optimized_Threshold": optimized_threshold,
            "Recall_Threshold": recall_threshold,
            "OOF_Best_F1": float(best_f1["F1_Score"]),
            "OOF_Optimized_Precision":
                float(best_f1["Precision"]),
            "OOF_Optimized_Recall":
                float(best_f1["Recall"]),
            "OOF_Recall_Target_Precision":
                float(best_recall["Precision"]),
            "OOF_Recall_Target_Recall":
                float(best_recall["Recall"])
        })


        # 13. Store threshold configuration

        registry[slug] = {
            "model_name": entry["model_name"],
            "artifact": entry["artifact"],
            "preprocessor": entry["preprocessor"],
            "feature_names": entry["feature_names"],
            "score_type": "uncalibrated_weighted_score",
            "default_threshold": DEFAULT_THRESHOLD,
            "optimized_threshold": optimized_threshold,
            "recall_threshold": recall_threshold,
            "oof_best_f1": float(best_f1["F1_Score"]),
            "oof_recall_target": RECALL_TARGET,
            "selection_method": "5-fold OOF",
            "prediction_rule": "score >= threshold"
        }


        # 14. Generate threshold analysis chart

        plt.figure(figsize=(10, 6))

        plt.plot(
            curve_df["Threshold"],
            curve_df["Precision"],
            label="Precision"
        )

        plt.plot(
            curve_df["Threshold"],
            curve_df["Recall"],
            label="Recall"
        )

        plt.plot(
            curve_df["Threshold"],
            curve_df["F1_Score"],
            label="F1-Score",
            linewidth=2
        )

        plt.axvline(
            DEFAULT_THRESHOLD,
            linestyle="--",
            label="Default Threshold"
        )

        plt.axvline(
            optimized_threshold,
            linestyle=":",
            label="F1 Optimized Threshold"
        )

        plt.axvline(
            recall_threshold,
            linestyle="-.",
            label="Recall Oriented Threshold"
        )

        plt.title(
            entry["model_name"]
            + " - OOF Threshold Analysis"
        )

        plt.xlabel("Threshold")
        plt.ylabel("Metric Score")
        plt.legend()
        plt.grid(alpha=0.3)
        plt.tight_layout()

        plt.savefig(
            figures_dir /
            f"threshold_{slug}.png",
            dpi=300,
            bbox_inches="tight"
        )

        plt.close()

        del saved_model


    # 15. Save and verify comparison results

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

    assert len(results_df) == 30

    assert (
        results_df.groupby(
            "Candidate_ID"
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
        "ann_threshold_comparison.csv",
        index=False
    )

    pd.DataFrame(
        threshold_rows
    ).to_csv(
        metrics_dir /
        "ann_optimized_thresholds.csv",
        index=False
    )

    pd.concat(
        all_curves,
        ignore_index=True
    ).to_csv(
        metrics_dir /
        "ann_threshold_curves.csv",
        index=False
    )

    oof_df = pd.concat(
        all_oof_scores,
        ignore_index=True
    )

    assert len(oof_df) == 70000

    oof_df.to_csv(
        metrics_dir /
        "ann_oof_predictions.csv",
        index=False
    )


    # 16. Compare default and optimized thresholds

    impact_rows = []

    for slug in candidates:

        model_rows = results_df.loc[
            results_df["Candidate_ID"] == slug
        ]

        default = model_rows.loc[
            model_rows["Strategy"] == "Default"
        ].iloc[0]

        optimized = model_rows.loc[
            model_rows["Strategy"] == "F1 Optimized"
        ].iloc[0]

        for metric in [
            "Accuracy",
            "Precision",
            "Recall",
            "F1_Score",
            "True_Positives",
            "False_Positives",
            "False_Negatives"
        ]:

            impact_rows.append({
                "Model": default["Base_Model"],
                "Metric": metric,
                "Default": default[metric],
                "Optimized": optimized[metric],
                "Difference":
                    optimized[metric] - default[metric]
            })

    pd.DataFrame(
        impact_rows
    ).to_csv(
        metrics_dir /
        "ann_threshold_optimization_impact.csv",
        index=False
    )


    # 17. Save best threshold candidates

    shortlist_df = results_df.drop_duplicates(
        subset=["Candidate_ID"]
    )

    shortlist_df.to_csv(
        metrics_dir /
        "ann_threshold_shortlist.csv",
        index=False
    )

    registry_path = (
        artifacts_dir /
        "ann_optimized_thresholds.json"
    )

    with open(registry_path, "w") as file:

        json.dump(
            registry,
            file,
            indent=4
        )

    with open(registry_path) as file:

        saved_registry = json.load(file)

    assert len(saved_registry) == 10

    for entry in saved_registry.values():

        assert (
            artifacts_dir / entry["artifact"]
        ).exists()

        for key in [
            "default_threshold",
            "optimized_threshold",
            "recall_threshold"
        ]:

            assert 0 <= entry[key] <= 1

    print("\nThreshold registry verification passed!")


    # 18. Comparison charts

    def save_chart(filename):

        plt.tight_layout()

        plt.savefig(
            figures_dir / filename,
            dpi=300,
            bbox_inches="tight"
        )

        plt.close()

    for metric, filename in [
        ("F1_Score", "43_ann_threshold_f1_comparison.png"),
        ("Recall", "44_ann_threshold_recall_comparison.png"),
        ("Precision", "45_ann_threshold_precision_comparison.png"),
        ("False_Positives", "46_ann_threshold_false_positives.png")
    ]:

        results_df.pivot(
            index="Base_Model",
            columns="Strategy",
            values=metric
        ).plot(
            kind="barh",
            figsize=(13, 8)
        )

        plt.title(
            "ANN Threshold Strategy - " + metric
        )

        plt.xlabel(metric)
        plt.ylabel("ANN Model")
        plt.grid(axis="x", alpha=0.3)

        save_chart(filename)


    # 19. Display final comparison

    print("\n" + "=" * 65)

    print("ANN THRESHOLD OPTIMIZATION COMPARISON")

    print("=" * 65)

    print(
        results_df[[
            "Rank",
            "Base_Model",
            "Strategy",
            "Threshold",
            "Accuracy",
            "Precision",
            "Recall",
            "F1_Score",
            "ROC_AUC",
            "Average_Precision"
        ]].round(4).to_string(index=False)
    )

    best_f1 = results_df.iloc[0]

    best_recall = results_df.sort_values(
        ["Recall", "Precision"],
        ascending=False
    ).iloc[0]

    print("\nBest ANN by Validation F1:")

    print("Model:", best_f1["Base_Model"])
    print("Strategy:", best_f1["Strategy"])
    print("Threshold:", round(best_f1["Threshold"], 6))
    print("F1:", round(best_f1["F1_Score"], 4))
    print("Precision:", round(best_f1["Precision"], 4))
    print("Recall:", round(best_f1["Recall"], 4))

    print("\nBest ANN by Validation Recall:")

    print("Model:", best_recall["Base_Model"])
    print("Strategy:", best_recall["Strategy"])
    print("Threshold:", round(best_recall["Threshold"], 6))
    print("Recall:", round(best_recall["Recall"], 4))
    print("Precision:", round(best_recall["Precision"], 4))

    print(
        "\nConfigurations Reaching 70% Validation Recall:",
        int(
            (results_df["Recall"] >= RECALL_TARGET).sum()
        )
    )


    # 20. Final execution summary

    elapsed = time.perf_counter() - start_time

    print("\n" + "=" * 65)

    print(
        "ANN threshold optimization "
        "completed successfully!"
    )

    print("\nANN Candidates:", len(candidates))

    print("CV Training Runs:", len(candidates) * N_SPLITS)

    print("OOF Predictions Generated:", len(oof_df))

    print("Threshold Strategies Evaluated:", len(results_df))

    print("Threshold Registry Saved: 1")

    print("ANN CSV Reports Generated: 6")

    print("ANN Analysis Charts Generated: 14")

    print(
        f"\nTotal Execution Time: "
        f"{elapsed:.4f} seconds"
    )

    print("\nRegistry saved at:")
    print(registry_path)

    print("\nAll threshold verification checks passed.")

    print("Fold-specific preprocessing used.")

    print("Thresholds selected from training OOF scores.")

    print("Existing ANN models remain unchanged.")

    print("Test dataset remains untouched.")

    print("Probability calibration remains pending.")

    print("\nReady for ANN probability calibration!")


if __name__ == "__main__":
    main()
