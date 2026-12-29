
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

from sklearn.model_selection import (
    StratifiedKFold,
    ParameterSampler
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


# 1. Define shortlisted architectures

ARCHITECTURES = {
    "Small ANN": [16],
    "Compact ANN": [32, 16]
}

PARAMETER_SPACE = {
    "learning_rate": [0.0001, 0.0005, 0.001],
    "batch_size": [32, 64],
    "optimizer": ["adam", "rmsprop"],
    "fraud_weight_ratio": [4.0, 8.0, 11.8205]
}

EPOCHS = 50
N_SPLITS = 3
CONFIGURATIONS_PER_ARCHITECTURE = 12


# 2. Calculate normalized class weights

def calculate_class_weights(y, ratio):

    legitimate_count = np.sum(y == 0)
    fraud_count = np.sum(y == 1)

    normalization = len(y) / (
        legitimate_count + ratio * fraud_count
    )

    return {
        0: float(normalization),
        1: float(normalization * ratio)
    }


# 3. Calculate initial output bias

def calculate_output_bias(y):

    legitimate_count = np.sum(y == 0)
    fraud_count = np.sum(y == 1)

    return float(
        np.log(fraud_count / legitimate_count)
    )


# 4. Build ANN model

def build_model(input_dim, hidden_layers, params, y):

    tf.keras.backend.clear_session()

    tf.keras.utils.set_random_seed(
        RANDOM_STATE
    )

    model = tf.keras.Sequential()

    model.add(
        tf.keras.Input(shape=(input_dim,))
    )

    for neurons in hidden_layers:

        model.add(
            tf.keras.layers.Dense(
                neurons,
                activation="relu"
            )
        )

    model.add(
        tf.keras.layers.Dense(
            1,
            activation="sigmoid",
            bias_initializer=(
                tf.keras.initializers.Constant(
                    calculate_output_bias(y)
                )
            )
        )
    )

    if params["optimizer"] == "adam":

        optimizer = tf.keras.optimizers.Adam(
            learning_rate=params["learning_rate"]
        )

    else:

        optimizer = tf.keras.optimizers.RMSprop(
            learning_rate=params["learning_rate"]
        )

    model.compile(
        optimizer=optimizer,
        loss="binary_crossentropy",

        metrics=[
            tf.keras.metrics.BinaryAccuracy(
                name="accuracy"
            ),
            tf.keras.metrics.Precision(
                name="precision"
            ),
            tf.keras.metrics.Recall(
                name="recall"
            ),
            tf.keras.metrics.AUC(
                name="roc_auc",
                curve="ROC"
            ),
            tf.keras.metrics.AUC(
                name="pr_auc",
                curve="PR"
            )
        ]
    )

    return model


# 5. Calculate evaluation metrics

def calculate_metrics(y_true, scores):

    predictions = (
        scores >= 0.5
    ).astype(int)

    return {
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

        "F1": f1_score(
            y_true,
            predictions,
            zero_division=0
        ),

        "ROC_AUC": roc_auc_score(
            y_true, scores
        ),

        "AP": average_precision_score(
            y_true, scores
        )
    }


# 6. Main function

def main():

    start_time = time.perf_counter()

    print("\nFraudShield AI - ANN Hyperparameter Optimization")
    print("=" * 65)

    tf.config.experimental.enable_op_determinism()

    artifacts_dir = ARTIFACTS_DIR / "ann"

    tuned_dir = artifacts_dir / "tuned"

    metrics_dir = REPORTS_DIR / "metrics" / "ann"

    figures_dir = FIGURES_DIR / "ann"

    for directory in [
        tuned_dir,
        metrics_dir,
        figures_dir
    ]:

        directory.mkdir(
            parents=True,
            exist_ok=True
        )


    # 7. Load original engineered datasets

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

    assert not X_train.isna().any().any()
    assert not X_val.isna().any().any()

    assert set(np.unique(y_train)) == {0, 1}
    assert set(np.unique(y_val)) == {0, 1}

    assert set(
        train_df["Transaction_ID"]
    ).isdisjoint(
        val_df["Transaction_ID"]
    )

    print("\nDataset verification passed!")

    print("Training Samples:", len(X_train))
    print("Validation Samples:", len(X_val))


    # 8. Prepare stratified cross-validation

    cv = StratifiedKFold(
        n_splits=N_SPLITS,
        shuffle=True,
        random_state=RANDOM_STATE
    )

    prepared_folds = []

    for fold, (train_index, val_index) in enumerate(
        cv.split(X_train, y_train),
        start=1
    ):

        # Fit preprocessing separately inside each fold

        fold_preprocessor = clone(
            saved_preprocessor
        )

        X_fold_train = fold_preprocessor.fit_transform(
            X_train.iloc[train_index]
        ).astype(np.float32)

        X_fold_val = fold_preprocessor.transform(
            X_train.iloc[val_index]
        ).astype(np.float32)

        y_fold_train = y_train[train_index]

        y_fold_val = y_train[val_index]

        assert np.isfinite(X_fold_train).all()
        assert np.isfinite(X_fold_val).all()

        prepared_folds.append({
            "fold": fold,
            "X_train": X_fold_train,
            "X_val": X_fold_val,
            "y_train": y_fold_train,
            "y_val": y_fold_val
        })

        print(
            f"Fold {fold}: "
            f"Train={len(train_index)}, "
            f"Validation={len(val_index)}"
        )

    print("\nFold-specific preprocessing verified!")


    # 9. Generate randomized configurations

    sampled_parameters = list(
        ParameterSampler(
            PARAMETER_SPACE,
            n_iter=CONFIGURATIONS_PER_ARCHITECTURE,
            random_state=RANDOM_STATE
        )
    )

    total_configurations = (
        len(ARCHITECTURES)
        * len(sampled_parameters)
    )

    total_cv_runs = (
        total_configurations * N_SPLITS
    )

    print("\nSearch Configuration:")

    print("Architectures:", len(ARCHITECTURES))

    print(
        "Configurations per Architecture:",
        CONFIGURATIONS_PER_ARCHITECTURE
    )

    print(
        "Total Configurations:",
        total_configurations
    )

    print("Cross-Validation Folds:", N_SPLITS)
    print("Total CV Training Runs:", total_cv_runs)
    print("Epochs per Run:", EPOCHS)

    print(
        "Selection Metric: Mean CV Average Precision"
    )

    all_fold_results = []

    all_search_results = []

    configuration_number = 0


    # 10. Run randomized hyperparameter search

    for name, hidden_layers in ARCHITECTURES.items():

        for params in sampled_parameters:

            configuration_number += 1

            config_id = (
                f"ANN_CONFIG_{configuration_number:03d}"
            )

            print("\n" + "-" * 65)

            print(
                f"Configuration "
                f"{configuration_number}/"
                f"{total_configurations}"
            )

            print("Architecture:", name)
            print("Parameters:", params)

            configuration_start = time.perf_counter()

            current_fold_results = []

            for fold_data in prepared_folds:

                X_fold_train = fold_data["X_train"]
                X_fold_val = fold_data["X_val"]

                y_fold_train = fold_data["y_train"]
                y_fold_val = fold_data["y_val"]

                class_weights = calculate_class_weights(
                    y_fold_train,
                    params["fraud_weight_ratio"]
                )

                model = build_model(
                    input_dim=X_fold_train.shape[1],
                    hidden_layers=hidden_layers,
                    params=params,
                    y=y_fold_train
                )

                history = model.fit(
                    X_fold_train,
                    y_fold_train,

                    epochs=EPOCHS,

                    batch_size=params["batch_size"],

                    class_weight=class_weights,

                    shuffle=True,

                    verbose=0,

                    callbacks=[
                        tf.keras.callbacks.TerminateOnNaN()
                    ]
                )

                assert len(
                    history.history["loss"]
                ) == EPOCHS

                assert np.isfinite(
                    history.history["loss"]
                ).all()

                scores = model.predict(
                    X_fold_val,
                    verbose=0
                ).ravel()

                assert np.isfinite(scores).all()

                metrics = calculate_metrics(
                    y_fold_val,
                    scores
                )

                row = {
                    "Configuration_ID": config_id,
                    "Model": name,
                    "Fold": fold_data["fold"],
                    **params,
                    **metrics
                }

                current_fold_results.append(row)

                all_fold_results.append(row)

                print(
                    f"Fold {fold_data['fold']} | "
                    f"AP: {metrics['AP']:.4f} | "
                    f"F1: {metrics['F1']:.4f} | "
                    f"ROC-AUC: {metrics['ROC_AUC']:.4f}"
                )

                del model

            fold_df = pd.DataFrame(
                current_fold_results
            )

            summary = {
                "Configuration_ID": config_id,
                "Model": name,
                **params
            }

            for metric in [
                "Accuracy",
                "Precision",
                "Recall",
                "F1",
                "ROC_AUC",
                "AP"
            ]:

                summary[f"Mean_{metric}"] = (
                    fold_df[metric].mean()
                )

                summary[f"Std_{metric}"] = (
                    fold_df[metric].std(ddof=0)
                )

            summary["Search_Time_Seconds"] = (
                time.perf_counter()
                - configuration_start
            )

            all_search_results.append(summary)

            print(
                f"Mean CV AP: "
                f"{summary['Mean_AP']:.4f}"
            )

            print(
                f"Mean CV F1: "
                f"{summary['Mean_F1']:.4f}"
            )


    # 11. Save cross-validation results

    search_df = pd.DataFrame(
        all_search_results
    ).sort_values(
        ["Mean_AP", "Mean_F1"],
        ascending=False
    ).reset_index(drop=True)

    search_df.insert(
        0,
        "Rank",
        np.arange(1, len(search_df) + 1)
    )

    fold_results_df = pd.DataFrame(
        all_fold_results
    )

    assert len(search_df) == total_configurations

    assert len(fold_results_df) == total_cv_runs

    assert (
        fold_results_df.groupby(
            "Configuration_ID"
        ).size() == N_SPLITS
    ).all()

    assert np.isfinite(
        search_df.select_dtypes(
            include=np.number
        ).to_numpy()
    ).all()

    search_df.to_csv(
        metrics_dir /
        "ann_hyperparameter_search_results.csv",
        index=False
    )

    fold_results_df.to_csv(
        metrics_dir /
        "ann_hyperparameter_fold_results.csv",
        index=False
    )

    search_df.head(10).to_csv(
        metrics_dir /
        "ann_top_hyperparameter_configurations.csv",
        index=False
    )

    print("\n" + "=" * 65)

    print("TOP 10 ANN CONFIGURATIONS")

    print("=" * 65)

    print(
        search_df[[
            "Rank",
            "Model",
            "optimizer",
            "learning_rate",
            "batch_size",
            "fraud_weight_ratio",
            "Mean_AP",
            "Mean_F1",
            "Mean_ROC_AUC"
        ]]
        .head(10)
        .round(4)
        .to_string(index=False)
    )


    # 12. Select best configuration per architecture

    best_configurations = (
        search_df
        .drop_duplicates(subset=["Model"])
        .reset_index(drop=True)
    )

    assert len(best_configurations) == 2

    best_configurations.to_csv(
        metrics_dir /
        "ann_best_hyperparameters.csv",
        index=False
    )


    # 13. Prepare full training and validation arrays

    final_preprocessor = clone(
        saved_preprocessor
    )

    X_train_processed = (
        final_preprocessor.fit_transform(X_train)
        .astype(np.float32)
    )

    X_val_processed = (
        final_preprocessor.transform(X_val)
        .astype(np.float32)
    )

    feature_names = list(
        final_preprocessor.get_feature_names_out()
    )

    assert X_train_processed.shape == (7000, 17)
    assert X_val_processed.shape == (1500, 17)

    assert feature_names == list(
        saved_preprocessor.get_feature_names_out()
    )

    assert np.allclose(
        X_train_processed,
        np.load(
            PROCESSED_DATA_DIR /
            "ann" / "X_train.npy",
            allow_pickle=False
        )
    )

    assert np.allclose(
        X_val_processed,
        np.load(
            PROCESSED_DATA_DIR /
            "ann" / "X_val.npy",
            allow_pickle=False
        )
    )

    print("\nFinal preprocessing verification passed!")


    # 14. Train best configuration for each architecture

    final_results = []

    registry = {}

    training_histories = {}

    for _, best in best_configurations.iterrows():

        name = best["Model"]

        slug = name.lower().replace(" ", "_")

        params = {
            "optimizer": str(best["optimizer"]),

            "learning_rate": float(
                best["learning_rate"]
            ),

            "batch_size": int(
                best["batch_size"]
            ),

            "fraud_weight_ratio": float(
                best["fraud_weight_ratio"]
            )
        }

        print("\n" + "=" * 65)

        print("Training Tuned", name)

        print("Best Hyperparameters:", params)

        print("=" * 65)

        model = build_model(
            input_dim=X_train_processed.shape[1],
            hidden_layers=ARCHITECTURES[name],
            params=params,
            y=y_train
        )

        class_weights = calculate_class_weights(
            y_train,
            params["fraud_weight_ratio"]
        )

        training_start = time.perf_counter()

        history = model.fit(
            X_train_processed,
            y_train,

            validation_data=(
                X_val_processed,
                y_val
            ),

            epochs=EPOCHS,

            batch_size=params["batch_size"],

            class_weight=class_weights,

            shuffle=True,

            verbose=0,

            callbacks=[
                tf.keras.callbacks.TerminateOnNaN()
            ]
        )

        training_time = (
            time.perf_counter()
            - training_start
        )

        history_df = pd.DataFrame(
            history.history
        )

        assert len(history_df) == EPOCHS

        assert np.isfinite(
            history_df.to_numpy()
        ).all()

        history_df.insert(
            0,
            "Epoch",
            np.arange(1, len(history_df) + 1)
        )

        training_histories[name] = history_df

        history_df.to_csv(
            metrics_dir /
            f"tuned_{slug}_history.csv",
            index=False
        )

        train_scores = model.predict(
            X_train_processed,
            verbose=0
        ).ravel()

        val_scores = model.predict(
            X_val_processed,
            verbose=0
        ).ravel()

        assert np.isfinite(train_scores).all()
        assert np.isfinite(val_scores).all()

        val_predictions = (
            val_scores >= 0.5
        ).astype(int)

        train_metrics = calculate_metrics(
            y_train,
            train_scores
        )

        results = evaluate_model(
            model_name=f"Tuned {name}",
            y_true=y_val,
            y_pred=val_predictions,
            y_score=val_scores,
            dataset_name="validation"
        )

        row = dict(results)

        row.update({
            "Architecture": name,
            **params,

            "Parameters": model.count_params(),

            "Best_CV_AP": float(best["Mean_AP"]),

            "Best_CV_F1": float(best["Mean_F1"]),

            "CV_AP_Std": float(best["Std_AP"]),

            "Training_F1": train_metrics["F1"],

            "Training_AP": train_metrics["AP"],

            "F1_Gap":
                train_metrics["F1"]
                - results["F1_Score"],

            "AP_Gap":
                train_metrics["AP"]
                - results["Average_Precision"],

            "Best_Validation_PR_AUC_Epoch": int(
                history_df.loc[
                    history_df["val_pr_auc"].idxmax(),
                    "Epoch"
                ]
            ),

            "Training_Time_Seconds": training_time
        })

        final_results.append(row)


        # 15. Save and verify tuned ANN

        model_path = (
            tuned_dir /
            f"tuned_{slug}.keras"
        )

        model.save(model_path)

        loaded_model = (
            tf.keras.models.load_model(
                model_path
            )
        )

        loaded_scores = loaded_model.predict(
            X_val_processed,
            verbose=0
        ).ravel()

        assert np.allclose(
            val_scores,
            loaded_scores,
            rtol=1e-6,
            atol=1e-7
        )

        registry[slug] = {
            "model_name": f"Tuned {name}",

            "artifact":
                f"tuned/tuned_{slug}.keras",

            "hidden_layers": ARCHITECTURES[name],

            "input_dim": 17,

            "feature_names": feature_names,

            "preprocessor": "preprocessor.joblib",

            "hyperparameters": params,

            "class_weights": class_weights,

            "initial_output_bias":
                calculate_output_bias(y_train),

            "epochs": EPOCHS,

            "threshold": 0.5,

            "score_type":
                "uncalibrated_weighted_score",

            "mean_cv_ap": float(best["Mean_AP"]),

            "mean_cv_f1": float(best["Mean_F1"]),

            "random_state": RANDOM_STATE
        }

        print("\nSaved and verified:", model_path)

        del model
        del loaded_model


    # 16. Save final comparison and registry

    final_df = pd.DataFrame(
        final_results
    ).sort_values(
        "Average_Precision",
        ascending=False
    ).reset_index(drop=True)

    final_df.to_csv(
        metrics_dir /
        "ann_tuned_model_comparison.csv",
        index=False
    )

    registry_path = (
        artifacts_dir /
        "ann_tuning_registry.json"
    )

    with open(registry_path, "w") as file:

        json.dump(
            registry,
            file,
            indent=4
        )

    with open(registry_path, "r") as file:

        saved_registry = json.load(file)

    assert len(saved_registry) == 2

    for entry in saved_registry.values():

        assert (
            artifacts_dir / entry["artifact"]
        ).exists()

    print("\nTuning registry verification passed!")


    # 17. Compare original and tuned architectures

    original_df = pd.read_csv(
        metrics_dir /
        "ann_architecture_comparison.csv"
    )

    comparison_rows = []

    for _, tuned in final_df.iterrows():

        original = original_df.loc[
            original_df["Model"]
            == tuned["Architecture"]
        ].iloc[0]

        for metric in [
            "Accuracy",
            "Precision",
            "Recall",
            "F1_Score",
            "ROC_AUC",
            "Average_Precision",
            "F1_Gap"
        ]:

            comparison_rows.append({
                "Architecture": tuned["Architecture"],
                "Metric": metric,
                "Original": original[metric],
                "Tuned": tuned[metric],

                "Difference":
                    tuned[metric] - original[metric]
            })

    comparison_df = pd.DataFrame(
        comparison_rows
    )

    comparison_df.to_csv(
        metrics_dir /
        "ann_hyperparameter_optimization_impact.csv",
        index=False
    )


    # 18. Chart saving helper

    def save_chart(filename):

        plt.tight_layout()

        plt.savefig(
            figures_dir / filename,
            dpi=300,
            bbox_inches="tight"
        )

        plt.close()


    # 19. Top configurations chart

    top_df = search_df.head(10).copy()

    top_df["Label"] = (
        top_df["Configuration_ID"]
        + " - "
        + top_df["Model"]
    )

    plt.figure(figsize=(12, 7))

    plt.barh(
        top_df["Label"],
        top_df["Mean_AP"],
        xerr=top_df["Std_AP"]
    )

    plt.gca().invert_yaxis()

    plt.title("Top ANN Hyperparameter Configurations")

    plt.xlabel("Mean CV Average Precision")

    plt.grid(axis="x", alpha=0.3)

    save_chart(
        "27_ann_top_hyperparameter_configurations.png"
    )


    # 20. Learning rate comparison

    learning_rate_df = search_df.groupby(
        ["learning_rate", "Model"]
    )["Mean_AP"].mean().unstack()

    learning_rate_df.plot(
        kind="bar",
        figsize=(10, 6)
    )

    plt.title("ANN Learning Rate Comparison")

    plt.ylabel("Mean CV Average Precision")

    plt.xlabel("Learning Rate")

    plt.xticks(rotation=0)

    plt.grid(axis="y", alpha=0.3)

    save_chart(
        "28_ann_learning_rate_comparison.png"
    )


    # 21. Optimizer comparison

    optimizer_df = search_df.groupby(
        ["optimizer", "Model"]
    )["Mean_AP"].mean().unstack()

    optimizer_df.plot(
        kind="bar",
        figsize=(10, 6)
    )

    plt.title("ANN Optimizer Comparison")

    plt.ylabel("Mean CV Average Precision")

    plt.xticks(rotation=0)

    plt.grid(axis="y", alpha=0.3)

    save_chart(
        "29_ann_optimizer_comparison.png"
    )


    # 22. Fraud weight comparison

    weight_df = search_df.groupby(
        ["fraud_weight_ratio", "Model"]
    )["Mean_AP"].mean().unstack()

    weight_df.plot(
        kind="bar",
        figsize=(10, 6)
    )

    plt.title("ANN Fraud Class Weight Comparison")

    plt.ylabel("Mean CV Average Precision")

    plt.xticks(rotation=0)

    plt.grid(axis="y", alpha=0.3)

    save_chart(
        "30_ann_class_weight_comparison.png"
    )


    # 23. Original vs tuned F1

    f1_comparison = comparison_df.loc[
        comparison_df["Metric"] == "F1_Score"
    ]

    f1_comparison.set_index("Architecture")[
        ["Original", "Tuned"]
    ].plot(
        kind="bar",
        figsize=(9, 6)
    )

    plt.title("Original vs Tuned ANN F1-Score")

    plt.ylabel("Validation F1-Score")

    plt.xticks(rotation=0)

    plt.grid(axis="y", alpha=0.3)

    save_chart(
        "31_ann_tuned_f1_comparison.png"
    )


    # 24. Original vs tuned average precision

    ap_comparison = comparison_df.loc[
        comparison_df["Metric"] == "Average_Precision"
    ]

    ap_comparison.set_index("Architecture")[
        ["Original", "Tuned"]
    ].plot(
        kind="bar",
        figsize=(9, 6)
    )

    plt.title("Original vs Tuned ANN Average Precision")

    plt.ylabel("Validation Average Precision")

    plt.xticks(rotation=0)

    plt.grid(axis="y", alpha=0.3)

    save_chart(
        "32_ann_tuned_ap_comparison.png"
    )


    # 25. Tuned ANN learning curves

    plt.figure(figsize=(10, 6))

    for name, history_df in training_histories.items():

        plt.plot(
            history_df["Epoch"],
            history_df["val_pr_auc"],
            label=f"Tuned {name}"
        )

    plt.title("Tuned ANN Validation PR-AUC")

    plt.xlabel("Epoch")

    plt.ylabel("PR-AUC")

    plt.legend()

    plt.grid(alpha=0.3)

    save_chart(
        "33_ann_tuned_pr_auc_curves.png"
    )


    # 26. Overfitting comparison

    gap_comparison = comparison_df.loc[
        comparison_df["Metric"] == "F1_Gap"
    ]

    gap_comparison.set_index("Architecture")[
        ["Original", "Tuned"]
    ].plot(
        kind="bar",
        figsize=(9, 6)
    )

    plt.title("ANN Hyperparameter Tuning Overfitting Impact")

    plt.ylabel("Training - Validation F1")

    plt.xticks(rotation=0)

    plt.grid(axis="y", alpha=0.3)

    save_chart(
        "34_ann_tuned_overfitting_comparison.png"
    )


    # 27. Display final results

    print("\n" + "=" * 65)

    print("TUNED ANN MODEL COMPARISON")

    print("=" * 65)

    print(
        final_df[[
            "Model",
            "Accuracy",
            "Precision",
            "Recall",
            "F1_Score",
            "ROC_AUC",
            "Average_Precision",
            "F1_Gap"
        ]]
        .round(4)
        .to_string(index=False)
    )

    print("\nOriginal vs Tuned Performance:")

    print(
        comparison_df.round(4)
        .to_string(index=False)
    )

    best_cv = search_df.iloc[0]

    print("\nBest Configuration by CV Average Precision:")

    print("Architecture:", best_cv["Model"])

    print("Optimizer:", best_cv["optimizer"])

    print("Learning Rate:", best_cv["learning_rate"])

    print("Batch Size:", best_cv["batch_size"])

    print(
        "Fraud Weight Ratio:",
        best_cv["fraud_weight_ratio"]
    )

    print(
        f"Mean CV AP: "
        f"{best_cv['Mean_AP']:.4f}"
    )

    print(
        f"Mean CV F1: "
        f"{best_cv['Mean_F1']:.4f}"
    )


    # 28. Final execution summary

    elapsed = time.perf_counter() - start_time

    print("\n" + "=" * 65)

    print(
        "ANN hyperparameter optimization "
        "completed successfully!"
    )

    print("\nArchitectures Optimized: 2")

    print("Configurations Tested:", total_configurations)

    print("CV Training Runs:", total_cv_runs)

    print("Final Model Training Runs: 2")

    print(
        "Total Completed Epochs:",
        (total_cv_runs + 2) * EPOCHS
    )

    print("Tuned ANN Models Saved: 2")

    print("Tuning Registry Saved: 1")

    print("ANN CSV Reports Generated: 8")

    print("ANN Comparison Charts Generated: 8")

    print(
        f"\nTotal Execution Time: "
        f"{elapsed:.4f} seconds"
    )

    print("\nModels saved at:")
    print(tuned_dir)

    print("\nReports saved at:")
    print(metrics_dir)

    print("\nCharts saved at:")
    print(figures_dir)

    print("\nAll model verification checks passed.")

    print("Fold-specific preprocessing used.")

    print("Class weights calculated within each fold.")

    print("Previous ANN models remain unchanged.")

    print("Test dataset remains untouched.")

    print("Probability calibration remains pending.")

    print("\nReady for ANN regularization and early stopping!")


if __name__ == "__main__":
    main()
