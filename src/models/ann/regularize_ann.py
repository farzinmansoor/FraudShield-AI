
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
from sklearn.model_selection import train_test_split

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
    calculate_output_bias,
    calculate_metrics
)


# 1. Experiment configuration

REGULARIZATION_CONFIGS = {
    "Early Stopping": {
        "dropout": 0.0,
        "l2": 0.0
    },
    "Dropout": {
        "dropout": 0.20,
        "l2": 0.0
    },
    "L2": {
        "dropout": 0.0,
        "l2": 0.001
    },
    "Combined": {
        "dropout": 0.20,
        "l2": 0.001
    }
}

MAX_EPOCHS = 150
EARLY_STOPPING_PATIENCE = 15
LR_PATIENCE = 5
MIN_LEARNING_RATE = 0.00001


# 2. Record learning rate at each epoch

class LearningRateRecorder(
    tf.keras.callbacks.Callback
):

    def __init__(self):
        super().__init__()
        self.learning_rates = []

    def on_epoch_begin(self, epoch, logs=None):

        learning_rate = float(
            tf.keras.backend.get_value(
                self.model.optimizer.learning_rate
            )
        )

        self.learning_rates.append(
            learning_rate
        )


# 3. Build regularized ANN

def build_model(
    input_dim,
    hidden_layers,
    hyperparameters,
    regularization,
    y_train
):

    tf.keras.backend.clear_session()

    tf.keras.utils.set_random_seed(
        RANDOM_STATE
    )

    model = tf.keras.Sequential()

    model.add(
        tf.keras.Input(
            shape=(input_dim,)
        )
    )

    for neurons in hidden_layers:

        penalty = (
            tf.keras.regularizers.l2(
                regularization["l2"]
            )
            if regularization["l2"] > 0
            else None
        )

        model.add(
            tf.keras.layers.Dense(
                neurons,
                activation="relu",
                kernel_regularizer=penalty
            )
        )

        if regularization["dropout"] > 0:

            model.add(
                tf.keras.layers.Dropout(
                    regularization["dropout"]
                )
            )

    model.add(
        tf.keras.layers.Dense(
            1,
            activation="sigmoid",
            bias_initializer=(
                tf.keras.initializers.Constant(
                    calculate_output_bias(y_train)
                )
            )
        )
    )

    if hyperparameters["optimizer"] == "adam":

        optimizer = tf.keras.optimizers.Adam(
            learning_rate=(
                hyperparameters["learning_rate"]
            )
        )

    else:

        optimizer = tf.keras.optimizers.RMSprop(
            learning_rate=(
                hyperparameters["learning_rate"]
            )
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


# 4. Main function

def main():

    start_time = time.perf_counter()

    print(
        "\nFraudShield AI - ANN Regularization "
        "and Early Stopping"
    )

    print("=" * 65)

    tf.config.experimental.enable_op_determinism()

    artifacts_dir = ARTIFACTS_DIR / "ann"

    regularized_dir = (
        artifacts_dir / "regularized"
    )

    metrics_dir = (
        REPORTS_DIR / "metrics" / "ann"
    )

    figures_dir = FIGURES_DIR / "ann"

    for directory in [
        regularized_dir,
        metrics_dir,
        figures_dir
    ]:

        directory.mkdir(
            parents=True,
            exist_ok=True
        )


    # 5. Load tuned ANN configurations

    with open(
        artifacts_dir /
        "ann_tuning_registry.json",
        "r"
    ) as file:

        tuning_registry = json.load(file)

    assert len(tuning_registry) == 2

    print("\nTuned ANN Configurations:")

    for entry in tuning_registry.values():

        print(
            entry["model_name"],
            entry["hyperparameters"]
        )


    # 6. Load engineered datasets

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

    X_train = train_df[
        input_features
    ].copy()

    X_val = val_df[
        input_features
    ].copy()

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


    # 7. Create internal monitoring split

    fit_index, monitor_index = train_test_split(
        np.arange(len(X_train)),
        test_size=0.20,
        random_state=RANDOM_STATE,
        stratify=y_train
    )

    assert len(fit_index) == 5600
    assert len(monitor_index) == 1400

    assert set(fit_index).isdisjoint(
        monitor_index
    )

    y_fit = y_train[fit_index]

    y_monitor = y_train[monitor_index]

    print("\nInternal Dataset Split:")

    print("Internal Training:", len(fit_index))
    print("Internal Monitoring:", len(monitor_index))
    print("External Validation:", len(X_val))

    print(
        "Internal Training Fraud Rate:",
        round(float(y_fit.mean()), 4)
    )

    print(
        "Monitoring Fraud Rate:",
        round(float(y_monitor.mean()), 4)
    )


    # 8. Fit internal preprocessing

    internal_preprocessor = clone(
        saved_preprocessor
    )

    X_fit = (
        internal_preprocessor.fit_transform(
            X_train.iloc[fit_index]
        ).astype(np.float32)
    )

    X_monitor = (
        internal_preprocessor.transform(
            X_train.iloc[monitor_index]
        ).astype(np.float32)
    )

    # Full training preprocessing is separate

    final_preprocessor = clone(
        saved_preprocessor
    )

    X_train_full = (
        final_preprocessor.fit_transform(
            X_train
        ).astype(np.float32)
    )

    X_val_full = (
        final_preprocessor.transform(
            X_val
        ).astype(np.float32)
    )

    feature_names = list(
        final_preprocessor.get_feature_names_out()
    )

    assert feature_names == list(
        saved_preprocessor.get_feature_names_out()
    )

    assert X_fit.shape == (5600, 17)
    assert X_monitor.shape == (1400, 17)
    assert X_train_full.shape == (7000, 17)
    assert X_val_full.shape == (1500, 17)

    for array in [
        X_fit,
        X_monitor,
        X_train_full,
        X_val_full
    ]:

        assert np.isfinite(array).all()

    assert np.allclose(
        X_train_full,
        saved_preprocessor.transform(
            X_train
        ).astype(np.float32)
    )

    assert np.allclose(
        X_val_full,
        saved_preprocessor.transform(
            X_val
        ).astype(np.float32)
    )

    print("\nPreprocessing verification passed!")


    # 9. Initialize experiment storage

    all_results = []
    monitoring_histories = []
    final_histories = []

    history_store = {}

    registry = {}

    total_experiments = (
        len(tuning_registry)
        * len(REGULARIZATION_CONFIGS)
    )

    experiment_number = 0

    total_monitoring_epochs = 0
    total_refit_epochs = 0

    print("\nExperiment Configuration:")

    print("Architectures:", len(tuning_registry))

    print(
        "Regularization Configurations:",
        len(REGULARIZATION_CONFIGS)
    )

    print("Total Experiments:", total_experiments)

    print("Maximum Epochs:", MAX_EPOCHS)

    print(
        "Early Stopping Patience:",
        EARLY_STOPPING_PATIENCE
    )

    print("Learning Rate Patience:", LR_PATIENCE)

    print("Monitoring Metric: PR-AUC")


    # 10. Run regularization experiments

    for architecture_slug, entry in (
        tuning_registry.items()
    ):

        architecture_name = (
            entry["model_name"]
            .replace("Tuned ", "")
        )

        hidden_layers = entry["hidden_layers"]

        params = entry["hyperparameters"]

        for method, regularization in (
            REGULARIZATION_CONFIGS.items()
        ):

            experiment_number += 1

            experiment_start = time.perf_counter()

            name = (
                f"{architecture_name} - {method}"
            )

            slug = (
                architecture_slug
                + "_"
                + method.lower().replace(" ", "_")
            )

            print("\n" + "=" * 65)

            print(
                f"Experiment {experiment_number}/"
                f"{total_experiments}: {name}"
            )

            print("Dropout:", regularization["dropout"])
            print("L2:", regularization["l2"])
            print("Hyperparameters:", params)


            # 11. Internal training model

            model = build_model(
                input_dim=X_fit.shape[1],
                hidden_layers=hidden_layers,
                hyperparameters=params,
                regularization=regularization,
                y_train=y_fit
            )

            internal_weights = (
                calculate_class_weights(
                    y_fit,
                    params["fraud_weight_ratio"]
                )
            )

            early_stopping = (
                tf.keras.callbacks.EarlyStopping(
                    monitor="val_pr_auc",
                    mode="max",
                    patience=EARLY_STOPPING_PATIENCE,
                    min_delta=0.0,
                    restore_best_weights=True
                )
            )

            reduce_lr = (
                tf.keras.callbacks.ReduceLROnPlateau(
                    monitor="val_pr_auc",
                    mode="max",
                    factor=0.5,
                    patience=LR_PATIENCE,
                    min_delta=0.0,
                    min_lr=MIN_LEARNING_RATE
                )
            )

            lr_recorder = LearningRateRecorder()

            history = model.fit(
                X_fit,
                y_fit,

                validation_data=(
                    X_monitor,
                    y_monitor
                ),

                epochs=MAX_EPOCHS,

                batch_size=params["batch_size"],

                class_weight=internal_weights,

                shuffle=True,

                verbose=0,

                callbacks=[
                    lr_recorder,
                    reduce_lr,
                    early_stopping,
                    tf.keras.callbacks.TerminateOnNaN()
                ]
            )


            # 12. Identify best training epoch

            history_df = pd.DataFrame(
                history.history
            )

            assert len(history_df) > 0

            assert np.isfinite(
                history_df.to_numpy()
            ).all()

            history_df["Recorded_Learning_Rate"] = (
                lr_recorder.learning_rates
            )

            history_df.insert(
                0,
                "Epoch",
                np.arange(
                    1,
                    len(history_df) + 1
                )
            )

            best_index = (
                history_df["val_pr_auc"].idxmax()
            )

            best_epoch = int(
                history_df.loc[
                    best_index,
                    "Epoch"
                ]
            )

            best_monitor_pr_auc = float(
                history_df.loc[
                    best_index,
                    "val_pr_auc"
                ]
            )

            completed_epochs = len(history_df)

            total_monitoring_epochs += (
                completed_epochs
            )

            learning_rate_schedule = (
                lr_recorder.learning_rates[:best_epoch]
            )

            assert (
                len(learning_rate_schedule)
                == best_epoch
            )

            history_df.insert(
                0,
                "Model",
                name
            )

            monitoring_histories.append(
                history_df.copy()
            )

            history_store[name] = (
                history_df.copy()
            )

            history_df.to_csv(
                metrics_dir /
                f"regularized_{slug}_monitoring_history.csv",
                index=False
            )

            print("\nInternal Monitoring Results:")

            print("Completed Epochs:", completed_epochs)

            print("Best Epoch:", best_epoch)

            print(
                f"Best Monitoring PR-AUC: "
                f"{best_monitor_pr_auc:.4f}"
            )

            print(
                "Early Stopping Triggered:",
                completed_epochs < MAX_EPOCHS
            )

            print(
                "Learning Rate Reductions:",
                sum(
                    current < previous
                    for previous, current in zip(
                        lr_recorder.learning_rates[:-1],
                        lr_recorder.learning_rates[1:]
                    )
                )
            )

            del model


            # 13. Refit using all training samples

            print(
                "\nRefitting with all 7000 "
                "training samples..."
            )

            final_model = build_model(
                input_dim=X_train_full.shape[1],
                hidden_layers=hidden_layers,
                hyperparameters=params,
                regularization=regularization,
                y_train=y_train
            )

            full_weights = calculate_class_weights(
                y_train,
                params["fraud_weight_ratio"]
            )

            # Replay the selected learning rate schedule

            def scheduled_lr(epoch, current_lr):

                return float(
                    learning_rate_schedule[epoch]
                )

            final_history = final_model.fit(
                X_train_full,
                y_train,

                epochs=best_epoch,

                batch_size=params["batch_size"],

                class_weight=full_weights,

                shuffle=True,

                verbose=0,

                callbacks=[
                    tf.keras.callbacks.LearningRateScheduler(
                        scheduled_lr,
                        verbose=0
                    ),
                    tf.keras.callbacks.TerminateOnNaN()
                ]
            )

            final_history_df = pd.DataFrame(
                final_history.history
            )

            assert len(final_history_df) == best_epoch

            assert np.isfinite(
                final_history_df.to_numpy()
            ).all()

            total_refit_epochs += best_epoch

            final_history_df.insert(
                0,
                "Epoch",
                np.arange(1, best_epoch + 1)
            )

            final_history_df.insert(
                0,
                "Model",
                name
            )

            final_histories.append(
                final_history_df.copy()
            )

            final_history_df.to_csv(
                metrics_dir /
                f"regularized_{slug}_refit_history.csv",
                index=False
            )


            # 14. Evaluate final fitted model

            train_scores = final_model.predict(
                X_train_full,
                verbose=0
            ).ravel()

            val_scores = final_model.predict(
                X_val_full,
                verbose=0
            ).ravel()

            for scores in [
                train_scores,
                val_scores
            ]:

                assert np.isfinite(scores).all()

                assert (
                    (scores >= 0)
                    & (scores <= 1)
                ).all()

            val_predictions = (
                val_scores >= 0.5
            ).astype(int)

            train_metrics = calculate_metrics(
                y_train,
                train_scores
            )

            results = evaluate_model(
                model_name=f"Regularized {name}",
                y_true=y_val,
                y_pred=val_predictions,
                y_score=val_scores,
                dataset_name="validation"
            )

            result_row = dict(results)

            result_row.update({
                "Architecture": architecture_name,

                "Regularization": method,

                "Dropout": regularization["dropout"],

                "L2": regularization["l2"],

                "Parameters":
                    final_model.count_params(),

                "Monitoring_Epochs":
                    completed_epochs,

                "Selected_Epochs":
                    best_epoch,

                "Best_Monitoring_PR_AUC":
                    best_monitor_pr_auc,

                "Training_F1":
                    train_metrics["F1"],

                "Training_AP":
                    train_metrics["AP"],

                "F1_Gap":
                    train_metrics["F1"]
                    - results["F1_Score"],

                "AP_Gap":
                    train_metrics["AP"]
                    - results["Average_Precision"],

                "Training_Time_Seconds":
                    time.perf_counter()
                    - experiment_start
            })

            all_results.append(result_row)

            print("\nOverfitting Analysis:")

            print(
                f"Training F1: "
                f"{train_metrics['F1']:.4f}"
            )

            print(
                f"Validation F1: "
                f"{results['F1_Score']:.4f}"
            )

            print(
                f"F1 Gap: "
                f"{result_row['F1_Gap']:.4f}"
            )


            # 15. Save regularized ANN

            model_path = (
                regularized_dir /
                f"{slug}.keras"
            )

            final_model.save(model_path)

            loaded_model = (
                tf.keras.models.load_model(
                    model_path
                )
            )

            loaded_scores = loaded_model.predict(
                X_val_full,
                verbose=0
            ).ravel()

            assert np.allclose(
                val_scores,
                loaded_scores,
                rtol=1e-6,
                atol=1e-7
            )

            assert np.array_equal(
                val_predictions,
                (loaded_scores >= 0.5).astype(int)
            )

            registry[slug] = {
                "model_name":
                    f"Regularized {name}",

                "artifact":
                    f"regularized/{slug}.keras",

                "architecture":
                    architecture_name,

                "hidden_layers":
                    hidden_layers,

                "input_dim": 17,

                "feature_names":
                    feature_names,

                "preprocessor":
                    "preprocessor.joblib",

                "hyperparameters":
                    params,

                "regularization":
                    regularization,

                "class_weights":
                    full_weights,

                "initial_output_bias":
                    calculate_output_bias(y_train),

                "epochs":
                    best_epoch,

                "learning_rate_schedule":
                    learning_rate_schedule,

                "early_stopping_patience":
                    EARLY_STOPPING_PATIENCE,

                "lr_patience":
                    LR_PATIENCE,

                "max_epochs":
                    MAX_EPOCHS,

                "threshold": 0.5,

                "score_type":
                    "uncalibrated_weighted_score",

                "random_state":
                    RANDOM_STATE
            }

            print("\nSaved and verified:")
            print(model_path)

            del final_model
            del loaded_model


    # 16. Compare all regularized models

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

    assert len(results_df) == total_experiments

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
        "ann_regularization_comparison.csv",
        index=False
    )

    pd.concat(
        monitoring_histories,
        ignore_index=True
    ).to_csv(
        metrics_dir /
        "ann_regularization_monitoring_histories.csv",
        index=False
    )

    pd.concat(
        final_histories,
        ignore_index=True
    ).to_csv(
        metrics_dir /
        "ann_regularization_refit_histories.csv",
        index=False
    )


    # 17. Compare with tuned ANN models

    tuned_df = pd.read_csv(
        metrics_dir /
        "ann_tuned_model_comparison.csv"
    )

    comparison_rows = []

    for _, regularized in results_df.iterrows():

        tuned = tuned_df.loc[
            tuned_df["Architecture"]
            == regularized["Architecture"]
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
                "Architecture":
                    regularized["Architecture"],

                "Regularization":
                    regularized["Regularization"],

                "Metric": metric,

                "Tuned": tuned[metric],

                "Regularized": regularized[metric],

                "Difference":
                    regularized[metric]
                    - tuned[metric]
            })

    impact_df = pd.DataFrame(
        comparison_rows
    )

    impact_df.to_csv(
        metrics_dir /
        "ann_regularization_impact.csv",
        index=False
    )


    # 18. Save best candidate per architecture

    shortlist_df = (
        results_df.drop_duplicates(
            subset=["Architecture"]
        )
    )

    shortlist_df.to_csv(
        metrics_dir /
        "ann_regularization_shortlist.csv",
        index=False
    )


    # 19. Save and verify model registry

    registry_path = (
        artifacts_dir /
        "ann_regularization_registry.json"
    )

    with open(registry_path, "w") as file:

        json.dump(
            registry,
            file,
            indent=4
        )

    with open(registry_path, "r") as file:

        saved_registry = json.load(file)

    assert len(saved_registry) == total_experiments

    for entry in saved_registry.values():

        assert (
            artifacts_dir / entry["artifact"]
        ).exists()

    print("\nModel registry verification passed!")


    # 20. Chart helper

    def save_chart(filename):

        plt.tight_layout()

        plt.savefig(
            figures_dir / filename,
            dpi=300,
            bbox_inches="tight"
        )

        plt.close()


    # 21. F1-score comparison

    results_df.pivot(
        index="Regularization",
        columns="Architecture",
        values="F1_Score"
    ).plot(
        kind="bar",
        figsize=(11, 6)
    )

    plt.title("ANN Regularization F1 Comparison")
    plt.ylabel("Validation F1-Score")
    plt.xticks(rotation=15)
    plt.grid(axis="y", alpha=0.3)

    save_chart(
        "35_ann_regularization_f1.png"
    )


    # 22. Average precision comparison

    results_df.pivot(
        index="Regularization",
        columns="Architecture",
        values="Average_Precision"
    ).plot(
        kind="bar",
        figsize=(11, 6)
    )

    plt.title("ANN Regularization Average Precision")
    plt.ylabel("Validation Average Precision")
    plt.xticks(rotation=15)
    plt.grid(axis="y", alpha=0.3)

    save_chart(
        "36_ann_regularization_ap.png"
    )


    # 23. Overfitting comparison

    results_df.pivot(
        index="Regularization",
        columns="Architecture",
        values="F1_Gap"
    ).plot(
        kind="bar",
        figsize=(11, 6)
    )

    plt.title("ANN Regularization Overfitting Analysis")
    plt.ylabel("Training - Validation F1")
    plt.xticks(rotation=15)
    plt.grid(axis="y", alpha=0.3)

    save_chart(
        "37_ann_regularization_overfitting.png"
    )


    # 24. Selected training epochs

    results_df.pivot(
        index="Regularization",
        columns="Architecture",
        values="Selected_Epochs"
    ).plot(
        kind="bar",
        figsize=(11, 6)
    )

    plt.title("Selected ANN Training Epochs")
    plt.ylabel("Epochs")
    plt.xticks(rotation=15)
    plt.grid(axis="y", alpha=0.3)

    save_chart(
        "38_ann_selected_epochs.png"
    )


    # 25. Internal monitoring PR-AUC curves

    for architecture in (
        results_df["Architecture"].unique()
    ):

        plt.figure(figsize=(12, 7))

        for name, history_df in (
            history_store.items()
        ):

            if name.startswith(
                architecture + " - "
            ):

                plt.plot(
                    history_df["Epoch"],
                    history_df["val_pr_auc"],
                    label=name,
                    linewidth=2
                )

                best_row = history_df.loc[
                    history_df["val_pr_auc"].idxmax()
                ]

                plt.scatter(
                    best_row["Epoch"],
                    best_row["val_pr_auc"],
                    s=45
                )

        plt.title(
            f"{architecture} - Internal Monitoring PR-AUC"
        )

        plt.xlabel("Epoch")
        plt.ylabel("PR-AUC")
        plt.legend()
        plt.grid(alpha=0.3)

        slug = architecture.lower().replace(
            " ", "_"
        )

        save_chart(
            f"39_{slug}_monitoring_pr_auc.png"
        )


    # 26. Learning rate schedules

    plt.figure(figsize=(12, 7))

    for name, history_df in (
        history_store.items()
    ):

        plt.step(
            history_df["Epoch"],
            history_df["Recorded_Learning_Rate"],
            where="post",
            label=name
        )

    plt.title("ANN Learning Rate Reduction")
    plt.xlabel("Epoch")
    plt.ylabel("Learning Rate")
    plt.yscale("log")
    plt.legend(fontsize=8)
    plt.grid(alpha=0.3)

    save_chart(
        "40_ann_learning_rate_schedules.png"
    )


    # 27. Tuned vs regularized performance

    comparison_plot_rows = []

    for _, tuned in tuned_df.iterrows():

        comparison_plot_rows.append({
            "Model": tuned["Model"],
            "F1_Score": tuned["F1_Score"],
            "Average_Precision":
                tuned["Average_Precision"]
        })

    for _, regularized in (
        shortlist_df.iterrows()
    ):

        comparison_plot_rows.append({
            "Model":
                regularized["Architecture"]
                + " - "
                + regularized["Regularization"],

            "F1_Score":
                regularized["F1_Score"],

            "Average_Precision":
                regularized["Average_Precision"]
        })

    pd.DataFrame(
        comparison_plot_rows
    ).set_index("Model").plot(
        kind="bar",
        figsize=(12, 6)
    )

    plt.title("Tuned vs Regularized ANN Performance")
    plt.ylabel("Validation Score")
    plt.xticks(rotation=15)
    plt.grid(axis="y", alpha=0.3)

    save_chart(
        "41_ann_tuned_vs_regularized.png"
    )


    # 28. Fraud detection comparison

    results_df.set_index("Model")[[
        "True_Positives",
        "False_Negatives",
        "False_Positives"
    ]].rename(columns={
        "True_Positives": "Fraud Detected",
        "False_Negatives": "Fraud Missed",
        "False_Positives": "False Alarms"
    }).plot(
        kind="bar",
        figsize=(14, 7)
    )

    plt.title("Regularized ANN Fraud Detection")
    plt.ylabel("Transactions")
    plt.xticks(rotation=25)
    plt.grid(axis="y", alpha=0.3)

    save_chart(
        "42_ann_regularized_fraud_detection.png"
    )


    # 29. Display final results

    print("\n" + "=" * 65)

    print("ANN REGULARIZATION COMPARISON")

    print("=" * 65)

    print(
        results_df[[
            "Rank",
            "Architecture",
            "Regularization",
            "Selected_Epochs",
            "Accuracy",
            "Precision",
            "Recall",
            "F1_Score",
            "ROC_AUC",
            "Average_Precision",
            "F1_Gap"
        ]].round(4).to_string(index=False)
    )

    print("\nRegularization Impact:")

    print(
        impact_df.round(4)
        .to_string(index=False)
    )

    best_f1 = results_df.iloc[0]

    best_ap = results_df.loc[
        results_df["Average_Precision"].idxmax()
    ]

    print("\nBest Regularized ANN by F1:")

    print("Model:", best_f1["Model"])

    print(
        "Selected Epochs:",
        best_f1["Selected_Epochs"]
    )

    print(
        f"Validation F1: "
        f"{best_f1['F1_Score']:.4f}"
    )

    print(
        f"Validation Recall: "
        f"{best_f1['Recall']:.4f}"
    )

    print(
        f"Validation Precision: "
        f"{best_f1['Precision']:.4f}"
    )

    print(
        f"Validation Average Precision: "
        f"{best_f1['Average_Precision']:.4f}"
    )

    print(
        f"F1 Gap: "
        f"{best_f1['F1_Gap']:.4f}"
    )

    print("\nBest Regularized ANN by Average Precision:")

    print("Model:", best_ap["Model"])

    print(
        f"Average Precision: "
        f"{best_ap['Average_Precision']:.4f}"
    )


    # 30. Final execution summary

    elapsed = time.perf_counter() - start_time

    print("\n" + "=" * 65)

    print(
        "ANN regularization and early stopping "
        "completed successfully!"
    )

    print("\nArchitectures Tested: 2")

    print("Regularization Configurations: 8")

    print("Internal Training Runs: 8")

    print("Full Training Refits: 8")

    print(
        "Total Monitoring Epochs:",
        total_monitoring_epochs
    )

    print(
        "Total Refit Epochs:",
        total_refit_epochs
    )

    print("Regularized ANN Models Saved: 8")

    print("Regularization Registry Saved: 1")

    print("ANN CSV Reports Generated: 21")

    print("ANN Comparison Charts Generated: 9")

    print(
        f"\nTotal Execution Time: "
        f"{elapsed:.4f} seconds"
    )

    print("\nModels saved at:")
    print(regularized_dir)

    print("\nReports saved at:")
    print(metrics_dir)

    print("\nCharts saved at:")
    print(figures_dir)

    print("\nAll model verification checks passed.")

    print("Internal preprocessing fitted separately.")

    print("Early stopping used internal monitoring only.")

    print("Final models refitted on all training samples.")

    print("External validation used for evaluation only.")

    print("Previous ANN models remain unchanged.")

    print("Test dataset remains untouched.")

    print("Probability calibration remains pending.")

    print("\nReady for ANN threshold optimization!")


if __name__ == "__main__":
    main()
