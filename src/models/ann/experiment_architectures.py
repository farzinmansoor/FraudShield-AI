
import json
import time
import numpy as np
import pandas as pd
import tensorflow as tf

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from sklearn.metrics import (
    accuracy_score,
    f1_score,
    average_precision_score
)

from src.config import (
    PROCESSED_DATA_DIR,
    ARTIFACTS_DIR,
    REPORTS_DIR,
    FIGURES_DIR,
    RANDOM_STATE
)

from src.utils.evaluation import evaluate_model


# 1. Define ANN architectures
ARCHITECTURES = {
    "Small ANN": [16],
    "Compact ANN": [32, 16],
    "Standard ANN": [64, 32],
    "Wide ANN": [128, 64],
    "Deep ANN": [64, 32, 16],
    "Deep Wide ANN": [128, 64, 32]
}


# 2. Build ANN
def build_model(
    input_dim,
    hidden_layers,
    initial_bias,
    model_name
):

    model = tf.keras.Sequential(
        name=model_name.replace(" ", "_")
    )

    model.add(
        tf.keras.Input(shape=(input_dim,))
    )

    for index, neurons in enumerate(hidden_layers):

        model.add(
            tf.keras.layers.Dense(
                neurons,
                activation="relu",
                name=f"hidden_layer_{index + 1}"
            )
        )

    model.add(
        tf.keras.layers.Dense(
            1,
            activation="sigmoid",
            bias_initializer=(
                tf.keras.initializers.Constant(
                    initial_bias
                )
            ),
            name="fraud_output"
        )
    )

    model.compile(
        optimizer=tf.keras.optimizers.Adam(
            learning_rate=0.001
        ),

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


# 3. Main experiment
def main():

    start_time = time.perf_counter()

    print("\nFraudShield AI - ANN Architecture Experiments")
    print("=" * 65)

    tf.config.experimental.enable_op_determinism()

    data_dir = PROCESSED_DATA_DIR / "ann"

    artifacts_dir = ARTIFACTS_DIR / "ann"

    metrics_dir = REPORTS_DIR / "metrics" / "ann"

    figures_dir = FIGURES_DIR / "ann"

    architecture_dir = artifacts_dir / "architectures"

    for directory in [
        architecture_dir,
        metrics_dir,
        figures_dir
    ]:
        directory.mkdir(
            parents=True,
            exist_ok=True
        )


    # 4. Load datasets
    X_train = np.load(
        data_dir / "X_train.npy",
        allow_pickle=False
    )

    X_val = np.load(
        data_dir / "X_val.npy",
        allow_pickle=False
    )

    y_train = np.load(
        data_dir / "y_train.npy",
        allow_pickle=False
    )

    y_val = np.load(
        data_dir / "y_val.npy",
        allow_pickle=False
    )

    print("\nDataset Shapes:")
    print("X_train:", X_train.shape)
    print("X_val:", X_val.shape)
    print("y_train:", y_train.shape)
    print("y_val:", y_val.shape)


    # 5. Load configuration
    with open(
        artifacts_dir / "ann_data_config.json",
        "r"
    ) as file:

        config = json.load(file)

    input_dim = config["input_dim"]

    batch_size = config["batch_size"]

    initial_bias = config["initial_output_bias"]

    class_weights = {
        int(key): float(value)
        for key, value
        in config["class_weights"].items()
    }

    epochs = 50

    assert X_train.shape == (7000, input_dim)
    assert X_val.shape == (1500, input_dim)

    assert y_train.shape == (7000,)
    assert y_val.shape == (1500,)

    for array in [
        X_train, X_val, y_train, y_val
    ]:
        assert np.isfinite(array).all()
        assert array.dtype == np.float32

    assert set(np.unique(y_train)) == {0, 1}
    assert set(np.unique(y_val)) == {0, 1}

    print("\nDataset verification passed!")


    # 6. Display experimental configuration
    print("\nExperiment Configuration:")

    print("Architectures:", len(ARCHITECTURES))
    print("Epochs per Model:", epochs)
    print("Total Planned Epochs:",
          len(ARCHITECTURES) * epochs)

    print("Batch Size:", batch_size)
    print("Class Weighting: Enabled")
    print("Dropout: Disabled")
    print("Early Stopping: Disabled")
    print("Threshold: 0.5")

    all_results = []

    all_histories = []

    model_registry = {}

    history_store = {}


    # 7. Train each architecture
    for index, (name, layers) in enumerate(
        ARCHITECTURES.items(),
        start=1
    ):

        print("\n" + "=" * 65)

        print(
            f"Architecture {index}/"
            f"{len(ARCHITECTURES)}: {name}"
        )

        print("=" * 65)

        tf.keras.backend.clear_session()

        tf.keras.utils.set_random_seed(
            RANDOM_STATE
        )

        slug = name.lower().replace(" ", "_")

        model = build_model(
            input_dim=input_dim,
            hidden_layers=layers,
            initial_bias=initial_bias,
            model_name=name
        )

        architecture = (
            [input_dim] + layers + [1]
        )

        expected_parameters = sum(
            (architecture[i] + 1)
            * architecture[i + 1]

            for i in range(
                len(architecture) - 1
            )
        )

        assert (
            model.count_params()
            == expected_parameters
        )

        print(
            "\nArchitecture:",
            " -> ".join(
                map(str, architecture)
            )
        )

        print(
            "Trainable Parameters:",
            model.count_params()
        )

        model.summary()


        # 8. Train model
        training_start = time.perf_counter()

        history = model.fit(
            X_train,
            y_train,

            validation_data=(
                X_val,
                y_val
            ),

            epochs=epochs,

            batch_size=batch_size,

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

        history_df.insert(
            0,
            "Epoch",
            np.arange(
                1,
                len(history_df) + 1
            )
        )

        history_df.insert(
            0,
            "Model",
            name
        )

        assert len(history_df) == epochs

        numeric_history = (
            history_df.select_dtypes(
                include=np.number
            )
        )

        assert np.isfinite(
            numeric_history.to_numpy()
        ).all()

        history_store[name] = history_df.copy()

        all_histories.append(history_df)

        history_df.to_csv(
            metrics_dir /
            f"architecture_{slug}_history.csv",
            index=False
        )

        print("\nTraining completed!")

        print(
            f"Training Time: "
            f"{training_time:.4f} seconds"
        )


        # 9. Generate predictions
        train_scores = model.predict(
            X_train,
            verbose=0
        ).ravel()

        val_scores = model.predict(
            X_val,
            verbose=0
        ).ravel()

        train_predictions = (
            train_scores >= 0.5
        ).astype(int)

        val_predictions = (
            val_scores >= 0.5
        ).astype(int)

        assert np.isfinite(train_scores).all()
        assert np.isfinite(val_scores).all()

        assert (
            (val_scores >= 0)
            & (val_scores <= 1)
        ).all()


        # 10. Evaluate validation performance
        results = evaluate_model(
            model_name=f"Architecture - {name}",
            y_true=y_val,
            y_pred=val_predictions,
            y_score=val_scores,
            dataset_name="validation"
        )

        train_accuracy = accuracy_score(
            y_train,
            train_predictions
        )

        train_f1 = f1_score(
            y_train,
            train_predictions,
            zero_division=0
        )

        train_ap = average_precision_score(
            y_train,
            train_scores
        )

        best_pr_epoch = int(
            history_df.loc[
                history_df["val_pr_auc"].idxmax(),
                "Epoch"
            ]
        )

        best_loss_epoch = int(
            history_df.loc[
                history_df["val_loss"].idxmin(),
                "Epoch"
            ]
        )


        # 11. Record experiment results
        result_row = dict(results)

        result_row.update({
            "Model": name,

            "Architecture":
                " -> ".join(
                    map(str, architecture)
                ),

            "Hidden_Layers": len(layers),

            "Hidden_Neurons": sum(layers),

            "Parameters": model.count_params(),

            "Epochs": epochs,

            "Training_Accuracy": train_accuracy,

            "Training_F1": train_f1,

            "Training_AP": train_ap,

            "Accuracy_Gap":
                train_accuracy
                - results["Accuracy"],

            "F1_Gap":
                train_f1
                - results["F1_Score"],

            "AP_Gap":
                train_ap
                - results["Average_Precision"],

            "Best_Validation_PR_AUC_Epoch":
                best_pr_epoch,

            "Best_Validation_PR_AUC":
                float(
                    history_df["val_pr_auc"].max()
                ),

            "Best_Validation_Loss_Epoch":
                best_loss_epoch,

            "Training_Time_Seconds":
                training_time
        })

        all_results.append(result_row)

        print("\nOverfitting Analysis:")

        print(f"Training F1: {train_f1:.4f}")

        print(
            f"Validation F1: "
            f"{results['F1_Score']:.4f}"
        )

        print(
            f"F1 Gap: "
            f"{result_row['F1_Gap']:.4f}"
        )

        print(
            "Best Validation PR-AUC Epoch:",
            best_pr_epoch
        )


        # 12. Save model
        model_path = (
            architecture_dir /
            f"{slug}.keras"
        )

        model.save(model_path)

        loaded_model = (
            tf.keras.models.load_model(
                model_path
            )
        )

        loaded_scores = loaded_model.predict(
            X_val,
            verbose=0
        ).ravel()

        assert np.allclose(
            val_scores,
            loaded_scores,
            rtol=1e-6,
            atol=1e-7
        )

        assert (
            loaded_model.count_params()
            == expected_parameters
        )

        model_registry[slug] = {
            "model_name": name,
            "artifact":
                f"architectures/{slug}.keras",
            "input_dim": input_dim,
            "hidden_layers": layers,
            "parameters": expected_parameters,
            "epochs": epochs,
            "batch_size": batch_size,
            "learning_rate": 0.001,
            "class_weights": class_weights,
            "initial_output_bias": initial_bias,
            "threshold": 0.5,
            "score_type":
                "uncalibrated_weighted_score",
            "preprocessor": "preprocessor.joblib",
            "feature_names":
                config["feature_names"],
            "random_state": RANDOM_STATE
        }

        print("\nModel saved and verified:")

        print(model_path)

        del model
        del loaded_model


    # 13. Compare all architectures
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

    assert len(results_df) == 6

    assert results_df["Model"].nunique() == 6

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

    print("\n" + "=" * 65)

    print("ANN ARCHITECTURE COMPARISON")

    print("=" * 65)

    comparison_columns = [
        "Rank",
        "Model",
        "Parameters",
        "Accuracy",
        "Precision",
        "Recall",
        "F1_Score",
        "ROC_AUC",
        "Average_Precision"
    ]

    print(
        results_df[comparison_columns]
        .round(4)
        .to_string(index=False)
    )

    print("\nOverfitting Comparison:")

    print(
        results_df[[
            "Model",
            "Training_F1",
            "F1_Score",
            "F1_Gap",
            "Best_Validation_PR_AUC_Epoch"
        ]]
        .round(4)
        .to_string(index=False)
    )


    # 14. Save experiment reports
    results_df.to_csv(
        metrics_dir /
        "ann_architecture_comparison.csv",
        index=False
    )

    combined_history = pd.concat(
        all_histories,
        ignore_index=True
    )

    assert len(combined_history) == 300

    combined_history.to_csv(
        metrics_dir /
        "ann_architecture_training_histories.csv",
        index=False
    )

    complexity_columns = [
        "Model",
        "Architecture",
        "Hidden_Layers",
        "Hidden_Neurons",
        "Parameters",
        "Training_Time_Seconds",
        "Training_F1",
        "F1_Score",
        "F1_Gap"
    ]

    results_df[complexity_columns].to_csv(
        metrics_dir /
        "ann_architecture_complexity.csv",
        index=False
    )


    # 15. Generate metric leaderboards
    leaderboard_rows = []

    for metric in [
        "Accuracy",
        "Precision",
        "Recall",
        "F1_Score",
        "ROC_AUC",
        "Average_Precision"
    ]:

        ranked = results_df.sort_values(
            metric,
            ascending=False
        )

        for rank, (_, row) in enumerate(
            ranked.iterrows(),
            start=1
        ):

            leaderboard_rows.append({
                "Metric": metric,
                "Rank": rank,
                "Model": row["Model"],
                "Score": row[metric]
            })

    leaderboard_df = pd.DataFrame(
        leaderboard_rows
    )

    leaderboard_df.to_csv(
        metrics_dir /
        "ann_architecture_leaderboards.csv",
        index=False
    )


    # 16. Save architecture registry
    registry_path = (
        artifacts_dir /
        "ann_architecture_registry.json"
    )

    with open(registry_path, "w") as file:

        json.dump(
            model_registry,
            file,
            indent=4
        )

    with open(registry_path, "r") as file:

        saved_registry = json.load(file)

    assert len(saved_registry) == 6

    for entry in saved_registry.values():

        assert (
            artifacts_dir / entry["artifact"]
        ).exists()

    print("\nArchitecture registry verified!")


    # 17. Chart helper
    def save_chart(filename):

        plt.tight_layout()

        plt.savefig(
            figures_dir / filename,
            dpi=300,
            bbox_inches="tight"
        )

        plt.close()


    # 18. Overall performance comparison
    metric_columns = [
        "Accuracy",
        "Precision",
        "Recall",
        "F1_Score",
        "ROC_AUC",
        "Average_Precision"
    ]

    results_df.set_index("Model")[
        metric_columns
    ].plot(
        kind="bar",
        figsize=(14, 7)
    )

    plt.title("ANN Architecture Performance Comparison")
    plt.ylabel("Score")
    plt.xlabel("Architecture")
    plt.xticks(rotation=20)
    plt.ylim(0, 1.05)
    plt.grid(axis="y", alpha=0.3)

    save_chart(
        "18_ann_architecture_performance.png"
    )


    # 19. F1-score comparison
    plt.figure(figsize=(10, 6))

    plt.bar(
        results_df["Model"],
        results_df["F1_Score"]
    )

    plt.title("ANN Architecture F1-Score Comparison")
    plt.ylabel("Validation F1-Score")
    plt.xticks(rotation=20)
    plt.grid(axis="y", alpha=0.3)

    save_chart(
        "19_ann_architecture_f1.png"
    )


    # 20. Parameter complexity
    plt.figure(figsize=(10, 6))

    plt.bar(
        results_df["Model"],
        results_df["Parameters"]
    )

    plt.title("ANN Architecture Parameter Comparison")
    plt.ylabel("Trainable Parameters")
    plt.xticks(rotation=20)
    plt.grid(axis="y", alpha=0.3)

    save_chart(
        "20_ann_architecture_parameters.png"
    )


    # 21. Overfitting comparison
    results_df.set_index("Model")[[
        "Training_F1",
        "F1_Score"
    ]].plot(
        kind="bar",
        figsize=(12, 6)
    )

    plt.title("ANN Architecture Overfitting Analysis")
    plt.ylabel("F1-Score")
    plt.xticks(rotation=20)
    plt.grid(axis="y", alpha=0.3)

    save_chart(
        "21_ann_architecture_overfitting.png"
    )


    # 22. Validation PR-AUC learning curves
    plt.figure(figsize=(12, 7))

    for name, history_df in history_store.items():

        plt.plot(
            history_df["Epoch"],
            history_df["val_pr_auc"],
            label=name,
            linewidth=2
        )

    plt.title("Validation PR-AUC Across Architectures")
    plt.xlabel("Epoch")
    plt.ylabel("PR-AUC")
    plt.legend()
    plt.grid(alpha=0.3)

    save_chart(
        "22_ann_architecture_pr_auc_curves.png"
    )


    # 23. Validation ROC-AUC learning curves
    plt.figure(figsize=(12, 7))

    for name, history_df in history_store.items():

        plt.plot(
            history_df["Epoch"],
            history_df["val_roc_auc"],
            label=name,
            linewidth=2
        )

    plt.title("Validation ROC-AUC Across Architectures")
    plt.xlabel("Epoch")
    plt.ylabel("ROC-AUC")
    plt.legend()
    plt.grid(alpha=0.3)

    save_chart(
        "23_ann_architecture_roc_auc_curves.png"
    )


    # 24. Fraud detection comparison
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
        figsize=(12, 6)
    )

    plt.title("Fraud Detection Across ANN Architectures")
    plt.ylabel("Transactions")
    plt.xticks(rotation=20)
    plt.grid(axis="y", alpha=0.3)

    save_chart(
        "24_ann_architecture_fraud_detection.png"
    )


    # 25. Complexity vs performance
    plt.figure(figsize=(10, 6))

    plt.scatter(
        results_df["Parameters"],
        results_df["F1_Score"],
        s=100
    )

    for _, row in results_df.iterrows():

        plt.annotate(
            row["Model"],
            (
                row["Parameters"],
                row["F1_Score"]
            ),
            xytext=(5, 5),
            textcoords="offset points",
            fontsize=9
        )

    plt.title("ANN Complexity vs Validation F1")
    plt.xlabel("Trainable Parameters")
    plt.ylabel("Validation F1-Score")
    plt.grid(alpha=0.3)
    plt.margins(x=0.15, y=0.15)

    save_chart(
        "25_ann_architecture_complexity_vs_f1.png"
    )


    # 26. Training time comparison
    plt.figure(figsize=(10, 6))

    plt.bar(
        results_df["Model"],
        results_df["Training_Time_Seconds"]
    )

    plt.title("ANN Architecture Training Time")
    plt.ylabel("Seconds")
    plt.xticks(rotation=20)
    plt.grid(axis="y", alpha=0.3)

    save_chart(
        "26_ann_architecture_training_time.png"
    )


    # 27. Identify leading architectures
    best_f1 = results_df.iloc[0]

    best_ap = results_df.loc[
        results_df["Average_Precision"].idxmax()
    ]

    best_recall = results_df.loc[
        results_df["Recall"].idxmax()
    ]

    smallest = results_df.loc[
        results_df["Parameters"].idxmin()
    ]

    print("\nBest Architecture by Validation F1:")

    print("Model:", best_f1["Model"])
    print("Architecture:", best_f1["Architecture"])
    print("Parameters:", best_f1["Parameters"])

    print(
        f"Accuracy: "
        f"{best_f1['Accuracy']:.4f}"
    )

    print(
        f"Precision: "
        f"{best_f1['Precision']:.4f}"
    )

    print(
        f"Recall: "
        f"{best_f1['Recall']:.4f}"
    )

    print(
        f"F1-Score: "
        f"{best_f1['F1_Score']:.4f}"
    )

    print(
        f"ROC-AUC: "
        f"{best_f1['ROC_AUC']:.4f}"
    )

    print(
        f"Average Precision: "
        f"{best_f1['Average_Precision']:.4f}"
    )

    print("\nBest Average Precision Architecture:")

    print(
        best_ap["Model"],
        round(best_ap["Average_Precision"], 4)
    )

    print("\nBest Recall Architecture:")

    print(
        best_recall["Model"],
        round(best_recall["Recall"], 4)
    )

    print("\nSmallest Architecture:")

    print(
        smallest["Model"],
        smallest["Parameters"],
        "parameters"
    )


    # 28. Compare with previous ANN models
    baseline = pd.read_csv(
        REPORTS_DIR / "metrics" /
        "baseline_ann_validation_metrics.csv"
    ).iloc[0]

    weighted = pd.read_csv(
        REPORTS_DIR / "metrics" /
        "weighted_ann_validation_metrics.csv"
    ).iloc[0]

    print("\nPrevious ANN Comparison:")

    print(
        f"Baseline ANN F1: "
        f"{baseline['F1_Score']:.4f}"
    )

    print(
        f"Weighted ANN F1: "
        f"{weighted['F1_Score']:.4f}"
    )

    print(
        f"Best Architecture F1: "
        f"{best_f1['F1_Score']:.4f}"
    )

    standard = results_df.loc[
        results_df["Model"] == "Standard ANN"
    ].iloc[0]

    print(
        f"Standard ANN F1 Reproduction Difference: "
        f"{standard['F1_Score'] - weighted['F1_Score']:+.6f}"
    )


    # 29. Final summary
    elapsed = time.perf_counter() - start_time

    print("\n" + "=" * 65)

    print(
        "ANN architecture experiments "
        "completed successfully!"
    )

    print("\nArchitectures Tested: 6")
    print("Total Completed Epochs: 300")
    print("ANN Models Saved: 6")
    print("Architecture Registry Saved: 1")
    print("ANN CSV Reports Generated: 10")
    print("ANN Comparison Charts Generated: 9")

    print(
        f"\nTotal Execution Time: "
        f"{elapsed:.4f} seconds"
    )

    print("\nModels saved at:")
    print(architecture_dir)

    print("\nReports saved at:")
    print(metrics_dir)

    print("\nCharts saved at:")
    print(figures_dir)

    print("\nAll model verification checks passed.")

    print("Previous ANN models remain unchanged.")

    print("Validation dataset remains unchanged.")

    print("Test dataset remains untouched.")

    print("Final architecture selection is pending.")

    print("\nReady for ANN hyperparameter optimization!")


if __name__ == "__main__":
    main()
