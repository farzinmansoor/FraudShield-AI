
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
    f1_score
)

from src.config import (
    PROCESSED_DATA_DIR,
    ARTIFACTS_DIR,
    REPORTS_DIR,
    FIGURES_DIR,
    RANDOM_STATE
)

from src.utils.evaluation import evaluate_model


def main():

    start_time = time.perf_counter()

    print("\nFraudShield AI - Class-Weighted ANN")
    print("=" * 65)


    # 1. Set random seed
    tf.keras.utils.set_random_seed(RANDOM_STATE)

    tf.config.experimental.enable_op_determinism()


    # 2. Define directories
    data_dir = PROCESSED_DATA_DIR / "ann"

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


    # 3. Load ANN datasets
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


    # 4. Load ANN configuration
    with open(
        artifacts_dir / "ann_data_config.json",
        "r"
    ) as file:

        config = json.load(file)

    input_dim = config["input_dim"]

    batch_size = config["batch_size"]

    initial_bias = config["initial_output_bias"]

    epochs = 50

    learning_rate = 0.001

    class_weights = {
        int(key): float(value)
        for key, value
        in config["class_weights"].items()
    }


    # 5. Validate datasets and class weights
    assert X_train.shape == (7000, input_dim)
    assert X_val.shape == (1500, input_dim)

    assert y_train.shape == (7000,)
    assert y_val.shape == (1500,)

    for array in [
        X_train,
        X_val,
        y_train,
        y_val
    ]:
        assert array.dtype == np.float32
        assert np.isfinite(array).all()

    assert set(np.unique(y_train)) == {0, 1}
    assert set(np.unique(y_val)) == {0, 1}

    assert set(class_weights.keys()) == {0, 1}

    for label in [0, 1]:

        expected_weight = (
            len(y_train)
            / (2 * np.sum(y_train == label))
        )

        assert np.isclose(
            class_weights[label],
            expected_weight
        )

    print("\nDataset and class weight checks passed!")


    # 6. Display class weights
    print("\nClass Weights:")

    print(
        f"Legitimate (0): "
        f"{class_weights[0]:.6f}"
    )

    print(
        f"Fraudulent (1): "
        f"{class_weights[1]:.6f}"
    )

    print(
        f"Weight Ratio: "
        f"{class_weights[1] / class_weights[0]:.4f}"
    )


    # 7. Create weighted ANN architecture
    model = tf.keras.Sequential(
        [
            tf.keras.Input(
                shape=(input_dim,),
                name="transaction_features"
            ),

            tf.keras.layers.Dense(
                64,
                activation="relu",
                name="hidden_layer_1"
            ),

            tf.keras.layers.Dense(
                32,
                activation="relu",
                name="hidden_layer_2"
            ),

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
        ],

        name="FraudShield_Weighted_ANN"
    )


    # 8. Compile ANN
    model.compile(
        optimizer=tf.keras.optimizers.Adam(
            learning_rate=learning_rate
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

    print("\nClass-Weighted ANN Architecture:")

    model.summary()

    assert model.count_params() == 3265


    # 9. Display training configuration
    print("\nTraining Configuration:")

    print("Optimizer: Adam")
    print("Learning Rate:", learning_rate)
    print("Loss: Binary Cross-Entropy")
    print("Epochs:", epochs)
    print("Batch Size:", batch_size)
    print("Class Weighting: Enabled")
    print("Dropout: Disabled")
    print("Early Stopping: Disabled")
    print("Initial Output Bias:", initial_bias)


    # 10. Train class-weighted ANN
    print("\nStarting Class-Weighted ANN Training...")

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

        verbose=2,

        callbacks=[
            tf.keras.callbacks.TerminateOnNaN()
        ]
    )

    training_time = (
        time.perf_counter()
        - training_start
    )

    print(
        f"\nTraining Time: "
        f"{training_time:.4f} seconds"
    )


    # 11. Save training history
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

    assert len(history_df) == epochs

    assert np.isfinite(
        history_df.to_numpy()
    ).all()

    history_df.to_csv(
        metrics_dir /
        "weighted_ann_training_history.csv",
        index=False
    )


    # 12. Generate predictions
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

    for scores in [train_scores, val_scores]:

        assert np.isfinite(scores).all()

        assert (
            (scores >= 0)
            & (scores <= 1)
        ).all()

    assert len(val_scores) == len(y_val)

    print("\nValidation Prediction Distribution:")

    print(
        pd.Series(val_predictions)
        .value_counts()
        .reindex([0, 1], fill_value=0)
    )

    print("\nValidation Score Statistics:")

    print(
        pd.Series(val_scores)
        .describe()
        .round(4)
    )


    # 13. Evaluate validation performance
    results = evaluate_model(
        model_name="Weighted ANN",

        y_true=y_val,

        y_pred=val_predictions,

        y_score=val_scores,

        dataset_name="validation"
    )


    # 14. Analyze overfitting
    train_accuracy = accuracy_score(
        y_train,
        train_predictions
    )

    train_f1 = f1_score(
        y_train,
        train_predictions,
        zero_division=0
    )

    val_accuracy = results["Accuracy"]

    val_f1 = results["F1_Score"]

    accuracy_gap = train_accuracy - val_accuracy

    f1_gap = train_f1 - val_f1

    print("\nTraining vs Validation Performance:")

    print(f"Training Accuracy: {train_accuracy:.4f}")
    print(f"Validation Accuracy: {val_accuracy:.4f}")
    print(f"Accuracy Gap: {accuracy_gap:.4f}")

    print(f"Training F1: {train_f1:.4f}")
    print(f"Validation F1: {val_f1:.4f}")
    print(f"F1 Gap: {f1_gap:.4f}")


    # 15. Analyze best epochs
    best_loss_epoch = int(
        history_df.loc[
            history_df["val_loss"].idxmin(),
            "Epoch"
        ]
    )

    best_pr_epoch = int(
        history_df.loc[
            history_df["val_pr_auc"].idxmax(),
            "Epoch"
        ]
    )

    print("\nEpoch Analysis:")

    print(
        "Lowest Validation Loss Epoch:",
        best_loss_epoch
    )

    print(
        f"Lowest Validation Loss: "
        f"{history_df['val_loss'].min():.6f}"
    )

    print(
        "Highest Validation PR-AUC Epoch:",
        best_pr_epoch
    )

    print(
        f"Highest Validation PR-AUC: "
        f"{history_df['val_pr_auc'].max():.6f}"
    )

    print(
        f"Final Weighted Training Loss: "
        f"{history_df['loss'].iloc[-1]:.6f}"
    )

    print(
        f"Final Unweighted Validation Loss: "
        f"{history_df['val_loss'].iloc[-1]:.6f}"
    )

    print(
        "\nTraining loss is class-weighted."
    )

    print(
        "Validation loss is unweighted."
    )

    print(
        "Their absolute difference is not "
        "a direct overfitting measure."
    )


    # 16. Save training summary
    summary = {
        "Model": "Weighted ANN",
        "Input_Features": input_dim,
        "Hidden_Layer_1": 64,
        "Hidden_Layer_2": 32,
        "Output_Neurons": 1,
        "Trainable_Parameters": model.count_params(),
        "Optimizer": "Adam",
        "Learning_Rate": learning_rate,
        "Batch_Size": batch_size,
        "Epochs": epochs,
        "Class_Weighting": True,
        "Legitimate_Weight": class_weights[0],
        "Fraudulent_Weight": class_weights[1],
        "Initial_Output_Bias": initial_bias,
        "Training_Accuracy": train_accuracy,
        "Validation_Accuracy": val_accuracy,
        "Training_F1": train_f1,
        "Validation_F1": val_f1,
        "Accuracy_Gap": accuracy_gap,
        "F1_Gap": f1_gap,
        "Best_Validation_Loss_Epoch": best_loss_epoch,
        "Best_Validation_PR_AUC_Epoch": best_pr_epoch,
        "Final_Weighted_Training_Loss":
            float(history_df["loss"].iloc[-1]),
        "Final_Validation_Loss":
            float(history_df["val_loss"].iloc[-1]),
        "Validation_ROC_AUC": results["ROC_AUC"],
        "Validation_Average_Precision":
            results["Average_Precision"],
        "Training_Time_Seconds": training_time
    }

    pd.DataFrame([summary]).to_csv(
        metrics_dir /
        "weighted_ann_training_summary.csv",
        index=False
    )


    # 17. Save validation predictions
    validation_df = pd.read_csv(
        PROCESSED_DATA_DIR / "validation.csv"
    )

    assert np.array_equal(
        validation_df["Is_Fraud"].to_numpy(),
        y_val
    )

    prediction_df = pd.DataFrame({
        "Transaction_ID":
            validation_df["Transaction_ID"],

        "Actual_Class":
            y_val.astype(int),

        "Predicted_Class":
            val_predictions,

        "Fraud_Score":
            val_scores
    })

    prediction_df.to_csv(
        metrics_dir /
        "weighted_ann_validation_predictions.csv",
        index=False
    )


    # 18. Generate training history charts
    chart_configs = [
        (
            "loss",
            "Binary Cross-Entropy Loss",
            "08_weighted_ann_loss.png"
        ),
        (
            "accuracy",
            "Accuracy",
            "09_weighted_ann_accuracy.png"
        ),
        (
            "precision",
            "Precision",
            "10_weighted_ann_precision.png"
        ),
        (
            "recall",
            "Recall",
            "11_weighted_ann_recall.png"
        ),
        (
            "roc_auc",
            "ROC-AUC",
            "12_weighted_ann_roc_auc.png"
        ),
        (
            "pr_auc",
            "PR-AUC",
            "13_weighted_ann_pr_auc.png"
        )
    ]

    for metric, label, filename in chart_configs:

        plt.figure(figsize=(10, 6))

        train_label = (
            "Training (Weighted)"
            if metric == "loss"
            else "Training"
        )

        val_label = (
            "Validation (Unweighted)"
            if metric == "loss"
            else "Validation"
        )

        plt.plot(
            history_df["Epoch"],
            history_df[metric],
            label=train_label,
            linewidth=2
        )

        plt.plot(
            history_df["Epoch"],
            history_df[f"val_{metric}"],
            label=val_label,
            linewidth=2
        )

        plt.title(f"Weighted ANN - {label}")

        plt.xlabel("Epoch")
        plt.ylabel(label)

        plt.legend()
        plt.grid(alpha=0.3)
        plt.tight_layout()

        plt.savefig(
            figures_dir / filename,
            dpi=300,
            bbox_inches="tight"
        )

        plt.close()


    # 19. Generate score distribution chart
    plt.figure(figsize=(10, 6))

    plt.hist(
        val_scores[y_val == 0],
        bins=np.linspace(0, 1, 41),
        alpha=0.6,
        density=True,
        label="Legitimate"
    )

    plt.hist(
        val_scores[y_val == 1],
        bins=np.linspace(0, 1, 41),
        alpha=0.6,
        density=True,
        label="Fraudulent"
    )

    plt.axvline(
        0.5,
        color="black",
        linestyle="--",
        label="Default Threshold"
    )

    plt.title(
        "Weighted ANN - Validation Score Distribution"
    )

    plt.xlabel("Fraud Score")
    plt.ylabel("Density")

    plt.legend()
    plt.grid(alpha=0.3)
    plt.tight_layout()

    plt.savefig(
        figures_dir /
        "14_weighted_ann_score_distribution.png",
        dpi=300,
        bbox_inches="tight"
    )

    plt.close()


    # 20. Load baseline ANN results
    baseline_metrics = pd.read_csv(
        REPORTS_DIR / "metrics" /
        "baseline_ann_validation_metrics.csv"
    )

    baseline = baseline_metrics.iloc[0]

    weighted = pd.Series(results)

    comparison_metrics = [
        "Accuracy",
        "Precision",
        "Recall",
        "F1_Score",
        "ROC_AUC",
        "Average_Precision",
        "True_Positives",
        "False_Positives",
        "False_Negatives",
        "True_Negatives"
    ]

    comparison_rows = []

    for metric in comparison_metrics:

        baseline_value = float(baseline[metric])

        weighted_value = float(weighted[metric])

        comparison_rows.append({
            "Metric": metric,
            "Baseline_ANN": baseline_value,
            "Weighted_ANN": weighted_value,
            "Difference":
                weighted_value - baseline_value
        })

    comparison_df = pd.DataFrame(
        comparison_rows
    )

    print("\nBaseline vs Weighted ANN:")

    print(
        comparison_df.round(4)
        .to_string(index=False)
    )

    comparison_df.to_csv(
        metrics_dir /
        "ann_class_weighting_comparison.csv",
        index=False
    )


    # 21. Generate performance comparison chart
    selected_metrics = [
        "Accuracy",
        "Precision",
        "Recall",
        "F1_Score",
        "ROC_AUC",
        "Average_Precision"
    ]

    comparison_df.set_index("Metric").loc[
        selected_metrics,
        ["Baseline_ANN", "Weighted_ANN"]
    ].plot(
        kind="bar",
        figsize=(12, 6),
        width=0.75
    )

    plt.title(
        "Baseline ANN vs Class-Weighted ANN"
    )

    plt.ylabel("Score")
    plt.xlabel("Metric")

    plt.ylim(0, 1.05)
    plt.xticks(rotation=20)

    plt.grid(axis="y", alpha=0.3)
    plt.tight_layout()

    plt.savefig(
        figures_dir /
        "15_ann_class_weighting_comparison.png",
        dpi=300,
        bbox_inches="tight"
    )

    plt.close()


    # 22. Generate fraud detection comparison
    detection_metrics = [
        "True_Positives",
        "False_Negatives",
        "False_Positives"
    ]

    detection_df = (
        comparison_df.set_index("Metric")
        .loc[
            detection_metrics,
            ["Baseline_ANN", "Weighted_ANN"]
        ]
        .rename(index={
            "True_Positives": "Fraud Detected",
            "False_Negatives": "Fraud Missed",
            "False_Positives": "False Alarms"
        })
    )

    detection_df.plot(
        kind="bar",
        figsize=(10, 6),
        width=0.7
    )

    plt.title(
        "Impact of ANN Class Weighting"
    )

    plt.ylabel("Transactions")
    plt.xlabel("Outcome")
    plt.xticks(rotation=0)

    plt.grid(axis="y", alpha=0.3)
    plt.tight_layout()

    plt.savefig(
        figures_dir /
        "16_ann_fraud_detection_comparison.png",
        dpi=300,
        bbox_inches="tight"
    )

    plt.close()


    # 23. Compare validation learning curves
    baseline_history = pd.read_csv(
        metrics_dir /
        "baseline_ann_training_history.csv"
    )

    fig, axes = plt.subplots(
        1,
        2,
        figsize=(14, 6)
    )

    for ax, metric, label in [
        (
            axes[0],
            "val_pr_auc",
            "Validation PR-AUC"
        ),
        (
            axes[1],
            "val_recall",
            "Validation Recall"
        )
    ]:

        ax.plot(
            baseline_history["Epoch"],
            baseline_history[metric],
            label="Baseline ANN",
            linewidth=2
        )

        ax.plot(
            history_df["Epoch"],
            history_df[metric],
            label="Weighted ANN",
            linewidth=2
        )

        ax.set_title(label)
        ax.set_xlabel("Epoch")
        ax.set_ylabel(label)

        ax.legend()
        ax.grid(alpha=0.3)

    fig.tight_layout()

    fig.savefig(
        figures_dir /
        "17_ann_validation_learning_comparison.png",
        dpi=300,
        bbox_inches="tight"
    )

    plt.close(fig)


    # 24. Save weighted ANN
    model_path = (
        artifacts_dir /
        "weighted_ann.keras"
    )

    model.save(model_path)

    print("\nWeighted ANN saved at:")

    print(model_path)


    # 25. Save model configuration
    model_config = {
        "model_name": "Weighted ANN",
        "artifact": "weighted_ann.keras",
        "input_dim": input_dim,
        "hidden_layers": [64, 32],
        "hidden_activation": "relu",
        "output_activation": "sigmoid",
        "optimizer": "Adam",
        "learning_rate": learning_rate,
        "loss": "binary_crossentropy",
        "epochs": epochs,
        "batch_size": batch_size,
        "class_weighting": True,
        "class_weights": class_weights,
        "dropout": False,
        "early_stopping": False,
        "threshold": 0.5,
        "initial_output_bias": initial_bias,
        "preprocessor": "preprocessor.joblib",
        "feature_names": config["feature_names"],
        "score_type": "uncalibrated_weighted_score",
        "random_state": RANDOM_STATE
    }

    with open(
        artifacts_dir /
        "weighted_ann_config.json",
        "w"
    ) as file:

        json.dump(
            model_config,
            file,
            indent=4
        )


    # 26. Verify saved model
    loaded_model = tf.keras.models.load_model(
        model_path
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

    assert np.array_equal(
        val_predictions,
        (loaded_scores >= 0.5).astype(int)
    )

    assert loaded_model.count_params() == 3265

    print("\nSaved ANN model verification passed!")


    # 27. Display final summary
    elapsed = time.perf_counter() - start_time

    print("\n" + "=" * 65)

    print(
        "Class-Weighted ANN training "
        "completed successfully!"
    )

    print("\nArchitecture: 17 -> 64 -> 32 -> 1")

    print("Trainable Parameters: 3265")
    print("Completed Epochs:", len(history_df))

    print("\nValidation Performance:")

    for metric in selected_metrics:

        print(
            f"{metric}: "
            f"{results[metric]:.4f}"
        )

    print("\nFraud Detection:")

    print(
        "Fraud Detected:",
        results["True_Positives"]
    )

    print(
        "Fraud Missed:",
        results["False_Negatives"]
    )

    print(
        "False Positives:",
        results["False_Positives"]
    )

    print("\nClass Weighting Impact:")

    print(
        f"Baseline F1: "
        f"{baseline['F1_Score']:.4f}"
    )

    print(
        f"Weighted F1: "
        f"{results['F1_Score']:.4f}"
    )

    print(
        f"F1 Difference: "
        f"{results['F1_Score'] - baseline['F1_Score']:+.4f}"
    )

    print(
        f"Baseline Recall: "
        f"{baseline['Recall']:.4f}"
    )

    print(
        f"Weighted Recall: "
        f"{results['Recall']:.4f}"
    )

    print(
        f"Additional Fraud Detected: "
        f"{int(results['True_Positives'] - baseline['True_Positives']):+d}"
    )

    print(
        f"Additional False Positives: "
        f"{int(results['False_Positives'] - baseline['False_Positives']):+d}"
    )

    print("\nANN Models Saved: 1")
    print("Configuration Files Saved: 1")
    print("ANN CSV Reports Generated: 4")
    print("ANN Charts Generated: 10")

    print(
        f"\nTotal Execution Time: "
        f"{elapsed:.4f} seconds"
    )

    print("\nBaseline ANN remains unchanged.")
    print("Validation dataset remains unchanged.")
    print("Test dataset remains untouched.")
    print("Probability calibration is still pending.")

    print("\nReady for ANN architecture experiments!")


if __name__ == "__main__":
    main()
