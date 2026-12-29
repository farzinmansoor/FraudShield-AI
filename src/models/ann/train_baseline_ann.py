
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

    print("\nFraudShield AI - Baseline ANN")
    print("=" * 65)


    # 1. Set random seed
    tf.keras.utils.set_random_seed(
        RANDOM_STATE
    )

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

    initial_bias = config[
        "initial_output_bias"
    ]

    epochs = 50

    learning_rate = 0.001


    # 5. Validate datasets
    assert X_train.shape == (7000, input_dim)
    assert X_val.shape == (1500, input_dim)

    assert len(X_train) == len(y_train)
    assert len(X_val) == len(y_val)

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

    print("\nDataset validation checks passed!")


    # 6. Create baseline ANN architecture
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

        name="FraudShield_Baseline_ANN"
    )


    # 7. Compile ANN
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

    print("\nBaseline ANN Architecture:")

    model.summary()

    assert model.count_params() == 3265

    print("\nParameter verification passed!")


    # 8. Display training configuration
    print("\nTraining Configuration:")

    print("Optimizer: Adam")
    print("Learning Rate:", learning_rate)
    print("Loss: Binary Cross-Entropy")
    print("Epochs:", epochs)
    print("Batch Size:", batch_size)
    print("Class Weighting: Disabled")
    print("Dropout: Disabled")
    print("Early Stopping: Disabled")
    print("Initial Output Bias:", initial_bias)


    # 9. Train baseline ANN
    print("\nStarting Baseline ANN Training...")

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


    # 10. Convert training history to DataFrame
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
        "baseline_ann_training_history.csv",
        index=False
    )

    print("\nTraining history saved!")


    # 11. Generate training predictions
    train_scores = model.predict(
        X_train,
        verbose=0
    ).ravel()

    train_predictions = (
        train_scores >= 0.5
    ).astype(int)


    # 12. Generate validation predictions
    val_scores = model.predict(
        X_val,
        verbose=0
    ).ravel()

    val_predictions = (
        val_scores >= 0.5
    ).astype(int)

    assert len(val_scores) == len(y_val)

    assert np.isfinite(train_scores).all()
    assert np.isfinite(val_scores).all()

    assert (
        (val_scores >= 0)
        & (val_scores <= 1)
    ).all()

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
        model_name="Baseline ANN",

        y_true=y_val,

        y_pred=val_predictions,

        y_score=val_scores,

        dataset_name="validation"
    )


    # 14. Analyze training and validation gap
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

    accuracy_gap = (
        train_accuracy - val_accuracy
    )

    f1_gap = train_f1 - val_f1

    print("\nTraining vs Validation Performance:")

    print(
        f"Training Accuracy: "
        f"{train_accuracy:.4f}"
    )

    print(
        f"Validation Accuracy: "
        f"{val_accuracy:.4f}"
    )

    print(
        f"Accuracy Gap: "
        f"{accuracy_gap:.4f}"
    )

    print(
        f"Training F1: "
        f"{train_f1:.4f}"
    )

    print(
        f"Validation F1: "
        f"{val_f1:.4f}"
    )

    print(
        f"F1 Gap: "
        f"{f1_gap:.4f}"
    )


    # 15. Analyze best and final epochs
    best_loss_index = history_df[
        "val_loss"
    ].idxmin()

    best_pr_index = history_df[
        "val_pr_auc"
    ].idxmax()

    best_loss_epoch = int(
        history_df.loc[
            best_loss_index,
            "Epoch"
        ]
    )

    best_pr_epoch = int(
        history_df.loc[
            best_pr_index,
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
        f"Final Training Loss: "
        f"{history_df['loss'].iloc[-1]:.6f}"
    )

    print(
        f"Final Validation Loss: "
        f"{history_df['val_loss'].iloc[-1]:.6f}"
    )

    print(
        "\nBaseline model uses final epoch weights."
    )


    # 16. Save training summary
    summary = {
        "Model": "Baseline ANN",

        "Input_Features": input_dim,

        "Hidden_Layer_1": 64,
        "Hidden_Layer_2": 32,

        "Output_Neurons": 1,

        "Trainable_Parameters":
            model.count_params(),

        "Optimizer": "Adam",

        "Learning_Rate": learning_rate,

        "Batch_Size": batch_size,

        "Epochs": epochs,

        "Class_Weighting": False,

        "Initial_Output_Bias": initial_bias,

        "Training_Accuracy": train_accuracy,

        "Validation_Accuracy": val_accuracy,

        "Training_F1": train_f1,

        "Validation_F1": val_f1,

        "Accuracy_Gap": accuracy_gap,

        "F1_Gap": f1_gap,

        "Best_Validation_Loss_Epoch":
            best_loss_epoch,

        "Best_Validation_PR_AUC_Epoch":
            best_pr_epoch,

        "Final_Training_Loss":
            float(history_df["loss"].iloc[-1]),

        "Final_Validation_Loss":
            float(history_df["val_loss"].iloc[-1]),

        "Validation_ROC_AUC":
            results["ROC_AUC"],

        "Validation_Average_Precision":
            results["Average_Precision"],

        "Training_Time_Seconds":
            training_time
    }

    pd.DataFrame(
        [summary]
    ).to_csv(
        metrics_dir /
        "baseline_ann_training_summary.csv",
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
        "baseline_ann_validation_predictions.csv",
        index=False
    )


    # 18. Generate training history charts
    chart_configs = [
        (
            "loss",
            "Binary Cross-Entropy Loss",
            "01_baseline_ann_loss.png"
        ),

        (
            "accuracy",
            "Accuracy",
            "02_baseline_ann_accuracy.png"
        ),

        (
            "precision",
            "Precision",
            "03_baseline_ann_precision.png"
        ),

        (
            "recall",
            "Recall",
            "04_baseline_ann_recall.png"
        ),

        (
            "roc_auc",
            "ROC-AUC",
            "05_baseline_ann_roc_auc.png"
        ),

        (
            "pr_auc",
            "PR-AUC",
            "06_baseline_ann_pr_auc.png"
        )
    ]

    for metric, label, filename in chart_configs:

        plt.figure(figsize=(10, 6))

        plt.plot(
            history_df["Epoch"],
            history_df[metric],
            label="Training",
            linewidth=2
        )

        plt.plot(
            history_df["Epoch"],
            history_df[f"val_{metric}"],
            label="Validation",
            linewidth=2
        )

        plt.title(
            f"Baseline ANN - {label}"
        )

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
        "Baseline ANN - Validation Score Distribution"
    )

    plt.xlabel("Fraud Score")
    plt.ylabel("Density")

    plt.legend()
    plt.grid(alpha=0.3)
    plt.tight_layout()

    plt.savefig(
        figures_dir /
        "07_baseline_ann_score_distribution.png",

        dpi=300,

        bbox_inches="tight"
    )

    plt.close()


    # 20. Save baseline ANN model
    model_path = (
        artifacts_dir /
        "baseline_ann.keras"
    )

    model.save(model_path)

    print("\nBaseline ANN saved at:")

    print(model_path)


    # 21. Save model configuration
    model_config = {
        "model_name": "Baseline ANN",

        "artifact": "baseline_ann.keras",

        "input_dim": input_dim,

        "hidden_layers": [64, 32],

        "hidden_activation": "relu",

        "output_activation": "sigmoid",

        "optimizer": "Adam",

        "learning_rate": learning_rate,

        "loss": "binary_crossentropy",

        "epochs": epochs,

        "batch_size": batch_size,

        "class_weighting": False,

        "dropout": False,

        "early_stopping": False,

        "threshold": 0.5,

        "initial_output_bias": initial_bias,

        "preprocessor": "preprocessor.joblib",

        "feature_names": config["feature_names"],

        "score_type": "uncalibrated_probability",

        "random_state": RANDOM_STATE
    }

    with open(
        artifacts_dir /
        "baseline_ann_config.json",
        "w"
    ) as file:

        json.dump(
            model_config,
            file,
            indent=4
        )


    # 22. Verify saved ANN model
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

    loaded_predictions = (
        loaded_scores >= 0.5
    ).astype(int)

    assert np.array_equal(
        val_predictions,
        loaded_predictions
    )

    assert loaded_model.count_params() == 3265

    print("\nSaved ANN model verification passed!")


    # 23. Display final summary
    elapsed = time.perf_counter() - start_time

    print("\n" + "=" * 65)

    print("Baseline ANN training completed successfully!")

    print("\nArchitecture: 17 -> 64 -> 32 -> 1")

    print("Trainable Parameters: 3265")
    print("Completed Epochs:", len(history_df))

    print(
        f"Training Accuracy: "
        f"{train_accuracy:.4f}"
    )

    print(
        f"Validation Accuracy: "
        f"{val_accuracy:.4f}"
    )

    print(
        f"Validation Precision: "
        f"{results['Precision']:.4f}"
    )

    print(
        f"Validation Recall: "
        f"{results['Recall']:.4f}"
    )

    print(
        f"Validation F1: "
        f"{val_f1:.4f}"
    )

    print(
        f"Validation ROC-AUC: "
        f"{results['ROC_AUC']:.4f}"
    )

    print(
        f"Validation Average Precision: "
        f"{results['Average_Precision']:.4f}"
    )

    print(
        "\nFraud Detected:",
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

    print("\nANN Models Saved: 1")
    print("Configuration Files Saved: 1")
    print("ANN CSV Reports Generated: 3")
    print("ANN Training Charts Generated: 7")

    print(
        f"\nTotal Execution Time: "
        f"{elapsed:.4f} seconds"
    )

    print("\nModel saved at:")
    print(model_path)

    print("\nReports saved at:")
    print(metrics_dir)

    print("\nCharts saved at:")
    print(figures_dir)

    print("\nClass weighting is still pending.")
    print("ANN optimization is still pending.")
    print("Probability calibration is still pending.")
    print("Test dataset remains untouched.")

    print("\nReady for class-weighted ANN development!")


if __name__ == "__main__":
    main()
