
import pandas as pd
import numpy as np
import joblib
import time

import matplotlib
matplotlib.use("Agg")

import matplotlib.pyplot as plt

from sklearn.ensemble import IsolationForest

from src.config import (
    PROCESSED_DATA_DIR,
    ARTIFACTS_DIR,
    REPORTS_DIR,
    FIGURES_DIR,
    TARGET_COLUMN,
    RANDOM_STATE
)

from src.utils.evaluation import evaluate_model


# 1. Load training datasets
X_train = pd.read_csv(
    PROCESSED_DATA_DIR / "X_train.csv"
)

y_train = pd.read_csv(
    PROCESSED_DATA_DIR / "y_train.csv"
)[TARGET_COLUMN]


# 2. Load validation datasets
X_val = pd.read_csv(
    PROCESSED_DATA_DIR / "X_val.csv"
)

y_val = pd.read_csv(
    PROCESSED_DATA_DIR / "y_val.csv"
)[TARGET_COLUMN]


# 3. Display dataset information
print("\nFraudShield AI - Isolation Forest")
print("-" * 50)

print("\nTraining Dataset:", X_train.shape)
print("Validation Dataset:", X_val.shape)


# 4. Calculate contamination
contamination = float(y_train.mean())

print("\nTraining Fraud Rate:")
print(f"{contamination * 100:.2f}%")

print("Contamination:", contamination)


# 5. Create Isolation Forest model
model = IsolationForest(
    n_estimators=100,
    contamination=contamination,
    max_samples="auto",
    max_features=1.0,
    bootstrap=False,
    random_state=RANDOM_STATE,
    n_jobs=-1
)


# 6. Display model configuration
print("\nModel Configuration:")

for parameter, value in model.get_params().items():
    print(f"{parameter}: {value}")


# 7. Train without target labels
print("\nTraining Isolation Forest...")

start_time = time.perf_counter()

model.fit(X_train)

training_time = time.perf_counter() - start_time

print("Training completed successfully!")

print(f"Training Time: {training_time:.4f} seconds")

print("Number of Trees:", len(model.estimators_))

print("Samples per Tree:", model.max_samples_)


# 8. Generate validation predictions
raw_predictions = model.predict(X_val)


# 9. Convert anomaly labels
# Isolation Forest: -1 = anomaly, 1 = normal
# FraudShield AI: 1 = fraud, 0 = legitimate

y_pred = np.where(
    raw_predictions == -1,
    1,
    0
)


# 10. Generate anomaly scores
# Lower original scores indicate anomalies.
# Negate them so higher scores indicate risk.

y_score = -model.score_samples(X_val)

anomaly_threshold = -model.offset_


# 11. Display prediction distribution
print("\nOriginal Prediction Distribution:")

print(
    pd.Series(raw_predictions)
    .value_counts()
    .sort_index()
)

print("\nConverted Prediction Distribution:")

print(
    pd.Series(y_pred)
    .value_counts()
    .sort_index()
)

print("\nAnomaly Score Summary:")

print(
    pd.Series(y_score)
    .describe()
    .round(4)
)

print(
    f"\nAnomaly Threshold: "
    f"{anomaly_threshold:.4f}"
)

print(
    f"Validation Anomaly Rate: "
    f"{y_pred.mean() * 100:.2f}%"
)


# 12. Evaluate Isolation Forest
results = evaluate_model(
    model_name="Isolation Forest",
    y_true=y_val,
    y_pred=y_pred,
    y_score=y_score,
    dataset_name="validation"
)


# 13. Create output directories
metrics_dir = REPORTS_DIR / "metrics"

model_figures_dir = FIGURES_DIR / "models"

metrics_dir.mkdir(
    parents=True,
    exist_ok=True
)

model_figures_dir.mkdir(
    parents=True,
    exist_ok=True
)


# 14. Save anomaly score results
score_results = pd.DataFrame({
    "Actual_Class": y_val.to_numpy(),
    "Predicted_Class": y_pred,
    "Anomaly_Score": y_score
})

score_results.to_csv(
    metrics_dir /
    "isolation_forest_anomaly_scores.csv",
    index=False
)


# 15. Generate anomaly score distribution
legitimate_scores = y_score[
    y_val.to_numpy() == 0
]

fraudulent_scores = y_score[
    y_val.to_numpy() == 1
]

bins = np.linspace(
    y_score.min(),
    y_score.max(),
    40
)

plt.figure(figsize=(10, 6))

plt.hist(
    legitimate_scores,
    bins=bins,
    alpha=0.6,
    density=True,
    color="steelblue",
    label="Legitimate"
)

plt.hist(
    fraudulent_scores,
    bins=bins,
    alpha=0.6,
    density=True,
    color="tomato",
    label="Fraudulent"
)

plt.axvline(
    anomaly_threshold,
    color="black",
    linestyle="--",
    linewidth=2,
    label="Anomaly Threshold"
)

plt.title(
    "Isolation Forest - Anomaly Score Distribution"
)

plt.xlabel("Anomaly Score")

plt.ylabel("Density")

plt.legend()

plt.tight_layout()

plt.savefig(
    model_figures_dir /
    "isolation_forest_anomaly_distribution.png",
    dpi=300,
    bbox_inches="tight"
)

plt.close()


# 16. Analyze average anomaly scores
print("\nAverage Anomaly Scores:")

print(
    score_results.groupby("Actual_Class")
    ["Anomaly_Score"]
    .mean()
    .round(4)
)


# 17. Save model configuration summary
summary = pd.DataFrame([{
    "Model": "Isolation Forest",
    "Contamination": contamination,
    "Number_of_Trees": len(model.estimators_),
    "Samples_per_Tree": model.max_samples_,
    "Anomaly_Threshold": anomaly_threshold,
    "Validation_Anomaly_Rate": y_pred.mean(),
    "Training_Time_Seconds": training_time
}])

summary.to_csv(
    metrics_dir /
    "isolation_forest_training_summary.csv",
    index=False
)


# 18. Save trained model
ARTIFACTS_DIR.mkdir(
    parents=True,
    exist_ok=True
)

model_path = (
    ARTIFACTS_DIR /
    "isolation_forest_model.joblib"
)

joblib.dump(model, model_path)


# 19. Display completion message
print("\n" + "-" * 50)

print("Isolation Forest completed successfully!")

print("\nModel saved at:")
print(model_path)

print("\nAnomaly scores saved at:")
print(
    metrics_dir /
    "isolation_forest_anomaly_scores.csv"
)

print("\nVisualizations saved at:")
print(model_figures_dir)
