
import pandas as pd
import joblib
import time

from sklearn.dummy import DummyClassifier

from src.config import (
    PROCESSED_DATA_DIR,
    ARTIFACTS_DIR,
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
print("\nFraudShield AI - Baseline Model")
print("-" * 50)

print("\nTraining Dataset:", X_train.shape)
print("Validation Dataset:", X_val.shape)

print("\nTraining Class Distribution:")
print(y_train.value_counts().sort_index())


# 4. Create baseline model
model = DummyClassifier(
    strategy="most_frequent",
    random_state=RANDOM_STATE
)


# 5. Train baseline model
print("\nTraining Baseline Model...")

start_time = time.perf_counter()

model.fit(X_train, y_train)

training_time = time.perf_counter() - start_time

print("Training completed successfully!")

print(f"Training Time: {training_time:.4f} seconds")


# 6. Generate validation predictions
y_pred = model.predict(X_val)

fraud_index = list(model.classes_).index(1)

y_score = model.predict_proba(X_val)[:, fraud_index]


# 7. Display prediction distribution
print("\nValidation Prediction Distribution:")

print(
    pd.Series(y_pred)
    .value_counts()
    .sort_index()
)


# 8. Evaluate baseline model
results = evaluate_model(
    model_name="Baseline",
    y_true=y_val,
    y_pred=y_pred,
    y_score=y_score,
    dataset_name="validation"
)


# 9. Save trained baseline model
ARTIFACTS_DIR.mkdir(
    parents=True,
    exist_ok=True
)

model_path = ARTIFACTS_DIR / "baseline_model.joblib"

joblib.dump(model, model_path)


# 10. Display completion message
print("\n" + "-" * 50)

print("Baseline model completed successfully!")

print("\nModel saved at:")
print(model_path)
