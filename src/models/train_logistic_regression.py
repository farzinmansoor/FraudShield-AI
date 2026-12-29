
import pandas as pd
import joblib
import time

from sklearn.linear_model import LogisticRegression

from src.config import (
    PROCESSED_DATA_DIR,
    ARTIFACTS_DIR,
    REPORTS_DIR,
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
print("\nFraudShield AI - Logistic Regression")
print("-" * 50)

print("\nTraining Dataset:", X_train.shape)
print("Validation Dataset:", X_val.shape)

print("\nTraining Class Distribution:")
print(y_train.value_counts().sort_index())


# 4. Create Logistic Regression model
model = LogisticRegression(
    max_iter=1000,
    random_state=RANDOM_STATE,
    solver="lbfgs",
    class_weight=None,
    alpha=1.0
)


# 5. Display model configuration
print("\nModel Configuration:")

for parameter, value in model.get_params().items():
    print(f"{parameter}: {value}")


# 6. Train the model
print("\nTraining Logistic Regression...")

start_time = time.perf_counter()

model.fit(X_train, y_train)

training_time = time.perf_counter() - start_time

print("Training completed successfully!")

print(f"Training Time: {training_time:.4f} seconds")

print("Iterations Used:", model.n_iter_[0])


# 7. Generate validation predictions
y_pred = model.predict(X_val)

fraud_index = list(model.classes_).index(1)

y_score = model.predict_proba(X_val)[:, fraud_index]


# 8. Display prediction distribution
print("\nValidation Prediction Distribution:")

print(
    pd.Series(y_pred)
    .value_counts()
    .sort_index()
)


# 9. Evaluate the model
results = evaluate_model(
    model_name="Logistic Regression",
    y_true=y_val,
    y_pred=y_pred,
    y_score=y_score,
    dataset_name="validation"
)


# 10. Analyze model coefficients
coefficients = pd.DataFrame({
    "Feature": X_train.columns,
    "Coefficient": model.coef_[0]
})

coefficients["Absolute_Coefficient"] = (
    coefficients["Coefficient"].abs()
)

coefficients = coefficients.sort_values(
    by="Absolute_Coefficient",
    ascending=False
)

print("\nLogistic Regression Feature Coefficients:")

print(
    coefficients.round(4).to_string(index=False)
)


# 11. Save model coefficients
metrics_dir = REPORTS_DIR / "metrics"

metrics_dir.mkdir(
    parents=True,
    exist_ok=True
)

coefficients_path = (
    metrics_dir /
    "logistic_regression_coefficients.csv"
)

coefficients.to_csv(
    coefficients_path,
    index=False
)


# 12. Save trained model
ARTIFACTS_DIR.mkdir(
    parents=True,
    exist_ok=True
)

model_path = (
    ARTIFACTS_DIR /
    "logistic_regression_model.joblib"
)

joblib.dump(model, model_path)


# 13. Display completion message
print("\n" + "-" * 50)

print("Logistic Regression completed successfully!")

print("\nModel saved at:")
print(model_path)

print("\nFeature coefficients saved at:")
print(coefficients_path)
