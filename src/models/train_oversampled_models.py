
import pandas as pd
import numpy as np
import joblib
import time

import matplotlib
matplotlib.use("Agg")

import matplotlib.pyplot as plt

from sklearn.base import clone
from sklearn.preprocessing import StandardScaler

from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier

from imblearn.over_sampling import (
    RandomOverSampler,
    SMOTENC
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


# 1. Load original engineered datasets
train_df = pd.read_csv(
    PROCESSED_DATA_DIR / "train.csv"
)

val_df = pd.read_csv(
    PROCESSED_DATA_DIR / "validation.csv"
)


# 2. Load existing fitted preprocessor
preprocessor = joblib.load(
    ARTIFACTS_DIR / "preprocessor.joblib"
)

input_features = list(
    preprocessor.feature_names_in_
)

feature_names = list(
    preprocessor.get_feature_names_out()
)


# 3. Separate features and target
X_train = train_df[input_features].copy()

y_train = train_df[TARGET_COLUMN].copy()

X_val = val_df[input_features].copy()

y_val = val_df[TARGET_COLUMN].copy()


# 4. Define independent features for SMOTENC
numerical_features = [
    "Transaction_Amount",
    "Account_Age",
    "Transaction_Frequency",
    "Previous_Fraud_Count"
]

categorical_features = [
    "Transaction_Type",
    "Location_Category",
    "Device_Type",
    "Transaction_Hour",
    "Transaction_DayOfWeek"
]

smote_features = (
    numerical_features
    + categorical_features
)


# 5. Display dataset information
print("\nFraudShield AI - Oversampling")
print("=" * 70)

print("\nOriginal Training Dataset:")
print(X_train.shape)

print("\nOriginal Class Distribution:")
print(y_train.value_counts().sort_index())

print("\nValidation Dataset:")
print(X_val.shape)


# 6. Random Oversampling
print("\nApplying Random Oversampling...")

random_sampler = RandomOverSampler(
    sampling_strategy="auto",
    random_state=RANDOM_STATE
)

X_ros, y_ros = random_sampler.fit_resample(
    X_train,
    y_train
)

print("\nRandom Oversampling Distribution:")
print(y_ros.value_counts().sort_index())

print("Resampled Shape:", X_ros.shape)


# 7. Prepare data for SMOTENC
X_smote_input = X_train[
    smote_features
].copy()

# Scale numerical features before
# nearest-neighbor calculations.

smote_scaler = StandardScaler()

X_smote_input[numerical_features] = (
    smote_scaler.fit_transform(
        X_smote_input[numerical_features]
    )
)

categorical_indices = [
    X_smote_input.columns.get_loc(column)
    for column in categorical_features
]


# 8. Apply SMOTENC
print("\nApplying SMOTENC...")

smote_sampler = SMOTENC(
    categorical_features=categorical_indices,
    sampling_strategy="auto",
    random_state=RANDOM_STATE,
    k_neighbors=5
)

X_smote, y_smote = (
    smote_sampler.fit_resample(
        X_smote_input,
        y_train
    )
)


# 9. Restore numerical feature values
X_smote[numerical_features] = (
    smote_scaler.inverse_transform(
        X_smote[numerical_features]
    )
)

X_smote["Transaction_Amount"] = (
    X_smote["Transaction_Amount"]
    .clip(100, 500000)
    .round(2)
)

X_smote["Account_Age"] = (
    X_smote["Account_Age"]
    .round()
    .clip(1, 3650)
    .astype(int)
)

X_smote["Transaction_Frequency"] = (
    X_smote["Transaction_Frequency"]
    .round()
    .clip(0, 50)
    .astype(int)
)

X_smote["Previous_Fraud_Count"] = (
    X_smote["Previous_Fraud_Count"]
    .round()
    .clip(0, 5)
    .astype(int)
)

X_smote["Transaction_Hour"] = (
    X_smote["Transaction_Hour"]
    .astype(int)
)

X_smote["Transaction_DayOfWeek"] = (
    X_smote["Transaction_DayOfWeek"]
    .astype(int)
)


# 10. Regenerate dependent binary features
X_smote["Is_Weekend"] = (
    X_smote["Transaction_DayOfWeek"] >= 5
).astype(int)

X_smote["Is_Night_Transaction"] = (
    X_smote["Transaction_Hour"] < 5
).astype(int)

X_smote["Is_New_Account"] = (
    X_smote["Account_Age"] < 90
).astype(int)

X_smote = X_smote[input_features]


# 11. Display SMOTENC distribution
print("\nSMOTENC Class Distribution:")
print(y_smote.value_counts().sort_index())

print("Resampled Shape:", X_smote.shape)


# 12. Validate resampled datasets
for X_resampled, y_resampled in [
    (X_ros, y_ros),
    (X_smote, y_smote)
]:

    assert len(X_resampled) == len(y_resampled)

    assert not X_resampled.isna().any().any()

    assert y_resampled.value_counts()[0] == (
        y_resampled.value_counts()[1]
    )

    assert X_resampled[
        "Transaction_Hour"
    ].between(0, 23).all()

    assert X_resampled[
        "Transaction_DayOfWeek"
    ].between(0, 6).all()

    for column in categorical_features:

        assert X_resampled[column].isin(
            X_train[column].unique()
        ).all()

    for column in [
        "Is_Weekend",
        "Is_Night_Transaction",
        "Is_New_Account"
    ]:

        assert X_resampled[column].isin(
            [0, 1]
        ).all()

    assert (
        X_resampled["Is_Weekend"]
        == (
            X_resampled["Transaction_DayOfWeek"] >= 5
        ).astype(int)
    ).all()

    assert (
        X_resampled["Is_Night_Transaction"]
        == (
            X_resampled["Transaction_Hour"] < 5
        ).astype(int)
    ).all()

    assert (
        X_resampled["Is_New_Account"]
        == (
            X_resampled["Account_Age"] < 90
        ).astype(int)
    ).all()

print("\nAll resampling validation checks passed!")


# 13. Apply existing preprocessing
def transform_features(data):

    transformed = preprocessor.transform(
        data[input_features]
    )

    return pd.DataFrame(
        transformed,
        columns=feature_names
    )


X_ros_processed = transform_features(X_ros)

X_smote_processed = transform_features(X_smote)

X_val_processed = transform_features(X_val)

assert np.isfinite(
    X_ros_processed.to_numpy()
).all()

assert np.isfinite(
    X_smote_processed.to_numpy()
).all()


# 14. Define initial model configurations
models = {
    "Logistic Regression": LogisticRegression(
        max_iter=1000,
        solver="lbfgs",
        alpha=1.0,
        class_weight=None,
        random_state=RANDOM_STATE
    ),

    "Decision Tree": DecisionTreeClassifier(
        criterion="gini",
        max_depth=None,
        min_samples_split=2,
        min_samples_leaf=1,
        class_weight=None,
        random_state=RANDOM_STATE
    ),

    "Random Forest": RandomForestClassifier(
        n_estimators=100,
        criterion="gini",
        max_depth=None,
        min_samples_split=2,
        min_samples_leaf=1,
        max_features="sqrt",
        bootstrap=True,
        class_weight=None,
        random_state=RANDOM_STATE,
        n_jobs=-1
    )
}


# 15. Define resampling experiments
experiments = {
    "ROS": (
        X_ros_processed,
        y_ros
    ),

    "SMOTENC": (
        X_smote_processed,
        y_smote
    )
}


# 16. Create output directories
metrics_dir = REPORTS_DIR / "metrics"

comparison_dir = FIGURES_DIR / "comparison"

metrics_dir.mkdir(
    parents=True,
    exist_ok=True
)

comparison_dir.mkdir(
    parents=True,
    exist_ok=True
)

ARTIFACTS_DIR.mkdir(
    parents=True,
    exist_ok=True
)


# 17. Train six oversampled models
all_results = []

for method, (X_resampled, y_resampled) in (
    experiments.items()
):

    for model_name, estimator in models.items():

        full_name = f"{method} {model_name}"

        print("\n" + "=" * 70)
        print("Training:", full_name)
        print("=" * 70)

        model = clone(estimator)

        start_time = time.perf_counter()

        model.fit(
            X_resampled,
            y_resampled
        )

        training_time = (
            time.perf_counter() - start_time
        )

        print("Training completed successfully!")

        print(
            f"Training Time: "
            f"{training_time:.4f} seconds"
        )

        y_pred = model.predict(
            X_val_processed
        )

        fraud_index = list(
            model.classes_
        ).index(1)

        y_score = model.predict_proba(
            X_val_processed
        )[:, fraud_index]

        results = evaluate_model(
            model_name=full_name,
            y_true=y_val,
            y_pred=y_pred,
            y_score=y_score,
            dataset_name="validation"
        )

        results["Resampling_Method"] = method

        results["Training_Samples"] = len(
            y_resampled
        )

        results["Training_Time_Seconds"] = (
            training_time
        )

        all_results.append(results)

        filename = (
            full_name.lower()
            .replace(" ", "_")
        )

        model_path = (
            ARTIFACTS_DIR /
            f"{filename}_model.joblib"
        )

        joblib.dump(
            model,
            model_path
        )

        print("\nModel saved at:")
        print(model_path)


# 18. Save oversampled model results
oversampled_results = pd.DataFrame(
    all_results
)

oversampled_results.to_csv(
    metrics_dir /
    "oversampled_model_comparison.csv",
    index=False
)


# 19. Save resampling summary
summary = pd.DataFrame([
    {
        "Method": "Original",
        "Legitimate": int((y_train == 0).sum()),
        "Fraudulent": int((y_train == 1).sum()),
        "Total": len(y_train)
    },
    {
        "Method": "Random Oversampling",
        "Legitimate": int((y_ros == 0).sum()),
        "Fraudulent": int((y_ros == 1).sum()),
        "Total": len(y_ros)
    },
    {
        "Method": "SMOTENC",
        "Legitimate": int((y_smote == 0).sum()),
        "Fraudulent": int((y_smote == 1).sum()),
        "Total": len(y_smote)
    }
])

summary.to_csv(
    metrics_dir /
    "resampling_summary.csv",
    index=False
)


# 20. Combine all model results
initial_results = pd.read_csv(
    metrics_dir /
    "initial_model_comparison.csv"
)

weighted_results = pd.read_csv(
    metrics_dir /
    "weighted_model_comparison.csv"
)

combined = pd.concat(
    [
        initial_results,
        weighted_results,
        oversampled_results
    ],
    ignore_index=True
)

combined = combined.sort_values(
    by="F1_Score",
    ascending=False
).reset_index(drop=True)

assert len(combined) == 14

assert combined["Model"].is_unique

assert combined["Dataset"].eq(
    "validation"
).all()

combined.to_csv(
    metrics_dir /
    "all_model_comparison.csv",
    index=False
)


# 21. Display oversampling results
metric_columns = [
    "Model",
    "Accuracy",
    "Precision",
    "Recall",
    "F1_Score",
    "ROC_AUC",
    "Average_Precision"
]

print("\n" + "=" * 70)
print("OVERSAMPLED MODEL PERFORMANCE")
print("=" * 70)

print(
    oversampled_results[
        metric_columns
    ].round(4).to_string(index=False)
)

print("\nResampling Summary:")

print(summary.to_string(index=False))


# 22. Display complete model ranking
print("\nALL MODEL RANKINGS BY F1-SCORE:")

print(
    combined[
        metric_columns
    ].round(4).to_string(index=False)
)


# 23. Generate class distribution chart
ax = summary.set_index("Method")[
    ["Legitimate", "Fraudulent"]
].plot(
    kind="bar",
    figsize=(10, 6),
    color=["steelblue", "tomato"]
)

ax.set_title(
    "Class Distribution Before and After Oversampling"
)

ax.set_ylabel("Number of Transactions")

plt.xticks(rotation=15, ha="right")

plt.tight_layout()

plt.savefig(
    comparison_dir /
    "13_resampling_class_distribution.png",
    dpi=300,
    bbox_inches="tight"
)

plt.close()


# 24. Generate complete F1-score ranking
plt.figure(figsize=(12, 9))

plt.barh(
    combined["Model"],
    combined["F1_Score"],
    color="steelblue"
)

plt.gca().invert_yaxis()

for index, value in enumerate(
    combined["F1_Score"]
):

    plt.text(
        value + 0.005,
        index,
        f"{value:.4f}",
        va="center"
    )

plt.xlim(0, 1)

plt.title("All Models - Validation F1-Score")

plt.xlabel("F1-Score")

plt.tight_layout()

plt.savefig(
    comparison_dir /
    "14_all_models_f1_comparison.png",
    dpi=300,
    bbox_inches="tight"
)

plt.close()


# 25. Generate precision-recall comparison
ax = combined.set_index("Model")[
    ["Precision", "Recall"]
].plot(
    kind="barh",
    figsize=(12, 10),
    color=["steelblue", "tomato"]
)

ax.invert_yaxis()

ax.set_xlim(0, 1)

ax.set_title(
    "All Models - Precision and Recall"
)

ax.set_xlabel("Metric Score")

plt.tight_layout()

plt.savefig(
    comparison_dir /
    "15_all_models_precision_recall.png",
    dpi=300,
    bbox_inches="tight"
)

plt.close()


# 26. Display best current model
best_model = combined.iloc[0]

print("\nBest Current Model by F1-Score:")

print("Model:", best_model["Model"])

print(
    f"F1-Score: "
    f"{best_model['F1_Score']:.4f}"
)

print(
    f"Recall: "
    f"{best_model['Recall']:.4f}"
)

print(
    f"Precision: "
    f"{best_model['Precision']:.4f}"
)


# 27. Completion message
print("\n" + "=" * 70)

print("Oversampling completed successfully!")

print("New Models Trained: 6")

print("Total Models Compared: 14")

print("Comparison Charts Generated: 3")

print("\nReports saved at:")
print(metrics_dir)

print("\nCharts saved at:")
print(comparison_dir)

print("\nValidation dataset remains unchanged.")

print("Test dataset remains untouched.")

print("Final model selection is pending.")
