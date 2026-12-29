
import pandas as pd
import joblib
import time

import matplotlib
matplotlib.use("Agg")

import matplotlib.pyplot as plt

from sklearn.ensemble import RandomForestClassifier

from sklearn.metrics import (
    accuracy_score,
    f1_score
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
print("\nFraudShield AI - Random Forest")
print("-" * 50)

print("\nTraining Dataset:", X_train.shape)
print("Validation Dataset:", X_val.shape)

print("\nTraining Class Distribution:")
print(y_train.value_counts().sort_index())


# 4. Create Random Forest model
model = RandomForestClassifier(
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


# 5. Display model configuration
print("\nModel Configuration:")

for parameter, value in model.get_params().items():
    print(f"{parameter}: {value}")


# 6. Train the model
print("\nTraining Random Forest...")

start_time = time.perf_counter()

model.fit(X_train, y_train)

training_time = time.perf_counter() - start_time

print("Training completed successfully!")

print(f"Training Time: {training_time:.4f} seconds")

print("Number of Trees:", len(model.estimators_))


# 7. Analyze individual tree complexity
tree_depths = [
    tree.get_depth()
    for tree in model.estimators_
]

tree_leaves = [
    tree.get_n_leaves()
    for tree in model.estimators_
]

average_depth = (
    sum(tree_depths) / len(tree_depths)
)

average_leaves = (
    sum(tree_leaves) / len(tree_leaves)
)

print("\nForest Structure:")

print(f"Average Tree Depth: {average_depth:.2f}")

print("Maximum Tree Depth:", max(tree_depths))

print("Minimum Tree Depth:", min(tree_depths))

print(f"Average Leaves per Tree: {average_leaves:.2f}")


# 8. Generate training predictions
y_train_pred = model.predict(X_train)

train_accuracy = accuracy_score(
    y_train,
    y_train_pred
)

train_f1 = f1_score(
    y_train,
    y_train_pred,
    zero_division=0
)


# 9. Generate validation predictions
y_pred = model.predict(X_val)

fraud_index = list(model.classes_).index(1)

y_score = model.predict_proba(X_val)[:, fraud_index]


# 10. Display prediction distribution
print("\nValidation Prediction Distribution:")

print(
    pd.Series(y_pred)
    .value_counts()
    .sort_index()
)


# 11. Evaluate the model
results = evaluate_model(
    model_name="Random Forest",
    y_true=y_val,
    y_pred=y_pred,
    y_score=y_score,
    dataset_name="validation"
)


# 12. Analyze overfitting
print("\nOverfitting Analysis:")

print(f"Training Accuracy:   {train_accuracy:.4f}")

print(
    f"Validation Accuracy: "
    f"{results['Accuracy']:.4f}"
)

print(f"Training F1-Score:   {train_f1:.4f}")

print(
    f"Validation F1-Score: "
    f"{results['F1_Score']:.4f}"
)

accuracy_gap = (
    train_accuracy - results["Accuracy"]
)

f1_gap = (
    train_f1 - results["F1_Score"]
)

print(f"Accuracy Gap: {accuracy_gap:.4f}")

print(f"F1-Score Gap: {f1_gap:.4f}")


# 13. Calculate feature importance
importance = pd.DataFrame({
    "Feature": X_train.columns,
    "Importance": model.feature_importances_
})

importance = importance.sort_values(
    by="Importance",
    ascending=False
)

print("\nRandom Forest Feature Importance:")

print(
    importance.round(4).to_string(index=False)
)


# 14. Create output directories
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


# 15. Save feature importance
importance_path = (
    metrics_dir /
    "random_forest_feature_importance.csv"
)

importance.to_csv(
    importance_path,
    index=False
)


# 16. Save overfitting analysis
comparison = pd.DataFrame([{
    "Model": "Random Forest",
    "Training_Accuracy": train_accuracy,
    "Validation_Accuracy": results["Accuracy"],
    "Training_F1": train_f1,
    "Validation_F1": results["F1_Score"],
    "Accuracy_Gap": accuracy_gap,
    "F1_Gap": f1_gap,
    "Number_of_Trees": len(model.estimators_),
    "Average_Tree_Depth": average_depth,
    "Average_Leaves": average_leaves,
    "Training_Time_Seconds": training_time
}])

comparison.to_csv(
    metrics_dir /
    "random_forest_overfitting_analysis.csv",
    index=False
)


# 17. Generate feature importance chart
top_features = importance.head(10)

plt.figure(figsize=(10, 6))

plt.barh(
    top_features["Feature"],
    top_features["Importance"],
    color="#2E86AB"
)

plt.gca().invert_yaxis()

plt.title(
    "Random Forest - Top 10 Feature Importances"
)

plt.xlabel("Feature Importance")

plt.tight_layout()

plt.savefig(
    model_figures_dir /
    "random_forest_feature_importance.png",
    dpi=300,
    bbox_inches="tight"
)

plt.close()


# 18. Generate tree depth distribution chart
plt.figure(figsize=(9, 6))

plt.hist(
    tree_depths,
    bins=15,
    color="#2E86AB",
    edgecolor="black"
)

plt.axvline(
    average_depth,
    color="red",
    linestyle="--",
    label=f"Average Depth = {average_depth:.2f}"
)

plt.title("Random Forest - Tree Depth Distribution")

plt.xlabel("Tree Depth")
plt.ylabel("Number of Trees")

plt.legend()
plt.tight_layout()

plt.savefig(
    model_figures_dir /
    "random_forest_tree_depth_distribution.png",
    dpi=300,
    bbox_inches="tight"
)

plt.close()


# 19. Save trained model
ARTIFACTS_DIR.mkdir(
    parents=True,
    exist_ok=True
)

model_path = (
    ARTIFACTS_DIR /
    "random_forest_model.joblib"
)

joblib.dump(model, model_path)


# 20. Display completion message
print("\n" + "-" * 50)

print("Random Forest completed successfully!")

print("\nModel saved at:")
print(model_path)

print("\nFeature importance saved at:")
print(importance_path)

print("\nVisualizations saved at:")
print(model_figures_dir)
