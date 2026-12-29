
import pandas as pd
import joblib
import time

import matplotlib
matplotlib.use("Agg")

import matplotlib.pyplot as plt

from sklearn.tree import (
    DecisionTreeClassifier,
    plot_tree
)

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
print("\nFraudShield AI - Decision Tree")
print("-" * 50)

print("\nTraining Dataset:", X_train.shape)
print("Validation Dataset:", X_val.shape)


# 4. Create Decision Tree model
model = DecisionTreeClassifier(
    criterion="gini",
    max_depth=None,
    min_samples_split=2,
    min_samples_leaf=1,
    class_weight=None,
    random_state=RANDOM_STATE
)


# 5. Display model configuration
print("\nModel Configuration:")

for parameter, value in model.get_params().items():
    print(f"{parameter}: {value}")


# 6. Train the model
print("\nTraining Decision Tree...")

start_time = time.perf_counter()

model.fit(X_train, y_train)

training_time = time.perf_counter() - start_time

print("Training completed successfully!")

print(f"Training Time: {training_time:.4f} seconds")

print("Tree Depth:", model.get_depth())

print("Number of Leaves:", model.get_n_leaves())

print("Total Nodes:", model.tree_.node_count)


# 7. Generate training predictions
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


# 8. Generate validation predictions
y_pred = model.predict(X_val)

fraud_index = list(model.classes_).index(1)

y_score = model.predict_proba(X_val)[:, fraud_index]


# 9. Display prediction distribution
print("\nValidation Prediction Distribution:")

print(
    pd.Series(y_pred)
    .value_counts()
    .sort_index()
)


# 10. Evaluate the model
results = evaluate_model(
    model_name="Decision Tree",
    y_true=y_val,
    y_pred=y_pred,
    y_score=y_score,
    dataset_name="validation"
)


# 11. Compare training and validation performance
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


# 12. Calculate feature importance
importance = pd.DataFrame({
    "Feature": X_train.columns,
    "Importance": model.feature_importances_
})

importance = importance.sort_values(
    by="Importance",
    ascending=False
)

print("\nDecision Tree Feature Importance:")

print(
    importance.round(4).to_string(index=False)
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


# 14. Save feature importance
importance_path = (
    metrics_dir /
    "decision_tree_feature_importance.csv"
)

importance.to_csv(
    importance_path,
    index=False
)


# 15. Save training-validation comparison
comparison = pd.DataFrame([{
    "Model": "Decision Tree",
    "Training_Accuracy": train_accuracy,
    "Validation_Accuracy": results["Accuracy"],
    "Training_F1": train_f1,
    "Validation_F1": results["F1_Score"],
    "Accuracy_Gap": accuracy_gap,
    "F1_Gap": f1_gap,
    "Tree_Depth": model.get_depth(),
    "Number_of_Leaves": model.get_n_leaves(),
    "Training_Time_Seconds": training_time
}])

comparison.to_csv(
    metrics_dir /
    "decision_tree_overfitting_analysis.csv",
    index=False
)


# 16. Generate feature importance chart
top_features = importance.head(10)

plt.figure(figsize=(10, 6))

plt.barh(
    top_features["Feature"],
    top_features["Importance"],
    color="#2E86AB"
)

plt.gca().invert_yaxis()

plt.title("Decision Tree - Top 10 Feature Importances")

plt.xlabel("Feature Importance")

plt.tight_layout()

plt.savefig(
    model_figures_dir /
    "decision_tree_feature_importance.png",
    dpi=300,
    bbox_inches="tight"
)

plt.close()


# 17. Visualize the first three levels
plt.figure(figsize=(24, 12))

plot_tree(
    model,
    feature_names=list(X_train.columns),
    class_names=["Legitimate", "Fraudulent"],
    filled=True,
    rounded=True,
    max_depth=3,
    fontsize=9
)

plt.title(
    "Decision Tree - Visualization Through Depth 3"
)

plt.tight_layout()

plt.savefig(
    model_figures_dir /
    "decision_tree_structure.png",
    dpi=200,
    bbox_inches="tight"
)

plt.close()


# 18. Save trained model
ARTIFACTS_DIR.mkdir(
    parents=True,
    exist_ok=True
)

model_path = (
    ARTIFACTS_DIR /
    "decision_tree_model.joblib"
)

joblib.dump(model, model_path)


# 19. Display completion message
print("\n" + "-" * 50)

print("Decision Tree completed successfully!")

print("\nModel saved at:")
print(model_path)

print("\nFeature importance saved at:")
print(importance_path)

print("\nVisualizations saved at:")
print(model_figures_dir)
