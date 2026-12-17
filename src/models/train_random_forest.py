from pathlib import Path

import joblib
import pandas as pd
import matplotlib.pyplot as plt

from scipy.sparse import load_npz
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    confusion_matrix,
    ConfusionMatrixDisplay,
    roc_curve
)


ROOT = Path(__file__).resolve().parents[2]

FEATURE_DIR = ROOT / "data/processed/features"

X_train = load_npz(FEATURE_DIR / "X_train.npz")
X_test = load_npz(FEATURE_DIR / "X_test.npz")

y_train = pd.read_csv(FEATURE_DIR / "y_train.csv").squeeze()
y_test = pd.read_csv(FEATURE_DIR / "y_test.csv").squeeze()


# Initialize Random Forest
model = RandomForestClassifier(
    n_estimators=100,
    max_depth=10,
    min_samples_split=20,
    min_samples_leaf=10,
    class_weight="balanced",
    random_state=42,
    n_jobs=-1
)

# Train
model.fit(X_train, y_train)

# Predictions
y_pred = model.predict(X_test)
y_prob = model.predict_proba(X_test)[:, 1]


# Evaluation
metrics = {
    "model": "Random Forest",
    "accuracy": accuracy_score(y_test, y_pred),
    "precision": precision_score(y_test, y_pred, zero_division=0),
    "recall": recall_score(y_test, y_pred, zero_division=0),
    "f1_score": f1_score(y_test, y_pred, zero_division=0),
    "roc_auc": roc_auc_score(y_test, y_prob)
}

print("\nRandom Forest Evaluation")

for metric, value in metrics.items():
    print(f"{metric}: {value}")


# Save model
model_dir = ROOT / "artifacts/models"
model_dir.mkdir(parents=True, exist_ok=True)

joblib.dump(model, model_dir / "random_forest.joblib")


# Save metrics
evaluation_dir = ROOT / "artifacts/evaluation"
evaluation_dir.mkdir(parents=True, exist_ok=True)

pd.DataFrame([metrics]).to_csv(
    evaluation_dir / "random_forest_metrics.csv",
    index=False
)


# Confusion Matrix
cm = confusion_matrix(y_test, y_pred)

ConfusionMatrixDisplay(
    confusion_matrix=cm,
    display_labels=["No Churn", "Churn"]
).plot()

plt.title("Random Forest - Confusion Matrix")
plt.tight_layout()

plt.savefig(
    evaluation_dir / "random_forest_confusion_matrix.png"
)
plt.close()


# ROC Curve
fpr, tpr, thresholds = roc_curve(y_test, y_prob)

plt.figure(figsize=(8, 6))
plt.plot(fpr, tpr, label=f"ROC-AUC = {metrics['roc_auc']:.3f}")
plt.plot([0, 1], [0, 1], linestyle="--")

plt.xlabel("False Positive Rate")
plt.ylabel("True Positive Rate")
plt.title("Random Forest - ROC Curve")
plt.legend()
plt.tight_layout()

plt.savefig(
    evaluation_dir / "random_forest_roc_curve.png"
)
plt.close()


print("\nRandom Forest training completed!")