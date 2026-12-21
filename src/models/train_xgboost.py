from pathlib import Path

import joblib
import pandas as pd
import matplotlib.pyplot as plt

from scipy.sparse import load_npz
from xgboost import XGBClassifier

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

# Load datasets
X_train = load_npz(FEATURE_DIR / "X_train.npz")
X_test = load_npz(FEATURE_DIR / "X_test.npz")

y_train = pd.read_csv(FEATURE_DIR / "y_train.csv").squeeze()
y_test = pd.read_csv(FEATURE_DIR / "y_test.csv").squeeze()

# Initialize XGBoost
model = XGBClassifier(
    n_estimators=200,
    max_depth=4,
    learning_rate=0.05,
    subsample=0.8,
    colsample_bytree=0.8,
    eval_metric="logloss",
    random_state=42,
    n_jobs=-1
)

# Train
model.fit(X_train, y_train)

# Predict
y_pred = model.predict(X_test)
y_prob = model.predict_proba(X_test)[:, 1]

# Evaluate
metrics = {
    "model": "XGBoost",
    "accuracy": accuracy_score(y_test, y_pred),
    "precision": precision_score(y_test, y_pred, zero_division=0),
    "recall": recall_score(y_test, y_pred, zero_division=0),
    "f1_score": f1_score(y_test, y_pred, zero_division=0),
    "roc_auc": roc_auc_score(y_test, y_prob)
}

print("\nXGBoost Evaluation")
for key, value in metrics.items():
    print(f"{key}: {value}")

# Save model
MODEL_DIR = ROOT / "artifacts/models"
MODEL_DIR.mkdir(parents=True, exist_ok=True)

joblib.dump(model, MODEL_DIR / "xgboost_model.joblib")

# Save metrics
EVAL_DIR = ROOT / "artifacts/evaluation"
EVAL_DIR.mkdir(parents=True, exist_ok=True)

pd.DataFrame([metrics]).to_csv(
    EVAL_DIR / "xgboost_metrics.csv",
    index=False
)

# Confusion matrix
cm = confusion_matrix(y_test, y_pred)

ConfusionMatrixDisplay(
    confusion_matrix=cm,
    display_labels=["Not Churned", "Churned"]
).plot()

plt.title("XGBoost Confusion Matrix")
plt.tight_layout()
plt.savefig(EVAL_DIR / "xgboost_confusion_matrix.png")
plt.close()

# ROC curve
fpr, tpr, thresholds = roc_curve(y_test, y_prob)

plt.figure()
plt.plot(fpr, tpr, label=f"XGBoost AUC = {metrics['roc_auc']:.3f}")
plt.plot([0, 1], [0, 1], linestyle="--")

plt.xlabel("False Positive Rate")
plt.ylabel("True Positive Rate")
plt.title("XGBoost ROC Curve")
plt.legend()
plt.tight_layout()

plt.savefig(EVAL_DIR / "xgboost_roc_curve.png")
plt.close()

print("\nXGBoost training completed successfully!")