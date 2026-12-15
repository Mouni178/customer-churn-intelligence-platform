import os
import joblib
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from scipy.sparse import load_npz

from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    confusion_matrix,
    classification_report,
    ConfusionMatrixDisplay,
    RocCurveDisplay
)


# ==========================================
# 1. PROJECT PATHS
# ==========================================

from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]

DATA_DIR = PROJECT_ROOT / "data" / "processed" / "features"

MODEL_DIR = PROJECT_ROOT / "artifacts" / "models"

RESULT_DIR = PROJECT_ROOT / "artifacts" / "evaluation"

os.makedirs(MODEL_DIR, exist_ok=True)
os.makedirs(RESULT_DIR, exist_ok=True)


# ==========================================
# 2. LOAD TRAINING AND TESTING DATA
# ==========================================

print("\nLoading processed datasets...")

X_train = load_npz(DATA_DIR / "X_train.npz")
X_test = load_npz(DATA_DIR / "X_test.npz")

y_train = pd.read_csv(DATA_DIR / "y_train.csv").squeeze()
y_test = pd.read_csv(DATA_DIR / "y_test.csv").squeeze()

print("Training data:", X_train.shape)
print("Testing data:", X_test.shape)


# ==========================================
# 3. INITIALIZE LOGISTIC REGRESSION
# ==========================================

print("\nInitializing Logistic Regression...")

model = LogisticRegression(
    max_iter=1000,
    class_weight="balanced",
    random_state=42
)


# ==========================================
# 4. TRAIN THE MODEL
# ==========================================

print("\nTraining model...")

model.fit(X_train, y_train)

print("Model training completed!")


# ==========================================
# 5. MAKE PREDICTIONS
# ==========================================

print("\nGenerating predictions...")

y_pred = model.predict(X_test)

y_probability = model.predict_proba(X_test)[:, 1]


# ==========================================
# 6. EVALUATE MODEL
# ==========================================

accuracy = accuracy_score(y_test, y_pred)

precision = precision_score(
    y_test,
    y_pred,
    zero_division=0
)

recall = recall_score(
    y_test,
    y_pred,
    zero_division=0
)

f1 = f1_score(
    y_test,
    y_pred,
    zero_division=0
)

roc_auc = roc_auc_score(
    y_test,
    y_probability
)


# ==========================================
# 7. DISPLAY RESULTS
# ==========================================

print("\n========== MODEL PERFORMANCE ==========")

print(f"Accuracy:  {accuracy:.4f}")
print(f"Precision: {precision:.4f}")
print(f"Recall:    {recall:.4f}")
print(f"F1 Score:  {f1:.4f}")
print(f"ROC-AUC:   {roc_auc:.4f}")

print("\nClassification Report:")

print(
    classification_report(
        y_test,
        y_pred,
        target_names=["No Churn", "Churn"],
        zero_division=0
    )
)


# ==========================================
# 8. CONFUSION MATRIX
# ==========================================

cm = confusion_matrix(y_test, y_pred)

display = ConfusionMatrixDisplay(
    confusion_matrix=cm,
    display_labels=["No Churn", "Churn"]
)

display.plot()

plt.title("Logistic Regression - Confusion Matrix")

plt.tight_layout()

plt.savefig(
    RESULT_DIR / "logistic_regression_confusion_matrix.png"
)

plt.close()


# ==========================================
# 9. ROC CURVE
# ==========================================

RocCurveDisplay.from_predictions(
    y_test,
    y_probability
)

plt.title("Logistic Regression - ROC Curve")

plt.tight_layout()

plt.savefig(
    RESULT_DIR / "logistic_regression_roc_curve.png"
)

plt.close()


# ==========================================
# 10. SAVE MODEL
# ==========================================

joblib.dump(
    model,
    MODEL_DIR / "logistic_regression.joblib"
)


# ==========================================
# 11. SAVE EVALUATION METRICS
# ==========================================

metrics = {
    "model": "Logistic Regression",
    "accuracy": accuracy,
    "precision": precision,
    "recall": recall,
    "f1_score": f1,
    "roc_auc": roc_auc
}

metrics_df = pd.DataFrame([metrics])

metrics_df.to_csv(
    RESULT_DIR / "logistic_regression_metrics.csv",
    index=False
)


# ==========================================
# 12. COMPLETION
# ==========================================

print("\nModel saved successfully!")

print("\nEvaluation results saved successfully!")

print("\nLogistic Regression pipeline completed!")