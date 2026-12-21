from pathlib import Path

import pandas as pd
import matplotlib.pyplot as plt

from scipy.sparse import load_npz
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score
)


ROOT = Path(__file__).resolve().parents[2]

FEATURE_DIR = ROOT / "data/processed/features"
EVALUATION_DIR = ROOT / "artifacts/evaluation"

EVALUATION_DIR.mkdir(parents=True, exist_ok=True)


# Load training data
X_train = load_npz(FEATURE_DIR / "X_train.npz")
y_train = pd.read_csv(
    FEATURE_DIR / "y_train.csv"
).squeeze()


# Create a validation set from training data
X_fit, X_validation, y_fit, y_validation = train_test_split(
    X_train,
    y_train,
    test_size=0.20,
    random_state=42,
    stratify=y_train
)


# Train Random Forest
model = RandomForestClassifier(
    n_estimators=100,
    max_depth=10,
    min_samples_split=20,
    min_samples_leaf=10,
    class_weight="balanced",
    random_state=42,
    n_jobs=-1
)

model.fit(X_fit, y_fit)


# Get churn probabilities
y_prob = model.predict_proba(X_validation)[:, 1]


# Evaluate different thresholds
thresholds = [
    0.20, 0.25, 0.30, 0.35, 0.40,
    0.45, 0.50, 0.55, 0.60, 0.65, 0.70
]

results = []

for threshold in thresholds:

    y_pred = (y_prob >= threshold).astype(int)

    results.append({
        "threshold": threshold,
        "accuracy": accuracy_score(y_validation, y_pred),
        "precision": precision_score(
            y_validation, y_pred, zero_division=0
        ),
        "recall": recall_score(
            y_validation, y_pred, zero_division=0
        ),
        "f1_score": f1_score(
            y_validation, y_pred, zero_division=0
        )
    })


# Create results dataframe
results_df = pd.DataFrame(results)

print("\n========== THRESHOLD COMPARISON ==========\n")
print(results_df.to_string(index=False))


# Save results
results_df.to_csv(
    EVALUATION_DIR / "threshold_comparison.csv",
    index=False
)


# Find threshold with highest F1-score
best_row = results_df.loc[
    results_df["f1_score"].idxmax()
]

print("\n========== BEST THRESHOLD ==========")
print(f"Threshold: {best_row['threshold']:.2f}")
print(f"Accuracy: {best_row['accuracy']:.4f}")
print(f"Precision: {best_row['precision']:.4f}")
print(f"Recall: {best_row['recall']:.4f}")
print(f"F1-score: {best_row['f1_score']:.4f}")


# Plot threshold comparison
plt.figure(figsize=(10, 6))

for metric in ["accuracy", "precision", "recall", "f1_score"]:
    plt.plot(
        results_df["threshold"],
        results_df[metric],
        marker="o",
        label=metric
    )

plt.xlabel("Classification Threshold")
plt.ylabel("Performance Score")
plt.title("Random Forest Threshold Optimization")
plt.legend()
plt.grid(True)
plt.tight_layout()

plt.savefig(
    EVALUATION_DIR / "threshold_optimization.png",
    dpi=300
)

plt.close()

print("\nThreshold comparison CSV saved.")
print("Threshold optimization chart saved.")