from pathlib import Path

import joblib
import pandas as pd

from scipy.sparse import load_npz
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score
)

ROOT = Path(__file__).resolve().parents[2]

FEATURE_DIR = ROOT / "data/processed/features"
MODEL_DIR = ROOT / "artifacts/models"
EVALUATION_DIR = ROOT / "artifacts/evaluation"

EVALUATION_DIR.mkdir(parents=True, exist_ok=True)

# Load training and original test data
X_train = load_npz(FEATURE_DIR / "X_train.npz")
X_test = load_npz(FEATURE_DIR / "X_test.npz")

y_train = pd.read_csv(
    FEATURE_DIR / "y_train.csv"
).squeeze()

y_test = pd.read_csv(
    FEATURE_DIR / "y_test.csv"
).squeeze()

# Train Random Forest on the complete training dataset
model = RandomForestClassifier(
    n_estimators=100,
    max_depth=10,
    min_samples_split=20,
    min_samples_leaf=10,
    class_weight="balanced",
    random_state=42,
    n_jobs=-1
)

model.fit(X_train, y_train)

# Predict churn probabilities on the original test dataset
y_prob = model.predict_proba(X_test)[:, 1]

# Compare thresholds
thresholds = [0.50, 0.65]

results = []

for threshold in thresholds:

    y_pred = (y_prob >= threshold).astype(int)

    results.append({
        "threshold": threshold,
        "accuracy": accuracy_score(y_test, y_pred),
        "precision": precision_score(
            y_test, y_pred, zero_division=0
        ),
        "recall": recall_score(
            y_test, y_pred, zero_division=0
        ),
        "f1_score": f1_score(
            y_test, y_pred, zero_division=0
        )
    })

results_df = pd.DataFrame(results)

print("\nFINAL THRESHOLD EVALUATION")
print(results_df.to_string(index=False))

# Save results
results_df.to_csv(
    EVALUATION_DIR / "final_threshold_evaluation.csv",
    index=False
)

# Save the retrained model
joblib.dump(
    model,
    MODEL_DIR / "random_forest.joblib"
)

print("\nResults saved successfully.")
print("Random Forest model retrained and saved.")