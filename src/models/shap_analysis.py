from pathlib import Path

import joblib
import pandas as pd
import shap
import matplotlib.pyplot as plt

from scipy.sparse import load_npz

ROOT = Path(__file__).resolve().parents[2]

FEATURE_DIR = ROOT / "data/processed/features"
MODEL_PATH = ROOT / "artifacts/models/random_forest_model.joblib"
OUTPUT_DIR = ROOT / "artifacts/explainability"

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

# Load trained model and test data
model = joblib.load(MODEL_PATH)
X_test = load_npz(FEATURE_DIR / "X_test.npz")

# Get feature names from fitted preprocessor
preprocessor = joblib.load(
    ROOT / "artifacts/preprocessing/preprocessor.joblib"
)

feature_names = preprocessor.get_feature_names_out()

# Sample data to keep SHAP computation manageable
X_sample = X_test[:200].toarray()

# Explain model predictions
explainer = shap.TreeExplainer(model)
shap_values = explainer.shap_values(X_sample)

# Global feature importance
shap.summary_plot(
    shap_values,
    X_sample,
    feature_names=feature_names,
    show=False
)

plt.tight_layout()
plt.savefig(OUTPUT_DIR / "shap_summary.png", bbox_inches="tight")
plt.close()

print("SHAP analysis completed!")
print(f"Output saved to: {OUTPUT_DIR}")