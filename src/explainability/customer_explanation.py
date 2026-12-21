from pathlib import Path

import joblib
import pandas as pd
import shap

from scipy.sparse import load_npz

ROOT = Path(__file__).resolve().parents[2]

FEATURE_DIR = ROOT / "data/processed/features"
MODEL_PATH = ROOT / "artifacts/models/random_forest.joblib"
PREPROCESSOR_PATH = ROOT / "artifacts/preprocessing/preprocessor.joblib"

# Load model and preprocessor
model = joblib.load(MODEL_PATH)
preprocessor = joblib.load(PREPROCESSOR_PATH)

# Load test data
X_test = load_npz(FEATURE_DIR / "X_test.npz")

# Select one customer
customer = X_test[0:1].toarray()

# Predict churn probability
probability = model.predict_proba(customer)[0][1]

print("\nCUSTOMER CHURN ANALYSIS")
print("----------------------")
print(f"Churn Probability: {probability:.2%}")

# Risk classification
if probability >= 0.70:
    risk = "HIGH"
elif probability >= 0.40:
    risk = "MEDIUM"
else:
    risk = "LOW"

print(f"Churn Risk: {risk}")

# SHAP explanation
explainer = shap.TreeExplainer(model)
shap_values = explainer.shap_values(customer)

# Handle binary classification output
if isinstance(shap_values, list):
    values = shap_values[1][0]
elif len(shap_values.shape) == 3:
    values = shap_values[0, :, 1]
else:
    values = shap_values[0]

feature_names = preprocessor.get_feature_names_out()

explanation = pd.DataFrame({
    "Feature": feature_names,
    "SHAP Value": values
})

explanation["Absolute Impact"] = explanation["SHAP Value"].abs()

explanation = explanation.sort_values(
    by="Absolute Impact",
    ascending=False
)

print("\nTOP 5 FACTORS INFLUENCING THIS CUSTOMER")
print(explanation.head(5).to_string(index=False))