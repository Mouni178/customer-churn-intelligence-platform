from pathlib import Path
import numpy as np
import shap
import joblib
import pandas as pd

from fastapi import FastAPI, HTTPException

from src.api.schemas import CustomerData


# Project paths
ROOT = Path(__file__).resolve().parents[2]

MODEL_PATH = ROOT / "artifacts/models/random_forest.joblib"
PREPROCESSOR_PATH = ROOT / "artifacts/preprocessing/preprocessor.joblib"


# Load trained model and preprocessor
model = joblib.load(MODEL_PATH)
preprocessor = joblib.load(PREPROCESSOR_PATH)


# Initialize FastAPI
app = FastAPI(
    title="Customer Churn Intelligence API",
    description="AI-powered customer churn prediction system",
    version="1.0.0"
)


@app.get("/")
def home():
    return {
        "message": "Customer Churn Intelligence API is running!"
    }


@app.get("/health")
def health():
    return {
        "status": "healthy",
        "model": "Random Forest"
    }


@app.post("/predict")
def predict_churn(customer: CustomerData):

    try:
        # Convert customer input into DataFrame
        customer_df = pd.DataFrame([customer.model_dump()])

        # Apply trained preprocessing pipeline
        processed_data = preprocessor.transform(customer_df)

        # Predict churn probability
        probability = float(
            model.predict_proba(processed_data)[0][1]
        )

        # Determine risk category
        if probability >= 0.70:
            risk = "HIGH"
        elif probability >= 0.40:
            risk = "MEDIUM"
        else:
            risk = "LOW"

        # Business recommendation
        recommendations = {
            "HIGH": "Prioritize this customer for retention outreach.",
            "MEDIUM": "Monitor customer engagement and offer suitable support.",
            "LOW": "Continue regular customer engagement."
        }

        return {
            "churn_probability": round(probability, 4),
            "risk_category": risk,
            "recommendation": recommendations[risk]
        }

    except Exception as error:
        raise HTTPException(
            status_code=500,
            detail=f"Prediction failed: {str(error)}"
        )
@app.post("/explain")
def explain_customer(customer: CustomerData):

    try:
        customer_df = pd.DataFrame([customer.model_dump()])

        processed_data = preprocessor.transform(customer_df)

        explainer = shap.TreeExplainer(model)

        shap_values = explainer.shap_values(processed_data)

        if isinstance(shap_values, list):
            values = shap_values[1][0]

        elif len(shap_values.shape) == 3:
            values = shap_values[0, :, 1]

        else:
            values = shap_values[0]

        feature_names = preprocessor.get_feature_names_out()

        explanation = pd.DataFrame({
            "feature": feature_names,
            "shap_value": values
        })

        explanation["impact"] = explanation["shap_value"].abs()

        explanation = explanation.sort_values(
            by="impact",
            ascending=False
        ).head(5)

        return {
            "top_factors": explanation.to_dict(orient="records")
        }

    except Exception as error:
        raise HTTPException(
            status_code=500,
            detail=f"Explanation failed: {str(error)}"
        )