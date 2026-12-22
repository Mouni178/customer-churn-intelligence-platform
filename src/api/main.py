from pathlib import Path
import numpy as np
import shap
import joblib
import pandas as pd

from fastapi import FastAPI, HTTPException

from src.api.database import (
    create_table,
    save_prediction,
    get_prediction_history
)

from src.api.schemas import CustomerData


# Initialize prediction history database
create_table()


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


# Customer churn prediction
@app.post("/predict")
def predict_churn(customer: CustomerData):

    try:
        customer_df = pd.DataFrame([customer.model_dump()])

        processed_data = preprocessor.transform(customer_df)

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

        # Business recommendations
        recommendations = {
            "HIGH": "Prioritize this customer for retention outreach.",
            "MEDIUM": "Monitor customer engagement and offer suitable support.",
            "LOW": "Continue regular customer engagement."
        }

        recommendation = recommendations[risk]

        # Save prediction in SQLite database
        save_prediction(
            churn_probability=probability,
            risk_category=risk,
            recommendation=recommendation
        )

        return {
            "churn_probability": round(probability, 4),
            "risk_category": risk,
            "recommendation": recommendation,
            "history_saved": True
        }

    except Exception as error:
        raise HTTPException(
            status_code=500,
            detail=f"Prediction failed: {str(error)}"
        )


# Customer prediction explanation using SHAP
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


# Retrieve prediction history
@app.get("/history")
def prediction_history():

    try:
        records = get_prediction_history()

        history = []

        for record in records:
            history.append({
                "id": record[0],
                "prediction_date": record[1],
                "churn_probability": record[2],
                "risk_category": record[3],
                "recommendation": record[4]
            })

        return {
            "total_predictions": len(history),
            "history": history
        }

    except Exception as error:
        raise HTTPException(
            status_code=500,
            detail=f"Could not retrieve prediction history: {str(error)}"
        )