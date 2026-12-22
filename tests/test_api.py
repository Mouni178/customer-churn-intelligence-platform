from fastapi.testclient import TestClient

from src.api.main import app

client = TestClient(app)


# Sample customer data
CUSTOMER_DATA = {
    "gender": "Female",
    "SeniorCitizen": 0,
    "Partner": "Yes",
    "Dependents": "No",
    "tenure": 12,
    "PhoneService": "Yes",
    "MultipleLines": "No",
    "InternetService": "DSL",
    "OnlineSecurity": "No",
    "OnlineBackup": "Yes",
    "DeviceProtection": "No",
    "TechSupport": "No",
    "StreamingTV": "No",
    "StreamingMovies": "No",
    "Contract": "Month-to-month",
    "PaperlessBilling": "Yes",
    "PaymentMethod": "Electronic check",
    "MonthlyCharges": 65.5,
    "TotalCharges": 786.0
}


def test_home_endpoint():

    response = client.get("/")

    assert response.status_code == 200


def test_health_endpoint():

    response = client.get("/health")

    assert response.status_code == 200

    data = response.json()

    assert data["status"] == "healthy"


def test_prediction_endpoint():

    response = client.post(
        "/predict",
        json=CUSTOMER_DATA
    )

    assert response.status_code == 200

    data = response.json()

    assert "churn_probability" in data
    assert "risk_category" in data
    assert "recommendation" in data

    assert 0 <= data["churn_probability"] <= 1

    assert data["risk_category"] in [
        "LOW",
        "MEDIUM",
        "HIGH"
    ]


def test_explanation_endpoint():

    response = client.post(
        "/explain",
        json=CUSTOMER_DATA
    )

    assert response.status_code == 200

    data = response.json()

    assert "top_factors" in data

    assert len(data["top_factors"]) > 0


def test_invalid_customer_data():

    invalid_data = CUSTOMER_DATA.copy()

    invalid_data["tenure"] = -10

    response = client.post(
        "/predict",
        json=invalid_data
    )

    assert response.status_code == 422
def test_prediction_history_endpoint():

    response = client.get("/history")

    assert response.status_code == 200

    data = response.json()

    assert "total_predictions" in data
    assert "history" in data
    assert isinstance(data["history"], list)