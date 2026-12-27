# Customer Churn Intelligence & Retention Platform

An end-to-end machine learning application that predicts customer churn, explains individual predictions using SHAP, tracks customer risk, and provides actionable business insights to support customer retention.

The platform currently implements a complete telecom customer churn workflow using the IBM Telco Customer Churn dataset.

## Project Overview

Customer churn is a major challenge for subscription-based businesses. This project uses machine learning to identify customers who may discontinue a service.

<<<<<<< HEAD
The platform implements a complete **Telecom Customer Churn** workflow using the IBM Telco Customer Churn dataset.
=======
The application combines:
>>>>>>> f02f75d4780a1086bc15ad70d263247f7ee3af7b

- Data preprocessing and exploratory data analysis.
- Machine learning model development and evaluation.
- Explainable AI using SHAP.
- Customer churn probability and risk classification.
- Business intelligence dashboards.
- REST API development using FastAPI.
- Prediction history management using SQLite.
- Docker-based API execution.

## Key Features

### 1. Data Analysis and Preprocessing
- Data inspection and quality checks.
- Missing-value handling and duplicate removal.
- Exploratory Data Analysis (EDA).
- Categorical encoding and numerical scaling.
- Stratified train-test splitting.
- Training-only preprocessing to prevent data leakage.

### 2. Machine Learning Models

Four algorithms are implemented and evaluated:

- Logistic Regression
- Decision Tree
- Random Forest
- XGBoost

Evaluation metrics:
- Accuracy
- Precision
- Recall
- F1-score
- ROC-AUC

### 3. Explainable AI

SHAP (SHapley Additive exPlanations) is used to:
- Understand global feature importance.
- Explain individual customer predictions.
- Identify factors influencing churn predictions.

### 4. Customer Risk Prediction

Customers are classified into three risk categories:

- **LOW:** Predicted churn probability below 40%.
- **MEDIUM:** Predicted churn probability from 40% to below 70%.
- **HIGH:** Predicted churn probability of 70% or above.

The application also provides retention recommendations based on the predicted risk category.

### 5. Business Intelligence Dashboard

The Streamlit dashboard provides:
- Total customer count.
- Churned and retained customer counts.
- Overall churn rate.
- Churn analysis by contract type.
- Churn analysis by payment method.
- Churn analysis by internet service.
- Customer tenure analysis.
- Prediction history and risk distribution.

### 6. REST API

Built using FastAPI.

| Endpoint | Method | Description |
|---|---|---|
| `/` | GET | API welcome message |
| `/health` | GET | API health status |
| `/predict` | POST | Predict customer churn |
| `/explain` | POST | Explain an individual prediction |
| `/history` | GET | Retrieve prediction history |

Interactive API documentation is available through Swagger UI at `/docs`.

### 7. Prediction History

SQLite stores prediction records, including:
- Prediction ID.
- Prediction date.
- Churn probability.
- Risk category.
- Retention recommendation.

### 8. Docker Support

The FastAPI backend is containerized using Docker.

The Docker image has been built and tested locally. API health checks, prediction requests, and prediction history retrieval have been verified inside the container.

Docker currently provides the API backend; the Streamlit dashboard is run separately.

---

## Model Performance

The following results were obtained on the telecom test dataset.

| Model | Accuracy | Precision | Recall | F1-score | ROC-AUC |
|---|---:|---:|---:|---:|---:|
| Logistic Regression | 73.81% | 50.43% | 78.34% | 61.36% | 84.16% |
| Decision Tree | 75.51% | 52.70% | 75.67% | 62.13% | 83.20% |
| Random Forest | 75.51% | 52.57% | 79.69% | 63.34% | 84.20% |
| XGBoost | 80.27% | 66.00% | 52.94% | 58.75% | 84.38% |

**Model selection:** Random Forest is used by the current application because it achieved the highest recall and F1-score among the evaluated models.

XGBoost achieved the highest accuracy, precision, and ROC-AUC. The choice of model depends on business priorities and the relative costs of missed churners and unnecessary retention outreach.

## Business Insights

Analysis of the telecom dataset identified several customer segments with higher observed churn rates.

| Customer Segment | Churn Rate |
|---|---:|
| Month-to-month contracts | 42.71% |
| Electronic check payments | 45.29% |
| Fiber optic internet | 41.89% |
| Tenure of 0–12 months | 47.44% |

These results represent statistical associations in the dataset, not proof of causation.

Potential business actions include improving new-customer onboarding, investigating payment experience, and monitoring customer satisfaction.

---

## Technology Stack

| Category | Technologies |
|---|---|
| Programming | Python |
| Data Processing | Pandas, NumPy |
| Visualization | Matplotlib, Seaborn, Plotly |
| Machine Learning | Scikit-learn, XGBoost |
| Explainable AI | SHAP |
| API Development | FastAPI, Pydantic |
| Frontend | Streamlit |
| Database | SQLite |
| Model Persistence | Joblib |
| Containerization | Docker |
| Testing | Pytest |
| Version Control | Git, GitHub |

## Project Structure

```text
customer-churn-intelligence-platform/
│
├── app/
│   └── streamlit_app.py
│
├── data/
│   ├── raw/
│   └── processed/
│
├── artifacts/
│   ├── eda/
│   ├── models/
│   ├── preprocessing/
│   ├── explainability/
│   ├── evaluation/
│   └── business_insights/
│
├── src/
│   ├── analytics/
│   ├── api/
│   ├── data/
│   ├── evaluation/
│   ├── explainability/
│   ├── features/
│   └── models/
│
├── tests/
│   ├── test_api.py
│   └── test_database.py
│
├── .dockerignore
├── .gitignore
├── Dockerfile
├── requirements.txt
└── README.md
```

## Installation and Setup

### Prerequisites

- Python 3.14
- Git
- Docker Desktop (for containerized execution)

### 1. Clone the Repository

```bash
git clone https://github.com/Mouni178/customer-churn-intelligence-platform.git

cd customer-churn-intelligence-platform
```

### 2. Create a Virtual Environment

```bash
python -m venv .venv
```

Activate on Windows:

```powershell
.venv\Scripts\Activate.ps1
```

### 3. Install Dependencies

```bash
<<<<<<< HEAD
python -m pip install -r requirements.txt
=======
python -m pip install --upgrade pip

pip install -r requirements.txt
>>>>>>> f02f75d4780a1086bc15ad70d263247f7ee3af7b
```

### 4. Prepare the Dataset

Download the IBM Telco Customer Churn dataset and place the CSV file at:

```text
data/raw/Telco-Customer-Churn.csv
```

<<<<<<< HEAD
=======
The dataset is not included in the repository.

>>>>>>> f02f75d4780a1086bc15ad70d263247f7ee3af7b
### 5. Generate Preprocessing Artifacts

Run the feature engineering pipeline:

```bash
python src/features/build_features.py
```

<<<<<<< HEAD
This generates the training and testing feature matrices, target files, and preprocessing object.
=======
This generates:

```text
data/processed/features/
├── X_train.npz
├── X_test.npz
├── y_train.csv
└── y_test.csv
```

It also saves the fitted preprocessing object:

```text
artifacts/preprocessing/preprocessor.joblib
```
>>>>>>> f02f75d4780a1086bc15ad70d263247f7ee3af7b

### 6. Train the Random Forest Model

```bash
python src/models/train_random_forest.py
```

<<<<<<< HEAD
This trains the model and saves the trained model and evaluation artifacts.

Ensure the required model and preprocessing artifacts exist before starting the API.
=======
This generates:

```text
artifacts/models/random_forest.joblib
```

The evaluation directory contains model metrics, a confusion matrix, and an ROC curve.

**Important:** Generate the preprocessing and model artifacts before starting the API or building the Docker image.
>>>>>>> f02f75d4780a1086bc15ad70d263247f7ee3af7b

### 7. Start the FastAPI Backend

```bash
python -m uvicorn src.api.main:app --reload
```

API documentation:

```text
http://127.0.0.1:8000/docs
```

<<<<<<< HEAD
=======
Health check:

```text
http://127.0.0.1:8000/health
```

>>>>>>> f02f75d4780a1086bc15ad70d263247f7ee3af7b
### 8. Start the Streamlit Dashboard

Open another terminal, activate the virtual environment, and run:

```bash
python -m streamlit run app/streamlit_app.py
```

Dashboard:

```text
http://localhost:8501
```

The dashboard uses the FastAPI backend configured in the application.

---

## Docker Execution

First, ensure that the dataset and required model artifacts have been generated.

### Build the Docker Image

```bash
docker build -t customer-churn-platform .
```

### Run the Container

```bash
docker run -d -p 8000:8000 --name churn-api customer-churn-platform
```

### Verify the API

Health check:

```text
http://localhost:8000/health
```

Swagger documentation:

```text
http://localhost:8000/docs
```

<<<<<<< HEAD
The Docker image runs the FastAPI backend. The Streamlit dashboard is started separately.
=======
### Stop the Container

```bash
docker stop churn-api
```

### Remove the Container

```bash
docker rm churn-api
```

---
>>>>>>> f02f75d4780a1086bc15ad70d263247f7ee3af7b

## Running Tests

Run the automated test suite:

```bash
python -m pytest -v
```

The test suite covers API endpoints, input validation, prediction history, and database operations.

## Current Project Status

### Implemented

- Telecom data preprocessing and EDA.
- Four machine learning models.
- Model evaluation and comparison.
- SHAP explainability.
- Churn probability and risk classification.
- Business analytics.
- FastAPI backend.
- Streamlit dashboard.
- SQLite prediction history.
- Automated tests.
- Docker image build and local API verification.

### Future Enhancements

- Cloud deployment.
- Deep learning model experimentation.
- Streaming-service churn prediction.
- SaaS customer churn prediction.
- Model monitoring and retraining pipeline.
- Advanced retention recommendation strategies.

These enhancements are planned and are not part of the current implemented version.

## Author

**Potthalam Mounika**

B.Tech – Computer Science and Engineering  
Artificial Intelligence and Machine Learning

GitHub: https://github.com/Mouni178

LinkedIn: https://www.linkedin.com/in/mounika-potthalam-30b69731b/
```

### Important: Two checks before publishing

1. Your README says Python 3.14, matching your Docker image and pinned scikit-learn version. Verify your `requirements.txt` supports that environment.
2. Your API imports SHAP at startup, so SHAP must be installed even when someone only wants to use `/predict`.

### Next step

Let's verify your README's training instructions actually work from a clean state.

Run:

```powershell
python src\features\build_features.py
```

Send me the final output. We'll validate the setup before updating GitHub.
