# Customer Churn Intelligence & Retention Platform

An end-to-end machine learning application that predicts customer churn, explains prediction results, tracks customer risk, and provides actionable business insights to support customer retention.

## Project Overview

Customer churn is a major challenge for subscription-based businesses. This project uses machine learning to identify customers who are likely to discontinue a service.

The platform implements a complete **Telecom Customer Churn** workflow using the IBM Telco Customer Churn dataset.

It combines machine learning, explainable AI, business analytics, REST API development, and an interactive dashboard.

## Key Features

### 1. Data Analysis and Preprocessing
- Data inspection and quality checks.
- Missing-value handling and duplicate removal.
- Exploratory Data Analysis (EDA).
- Categorical encoding and numerical scaling.
- Stratified train-test splitting.
- Prevention of data leakage through training-only preprocessing.

### 2. Machine Learning Models

Four machine learning algorithms are implemented and evaluated:

- Logistic Regression
- Decision Tree
- Random Forest
- XGBoost

Models are compared using:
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

The application predicts churn probability and categorizes customers into:

- **LOW:** Lower predicted churn risk.
- **MEDIUM:** Moderate predicted churn risk.
- **HIGH:** Higher predicted churn risk.

It also provides retention recommendations based on the predicted risk category.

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

Interactive API documentation is available through Swagger UI.

### 7. Prediction History

SQLite is used to store prediction records, including:
- Prediction ID
- Prediction date
- Churn probability
- Risk category
- Retention recommendation

### 8. Docker Support

The FastAPI application is containerized using Docker.

The Docker image has been built and tested locally. Health checks and prediction requests have been verified inside the container.

---

## Model Performance

The following results were obtained on the telecom test dataset.

| Model | Accuracy | Precision | Recall | F1-score | ROC-AUC |
|---|---:|---:|---:|---:|---:|
| Logistic Regression | 73.81% | 50.43% | 78.34% | 61.36% | 84.16% |
| Decision Tree | 75.51% | 52.70% | 75.67% | 62.13% | 83.20% |
| Random Forest | 75.51% | 52.57% | 79.69% | 63.34% | 84.20% |
| XGBoost | 80.27% | 66.00% | 52.94% | 58.75% | 84.38% |

**Model selection:** Random Forest is used by the current application because it achieved the highest recall and F1-score among the evaluated models. This supports identifying a larger proportion of customers who may churn.

XGBoost achieved the highest accuracy, precision, and ROC-AUC. Model selection depends on business priorities and retention costs.

## Business Insights

Analysis of the telecom dataset identified several customer segments with higher observed churn rates:

| Customer Segment | Churn Rate |
|---|---:|
| Month-to-month contracts | 42.71% |
| Electronic check payments | 45.29% |
| Fiber optic internet | 41.89% |
| Tenure of 0–12 months | 47.44% |

These are statistical associations in the dataset, not proof of causation.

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

Activate it on Windows:

```powershell
.venv\Scripts\Activate.ps1
```

### 3. Install Dependencies

```bash
python -m pip install -r requirements.txt
```

### 4. Prepare the Dataset

Download the IBM Telco Customer Churn dataset and place the CSV file at:

```text
data/raw/Telco-Customer-Churn.csv
```

### 5. Generate Preprocessing Artifacts

Run the feature engineering pipeline:

```bash
python src/features/build_features.py
```

This generates the training and testing feature matrices, target files, and preprocessing object.

### 6. Train the Random Forest Model

```bash
python src/models/train_random_forest.py
```

This trains the model and saves the trained model and evaluation artifacts.

Ensure the required model and preprocessing artifacts exist before starting the API.

### 7. Start the FastAPI Backend

```bash
python -m uvicorn src.api.main:app --reload
```

API documentation:

```text
http://127.0.0.1:8000/docs
```

### 8. Start the Streamlit Dashboard

Open another terminal, activate the virtual environment, and run:

```bash
python -m streamlit run app/streamlit_app.py
```

Dashboard:

```text
http://localhost:8501
```

## Docker Execution

Build the Docker image:

```bash
docker build -t customer-churn-platform .
```

Run the container:

```bash
docker run -d -p 8000:8000 --name churn-api customer-churn-platform
```

Check the API:

```text
http://localhost:8000/health
```

Swagger documentation:

```text
http://localhost:8000/docs
```

The Docker image runs the FastAPI backend. The Streamlit dashboard is started separately.

## Running Tests

Run the automated test suite:

```bash
python -m pytest -v
```

The current test suite covers API endpoints, input validation, prediction history, and database operations.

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

B.Tech – Computer Science and Engineering (Artificial Intelligence and Machine Learning)

GitHub: [Mouni178](https://github.com/Mouni178)

LinkedIn: [Mounika Potthalam](https://www.linkedin.com/in/mounika-potthalam-30b69731b/)