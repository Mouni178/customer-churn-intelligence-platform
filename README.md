# Intelligent Customer Churn Prediction & Business Intelligence Platform

An end-to-end AI-powered platform that predicts customer churn, analyzes customer behavior, and identifies factors influencing customer retention using Machine Learning, Deep Learning, and Explainable AI.

## Overview

Customer churn is a major challenge for subscription-based businesses. Identifying customers who are likely to leave helps organizations make better decisions and improve customer retention.

This project aims to develop an intelligent predictive analytics system that analyzes customer data, predicts churn probability, and provides interpretable insights into customer behavior.

## Key Features

- Customer data analysis and preprocessing.
- Exploratory Data Analysis (EDA).
- Feature engineering and selection.
- Multiple Machine Learning classification models.
- Deep Learning using Neural Networks.
- Model comparison and performance evaluation.
- Explainable AI using SHAP.
- Customer churn risk prediction.
- Interactive analytics dashboard.
- REST API for model predictions.

## Tech Stack

| Category | Technologies |
|---|---|
| Programming | Python |
| Data Analysis | Pandas, NumPy |
| Visualization | Matplotlib, Seaborn |
| Machine Learning | Scikit-learn, XGBoost |
| Deep Learning | TensorFlow / PyTorch |
| Explainable AI | SHAP |
| Backend | FastAPI |
| Frontend | Streamlit |
| Deployment | Docker, Cloud |

## Machine Learning Models

- Logistic Regression
- Decision Tree
- Random Forest
- XGBoost

## Deep Learning

A Neural Network will be developed and evaluated against traditional Machine Learning models.

## Explainable AI

SHAP will be used to understand feature importance and explain individual customer predictions.

## Dataset

**IBM Telco Customer Churn Dataset**

The dataset includes:
- Customer demographics
- Subscription information
- Contract details
- Tenure
- Monthly charges
- Total charges
- Churn status

Target variable: `Churn`

## Project Architecture

```text
Customer Dataset
       |
       v
Data Preprocessing
       |
       v
Exploratory Data Analysis
       |
       v
Feature Engineering
       |
       v
ML & DL Model Training
       |
       v
Model Evaluation
       |
       v
Explainable AI (SHAP)
       |
       v
FastAPI
       |
       v
Streamlit Dashboard
```

## Project Structure

```text
intelligent-customer-churn-prediction/
│
├── data/
│   ├── raw/
│   └── processed/
│
├── notebooks/
├── src/
├── models/
├── api/
├── dashboard/
│
├── requirements.txt
└── README.md
```

## Evaluation Metrics

- Accuracy
- Precision
- Recall
- F1-score
- Confusion Matrix
- ROC-AUC

## Project Status

🚧 In Development

Implementation, experimental results, visualizations, and deployment details will be updated as the project progresses.

## Author

**Mounika Potthalam**

Domain: Machine Learning | Deep Learning | Predictive Analytics | Explainable AI
