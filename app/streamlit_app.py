
import streamlit as st
import requests
import pandas as pd
import plotly.express as px
from pathlib import Path

# ==================================================
# PAGE CONFIGURATION
# ==================================================

st.set_page_config(
    page_title="Customer Churn Intelligence",
    page_icon="📊",
    layout="wide"
)

API_URL = "https://customer-churn-intelligence-platform-4t7w.onrender.com"

ROOT = Path(__file__).resolve().parents[1]
DATA_PATH = ROOT / "data" / "raw" / "Telco-Customer-Churn.csv"


# ==================================================
# CUSTOM CSS
# ==================================================

st.markdown("""
<style>

/* MAIN APPLICATION */
.stApp {
    background-color: #0E1117;
    color: #FFFFFF;
}

.block-container {
    padding-top: 2rem;
    padding-bottom: 2rem;
}

/* ALL HEADINGS */
.stApp h1,
.stApp h2,
.stApp h3,
.stApp h4,
.stApp h5,
.stApp h6 {
    color: #FFFFFF !important;
}

/* GENERAL TEXT */
.stApp p,
.stApp span,
.stApp label,
.stApp li {
    color: #FFFFFF;
}

/* HEADER */
.main-title {
    font-size: 32px;
    font-weight: 700;
    color: #FFFFFF !important;
}

.subtitle {
    font-size: 16px;
    color: #CBD5E1 !important;
}

/* DIVIDERS */
hr {
    border-color: #334155 !important;
}

/* INPUT LABELS */
.stSelectbox label,
.stNumberInput label {
    color: #FFFFFF !important;
    font-weight: 600;
}

/* INPUT FIELDS */
.stSelectbox div[data-baseweb="select"],
.stNumberInput input {
    background-color: #FFFFFF !important;
    color: #000000 !important;
}

/* DROPDOWN TEXT */
div[data-baseweb="popover"] *,
div[data-baseweb="menu"] * {
    color: #000000 !important;
}

/* ==========================================
   GLOBAL METRIC CARD STYLING
   Applies to all three dashboards
   ========================================== */


/* METRIC CARDS */
div[data-testid="stMetric"] {
    background-color: #FFFFFF !important;
    border: 1px solid #CBD5E1 !important;
    padding: 20px !important;
    border-radius: 10px !important;
}

/* FORCE ALL METRIC LABEL TEXT TO BE VISIBLE */
div[data-testid="stMetric"] label,
div[data-testid="stMetric"] [data-testid="stMetricLabel"],
div[data-testid="stMetric"] [data-testid="stMetricLabel"] *,
div[data-testid="stMetric"] [data-testid="stMetricLabel"] p,
div[data-testid="stMetric"] [data-testid="stMetricLabel"] span {
    color: #000000 !important;
    -webkit-text-fill-color: #000000 !important;
    visibility: visible !important;
    opacity: 1 !important;
    display: block !important;
    font-size: 16px !important;
    font-weight: 700 !important;
}

/* FORCE ALL METRIC VALUES TO BE VISIBLE */
div[data-testid="stMetric"] [data-testid="stMetricValue"],
div[data-testid="stMetric"] [data-testid="stMetricValue"] * {
    color: #000000 !important;
    -webkit-text-fill-color: #000000 !important;
    visibility: visible !important;
    opacity: 1 !important;
    font-weight: 700 !important;
}

</style>
""", unsafe_allow_html=True)


# ==================================================
# HEADER
# ==================================================

st.markdown(
    '<div class="main-title">Customer Churn Intelligence Platform</div>',
    unsafe_allow_html=True
)

st.markdown(
    '<div class="subtitle">AI-powered Customer Retention and Risk Analytics</div>',
    unsafe_allow_html=True
)

st.divider()


# ==================================================
# CUSTOMER INPUT FORM
# ==================================================

st.markdown("## Customer Information")

with st.form("customer_form"):

    col1, col2, col3 = st.columns(3)

    with col1:

        gender = st.selectbox("Gender", ["Female", "Male"])

        senior_citizen = st.selectbox(
            "Senior Citizen", [0, 1]
        )

        partner = st.selectbox("Partner", ["Yes", "No"])

        dependents = st.selectbox(
            "Dependents", ["Yes", "No"]
        )

        tenure = st.number_input(
            "Tenure (months)",
            min_value=0,
            max_value=100,
            value=12
        )

    with col2:

        phone_service = st.selectbox(
            "Phone Service", ["Yes", "No"]
        )

        multiple_lines = st.selectbox(
            "Multiple Lines",
            ["Yes", "No", "No phone service"]
        )

        internet_service = st.selectbox(
            "Internet Service",
            ["DSL", "Fiber optic", "No"]
        )

        online_security = st.selectbox(
            "Online Security",
            ["Yes", "No", "No internet service"]
        )

        online_backup = st.selectbox(
            "Online Backup",
            ["Yes", "No", "No internet service"]
        )

        device_protection = st.selectbox(
            "Device Protection",
            ["Yes", "No", "No internet service"]
        )

    with col3:

        tech_support = st.selectbox(
            "Tech Support",
            ["Yes", "No", "No internet service"]
        )

        streaming_tv = st.selectbox(
            "Streaming TV",
            ["Yes", "No", "No internet service"]
        )

        streaming_movies = st.selectbox(
            "Streaming Movies",
            ["Yes", "No", "No internet service"]
        )

        contract = st.selectbox(
            "Contract",
            ["Month-to-month", "One year", "Two year"]
        )

        paperless_billing = st.selectbox(
            "Paperless Billing", ["Yes", "No"]
        )

        payment_method = st.selectbox(
            "Payment Method",
            [
                "Electronic check",
                "Mailed check",
                "Bank transfer (automatic)",
                "Credit card (automatic)"
            ]
        )

    st.divider()

    st.markdown("### Billing Information")

    col4, col5 = st.columns(2)

    with col4:

        monthly_charges = st.number_input(
            "Monthly Charges",
            min_value=0.0,
            value=65.5
        )

    with col5:

        total_charges = st.number_input(
            "Total Charges",
            min_value=0.0,
            value=786.0
        )

    submitted = st.form_submit_button(
        "Predict Customer Churn",
        width="stretch"
    )


# ==================================================
# PREDICTION RESULTS
# ==================================================

if submitted:

    customer_data = {
        "gender": gender,
        "SeniorCitizen": senior_citizen,
        "Partner": partner,
        "Dependents": dependents,
        "tenure": tenure,
        "PhoneService": phone_service,
        "MultipleLines": multiple_lines,
        "InternetService": internet_service,
        "OnlineSecurity": online_security,
        "OnlineBackup": online_backup,
        "DeviceProtection": device_protection,
        "TechSupport": tech_support,
        "StreamingTV": streaming_tv,
        "StreamingMovies": streaming_movies,
        "Contract": contract,
        "PaperlessBilling": paperless_billing,
        "PaymentMethod": payment_method,
        "MonthlyCharges": monthly_charges,
        "TotalCharges": total_charges
    }

    try:

        with st.spinner("Analyzing customer information..."):

            response = requests.post(
                f"{API_URL}/predict",
                json=customer_data,
                timeout=30
            )

        if response.status_code == 200:

            result = response.json()

            probability = result["churn_probability"]
            risk = result["risk_category"]
            recommendation = result["recommendation"]

            st.divider()

            st.markdown("## Prediction Results")

            col1, col2, col3 = st.columns(3)

            with col1:
                st.metric(
                    "Churn Probability",
                    f"{probability * 100:.2f}%"
                )

            with col2:
                st.metric("Risk Category", risk)

            with col3:
                st.metric(
                    "Customer Status",
                    "Review Required" if risk != "LOW" else "Normal"
                )

            st.markdown("### Churn Probability")

            st.progress(probability)

            st.caption(
                f"Estimated probability of churn: "
                f"{probability * 100:.2f}%"
            )

            st.markdown("### Retention Recommendation")

            if risk == "HIGH":
                st.error(recommendation)

            elif risk == "MEDIUM":
                st.warning(recommendation)

            else:
                st.success(recommendation)

            st.divider()

            # SHAP EXPLANATION

            st.markdown("## Model Explainability")

            st.write(
                "The following factors have the largest absolute "
                "SHAP contributions to this customer's prediction."
            )

            with st.spinner("Generating SHAP explanation..."):

                explanation_response = requests.post(
                    f"{API_URL}/explain",
                    json=customer_data,
                    timeout=60
                )

            if explanation_response.status_code == 200:

                explanation = explanation_response.json()

                factors = explanation.get("top_factors", [])

                if factors:

                    st.markdown("### Top 5 Influencing Factors")

                    for factor in factors:

                        feature = factor["feature"]
                        shap_value = float(factor["shap_value"])
                        impact = float(factor["impact"])

                        if shap_value > 0:
                            direction = "Increases churn prediction"

                        elif shap_value < 0:
                            direction = "Decreases churn prediction"

                        else:
                            direction = "No directional contribution"

                        with st.container(border=True):

                            st.markdown(f"**{feature}**")

                            st.write(direction)

                            st.caption(
                                f"SHAP contribution: {shap_value:.5f} "
                                f"| Absolute impact: {impact:.5f}"
                            )

                else:

                    st.info("No explanation factors were returned.")

            else:

                st.warning(
                    "Prediction succeeded, but explanation failed: "
                    f"{explanation_response.text}"
                )

        else:

            st.error(f"Prediction API error: {response.text}")

    except requests.exceptions.ConnectionError:

        st.error(
            "Cannot connect to FastAPI. "
            "Please check whether the backend server is running."
        )

    except requests.exceptions.RequestException as error:

        st.error(f"Request failed: {error}")

    except (KeyError, TypeError, ValueError) as error:

        st.error(f"Unexpected API response: {error}")


# ==================================================
# BUSINESS ANALYTICS DASHBOARD
# ==================================================

st.divider()

st.markdown("# Business Analytics Dashboard")

st.write(
    "Explore customer churn patterns and identify customer segments "
    "that may need retention attention."
)


@st.cache_data
def load_business_data():

    df = pd.read_csv(DATA_PATH)

    df["ChurnFlag"] = df["Churn"].map({
        "Yes": 1,
        "No": 0
    })

    df["TenureGroup"] = pd.cut(
        df["tenure"],
        bins=[-1, 12, 24, 48, 72],
        labels=[
            "0-12 Months",
            "13-24 Months",
            "25-48 Months",
            "49-72 Months"
        ]
    )

    return df


try:

    if not DATA_PATH.exists():
        raise FileNotFoundError(
            f"Dataset not found: {DATA_PATH}"
        )

    df = load_business_data()

    total_customers = len(df)

    churned_customers = int(df["ChurnFlag"].sum())

    retained_customers = (
        total_customers - churned_customers
    )

    churn_rate = (
        churned_customers / total_customers
    ) * 100

    # CUSTOMER OVERVIEW

    st.markdown("## Customer Overview")

    col1, col2, col3, col4 = st.columns(4)

    col1.metric(
        "Total Customers",
        f"{total_customers:,}"
    )

    col2.metric(
        "Churned Customers",
        f"{churned_customers:,}"
    )

    col3.metric(
        "Retained Customers",
        f"{retained_customers:,}"
    )

    col4.metric(
        "Overall Churn Rate",
        f"{churn_rate:.2f}%"
    )

    st.divider()

    # CHURN DISTRIBUTION

    st.markdown("## Customer Churn Distribution")

    churn_distribution = (
        df["Churn"]
        .value_counts()
        .rename_axis("Customer Status")
        .reset_index(name="Customers")
    )

    fig = px.pie(
        churn_distribution,
        names="Customer Status",
        values="Customers",
        title="Churned vs Retained Customers",
        hole=0.45,
        template="plotly_white"
    )

    st.plotly_chart(fig, width="stretch")

    # CHURN ANALYSIS FUNCTION

    def calculate_churn(group_column):

        analysis = (
            df.groupby(
                group_column,
                observed=False
            )["ChurnFlag"]
            .agg(["count", "sum", "mean"])
            .reset_index()
        )

        analysis.columns = [
            "Category",
            "Total Customers",
            "Churned Customers",
            "Churn Rate"
        ]

        analysis["Churn Rate"] *= 100

        return analysis

    # CONTRACT ANALYSIS

    st.markdown("## Churn by Contract Type")

    contract_analysis = calculate_churn("Contract")

    fig = px.bar(
        contract_analysis,
        x="Category",
        y="Churn Rate",
        text="Churn Rate",
        title="Customer Churn Rate by Contract",
        labels={
            "Category": "Contract Type",
            "Churn Rate": "Churn Rate (%)"
        },
        template="plotly_white"
    )

    fig.update_traces(texttemplate="%{text:.2f}%")

    st.plotly_chart(fig, width="stretch")

    st.dataframe(
        contract_analysis.round(2),
        width="stretch",
        hide_index=True
    )

    # PAYMENT METHOD ANALYSIS

    st.markdown("## Churn by Payment Method")

    payment_analysis = calculate_churn("PaymentMethod")

    fig = px.bar(
        payment_analysis,
        x="Category",
        y="Churn Rate",
        text="Churn Rate",
        title="Customer Churn Rate by Payment Method",
        labels={
            "Category": "Payment Method",
            "Churn Rate": "Churn Rate (%)"
        },
        template="plotly_white"
    )

    fig.update_traces(texttemplate="%{text:.2f}%")

    st.plotly_chart(fig, width="stretch")

    st.dataframe(
        payment_analysis.round(2),
        width="stretch",
        hide_index=True
    )

    # INTERNET SERVICE ANALYSIS

    st.markdown("## Churn by Internet Service")

    internet_analysis = calculate_churn("InternetService")

    fig = px.bar(
        internet_analysis,
        x="Category",
        y="Churn Rate",
        text="Churn Rate",
        title="Customer Churn Rate by Internet Service",
        labels={
            "Category": "Internet Service",
            "Churn Rate": "Churn Rate (%)"
        },
        template="plotly_white"
    )

    fig.update_traces(texttemplate="%{text:.2f}%")

    st.plotly_chart(fig, width="stretch")

    st.dataframe(
        internet_analysis.round(2),
        width="stretch",
        hide_index=True
    )

    # TENURE ANALYSIS

    st.markdown("## Churn by Customer Tenure")

    tenure_analysis = calculate_churn("TenureGroup")

    fig = px.bar(
        tenure_analysis,
        x="Category",
        y="Churn Rate",
        text="Churn Rate",
        title="Customer Churn Rate by Tenure",
        labels={
            "Category": "Customer Tenure",
            "Churn Rate": "Churn Rate (%)"
        },
        template="plotly_white"
    )

    fig.update_traces(texttemplate="%{text:.2f}%")

    st.plotly_chart(fig, width="stretch")

    st.dataframe(
        tenure_analysis.round(2),
        width="stretch",
        hide_index=True
    )

    # BUSINESS RECOMMENDATIONS

    st.divider()

    st.markdown("## Business Recommendations")

    highest_contract = contract_analysis.loc[
        contract_analysis["Churn Rate"].idxmax()
    ]

    highest_payment = payment_analysis.loc[
        payment_analysis["Churn Rate"].idxmax()
    ]

    highest_internet = internet_analysis.loc[
        internet_analysis["Churn Rate"].idxmax()
    ]

    highest_tenure = tenure_analysis.loc[
        tenure_analysis["Churn Rate"].idxmax()
    ]

    st.warning(
        f"**Contract:** {highest_contract['Category']} customers "
        f"have the highest churn rate "
        f"({highest_contract['Churn Rate']:.2f}%). "
        "Consider investigating suitable long-term contract incentives."
    )

    st.warning(
        f"**Payment:** {highest_payment['Category']} users "
        f"have the highest churn rate "
        f"({highest_payment['Churn Rate']:.2f}%). "
        "Review the payment experience for this segment."
    )

    st.warning(
        f"**Internet Service:** {highest_internet['Category']} customers "
        f"have the highest churn rate "
        f"({highest_internet['Churn Rate']:.2f}%). "
        "Investigate service quality and customer satisfaction."
    )

    st.warning(
        f"**Tenure:** {highest_tenure['Category']} customers "
        f"have the highest churn rate "
        f"({highest_tenure['Churn Rate']:.2f}%). "
        "Consider improving early customer onboarding and engagement."
    )

    st.caption(
        "These findings describe associations in the historical dataset. "
        "They do not establish that a particular factor causes churn."
    )

except FileNotFoundError as error:

    st.error(f"Business analytics dataset error: {error}")

except Exception as error:

    st.error(f"Could not load business analytics: {error}")


# ==================================================
# PREDICTION HISTORY DASHBOARD
# ==================================================

st.divider()

st.markdown("# Prediction History Dashboard")

st.write(
    "Track previous customer churn predictions "
    "stored in the SQLite database."
)

if st.button("Refresh Prediction History"):
    st.rerun()


try:

    history_response = requests.get(
        f"{API_URL}/history",
        timeout=30
    )

    if history_response.status_code == 200:

        history_data = history_response.json()

        records = history_data.get("history", [])

        if records:

            history_df = pd.DataFrame(records)

            history_df["churn_probability"] = (
                history_df["churn_probability"] * 100
            )

            total_predictions = len(history_df)

            high_risk = (
                history_df["risk_category"] == "HIGH"
            ).sum()

            medium_risk = (
                history_df["risk_category"] == "MEDIUM"
            ).sum()

            low_risk = (
                history_df["risk_category"] == "LOW"
            ).sum()

            # PREDICTION OVERVIEW

            st.markdown("## Prediction Overview")

            col1, col2, col3, col4 = st.columns(4)

            col1.metric(
                "Total Predictions",
                total_predictions
            )

            col2.metric(
                "High Risk",
                int(high_risk)
            )

            col3.metric(
                "Medium Risk",
                int(medium_risk)
            )

            col4.metric(
                "Low Risk",
                int(low_risk)
            )

            st.divider()

            # RISK DISTRIBUTION

            st.markdown("## Risk Distribution")

            risk_distribution = (
                history_df["risk_category"]
                .value_counts()
                .reset_index()
            )

            risk_distribution.columns = [
                "Risk Category",
                "Number of Predictions"
            ]

            fig = px.pie(
                risk_distribution,
                names="Risk Category",
                values="Number of Predictions",
                title="Customer Risk Distribution",
                hole=0.45,
                template="plotly_white"
            )

            st.plotly_chart(fig, width="stretch")

            # CHURN PROBABILITY ANALYSIS

            st.markdown("## Churn Probability Analysis")

            fig = px.bar(
                history_df,
                x="id",
                y="churn_probability",
                color="risk_category",
                title="Churn Probability by Prediction",
                labels={
                    "id": "Prediction ID",
                    "churn_probability": "Churn Probability (%)",
                    "risk_category": "Risk Category"
                },
                template="plotly_white"
            )

            st.plotly_chart(fig, width="stretch")

            # HISTORY TABLE

            st.markdown("## Previous Predictions")

            display_history = history_df.rename(
                columns={
                    "id": "Prediction ID",
                    "prediction_date": "Prediction Date",
                    "churn_probability": "Churn Probability (%)",
                    "risk_category": "Risk Category",
                    "recommendation": "Recommendation"
                }
            )

            st.dataframe(
                display_history.round({
                    "Churn Probability (%)": 2
                }),
                width="stretch",
                hide_index=True
            )

        else:

            st.info(
                "No prediction history available. "
                "Make your first customer prediction to see records here."
            )

    else:

        st.warning(
            f"Could not retrieve prediction history: "
            f"{history_response.text}"
        )

except requests.exceptions.ConnectionError:

    st.warning(
        "Cannot connect to the prediction history API. "
        "Please check whether FastAPI is running."
    )

except requests.exceptions.RequestException as error:

    st.error(f"History request failed: {error}")
