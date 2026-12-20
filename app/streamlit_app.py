import streamlit as st
import requests
import pandas as pd
import plotly.express as px

# --------------------------------------------------
# PAGE CONFIGURATION
# --------------------------------------------------

st.set_page_config(
    page_title="Customer Churn Intelligence",
    page_icon="",
    layout="wide"
)

API_URL = "http://127.0.0.1:8000"


# --------------------------------------------------
# CUSTOM CSS
# --------------------------------------------------

st.markdown("""
<style>

.block-container {
    padding-top: 2rem;
    padding-bottom: 2rem;
}

.main-title {
    font-size: 32px;
    font-weight: 700;
    color: #1E293B;
}

.subtitle {
    font-size: 16px;
    color: #64748B;
}

.section-title {
    font-size: 22px;
    font-weight: 600;
    color: #1E293B;
    margin-top: 20px;
}

div[data-testid="stMetric"] {
    background-color: #F8FAFC;
    border: 1px solid #E2E8F0;
    padding: 20px;
    border-radius: 10px;
}

</style>
""", unsafe_allow_html=True)


# --------------------------------------------------
# HEADER
# --------------------------------------------------

st.markdown(
    '<div class="main-title">Customer Churn Intelligence Platform</div>',
    unsafe_allow_html=True
)

st.markdown(
    '<div class="subtitle">AI-powered Customer Retention and Risk Analytics</div>',
    unsafe_allow_html=True
)

st.divider()


# --------------------------------------------------
# CUSTOMER INPUT FORM
# --------------------------------------------------

st.markdown(
    '<div class="section-title">Customer Information</div>',
    unsafe_allow_html=True
)

with st.form("customer_form"):

    col1, col2, col3 = st.columns(3)

    with col1:

        gender = st.selectbox(
            "Gender",
            ["Female", "Male"]
        )

        senior_citizen = st.selectbox(
            "Senior Citizen",
            [0, 1]
        )

        partner = st.selectbox(
            "Partner",
            ["Yes", "No"]
        )

        dependents = st.selectbox(
            "Dependents",
            ["Yes", "No"]
        )

        tenure = st.number_input(
            "Tenure (months)",
            min_value=0,
            max_value=100,
            value=12
        )

    with col2:

        phone_service = st.selectbox(
            "Phone Service",
            ["Yes", "No"]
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
            "Paperless Billing",
            ["Yes", "No"]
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

    st.markdown(
        '<div class="section-title">Billing Information</div>',
        unsafe_allow_html=True
    )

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
        use_container_width=True
    )


# --------------------------------------------------
# PREDICTION AND EXPLAINABILITY
# --------------------------------------------------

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

            # KPI cards

            col1, col2, col3 = st.columns(3)

            with col1:

                st.metric(
                    "Churn Probability",
                    f"{probability * 100:.2f}%"
                )

            with col2:

                st.metric(
                    "Risk Category",
                    risk
                )

            with col3:

                st.metric(
                    "Customer Status",
                    "Review Required" if risk != "LOW" else "Normal"
                )

            # Probability visualization

            st.markdown("### Churn Probability")

            st.progress(probability)

            st.caption(
                f"Estimated probability of churn: {probability * 100:.2f}%"
            )

            # Risk recommendation

            st.markdown("### Retention Recommendation")

            if risk == "HIGH":

                st.error(recommendation)

            elif risk == "MEDIUM":

                st.warning(recommendation)

            else:

                st.success(recommendation)

            # --------------------------------------------------
            # SHAP EXPLAINABILITY
            # --------------------------------------------------

            st.divider()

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
                                f"SHAP contribution: {shap_value:.5f}"
                            )

                else:

                    st.info("No explanation factors were returned.")

            else:

                st.warning(
                    f"Prediction succeeded, but explanation failed: "
                    f"{explanation_response.text}"
                )

        else:

            st.error(
                f"Prediction API error: {response.text}"
            )

    except requests.exceptions.ConnectionError:

        st.error(
            "Cannot connect to FastAPI. "
            "Please check whether the backend server is running."
        )

    except requests.exceptions.RequestException as error:

        st.error(f"Request failed: {error}")

    except (KeyError, TypeError, ValueError) as error:

        st.error(f"Unexpected API response: {error}")