from pathlib import Path

import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns


ROOT = Path(__file__).resolve().parents[2]

DATA_PATH = ROOT / "data/raw/Telco-Customer-Churn.csv"
OUTPUT_DIR = ROOT / "artifacts/business_insights"

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


# Load cleaned dataset
df = pd.read_csv(DATA_PATH)

# Convert churn into numerical format
df["ChurnFlag"] = df["Churn"].map({
    "Yes": 1,
    "No": 0
})


# Overall business metrics
total_customers = len(df)
churned_customers = df["ChurnFlag"].sum()
retained_customers = total_customers - churned_customers

overall_churn_rate = (
    churned_customers / total_customers
) * 100

print("\n========== BUSINESS OVERVIEW ==========")

print(f"Total Customers: {total_customers}")
print(f"Churned Customers: {churned_customers}")
print(f"Retained Customers: {retained_customers}")
print(f"Overall Churn Rate: {overall_churn_rate:.2f}%")


# Churn by contract
contract_analysis = (
    df.groupby("Contract")["ChurnFlag"]
    .agg(["count", "sum", "mean"])
    .reset_index()
)

contract_analysis.columns = [
    "Contract",
    "Total Customers",
    "Churned Customers",
    "Churn Rate"
]

contract_analysis["Churn Rate"] *= 100

print("\n========== CHURN BY CONTRACT ==========")
print(contract_analysis.to_string(index=False))


# Churn by payment method
payment_analysis = (
    df.groupby("PaymentMethod")["ChurnFlag"]
    .agg(["count", "sum", "mean"])
    .reset_index()
)

payment_analysis.columns = [
    "Payment Method",
    "Total Customers",
    "Churned Customers",
    "Churn Rate"
]

payment_analysis["Churn Rate"] *= 100

print("\n========== CHURN BY PAYMENT METHOD ==========")
print(payment_analysis.to_string(index=False))


# Churn by internet service
internet_analysis = (
    df.groupby("InternetService")["ChurnFlag"]
    .agg(["count", "sum", "mean"])
    .reset_index()
)

internet_analysis.columns = [
    "Internet Service",
    "Total Customers",
    "Churned Customers",
    "Churn Rate"
]

internet_analysis["Churn Rate"] *= 100

print("\n========== CHURN BY INTERNET SERVICE ==========")
print(internet_analysis.to_string(index=False))


# Churn by tenure group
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

tenure_analysis = (
    df.groupby("TenureGroup", observed=False)["ChurnFlag"]
    .agg(["count", "sum", "mean"])
    .reset_index()
)

tenure_analysis.columns = [
    "Tenure Group",
    "Total Customers",
    "Churned Customers",
    "Churn Rate"
]

tenure_analysis["Churn Rate"] *= 100

print("\n========== CHURN BY TENURE ==========")
print(tenure_analysis.to_string(index=False))


# Save business analysis tables
contract_analysis.to_csv(
    OUTPUT_DIR / "churn_by_contract.csv",
    index=False
)

payment_analysis.to_csv(
    OUTPUT_DIR / "churn_by_payment_method.csv",
    index=False
)

internet_analysis.to_csv(
    OUTPUT_DIR / "churn_by_internet_service.csv",
    index=False
)

tenure_analysis.to_csv(
    OUTPUT_DIR / "churn_by_tenure.csv",
    index=False
)


# Visualization 1: Contract churn
plt.figure(figsize=(9, 5))

sns.barplot(
    data=contract_analysis,
    x="Contract",
    y="Churn Rate"
)

plt.title("Customer Churn Rate by Contract Type")
plt.ylabel("Churn Rate (%)")
plt.xlabel("Contract Type")
plt.tight_layout()

plt.savefig(
    OUTPUT_DIR / "churn_by_contract.png",
    dpi=300
)

plt.close()


# Visualization 2: Payment method churn
plt.figure(figsize=(11, 5))

sns.barplot(
    data=payment_analysis,
    x="Payment Method",
    y="Churn Rate"
)

plt.title("Customer Churn Rate by Payment Method")
plt.ylabel("Churn Rate (%)")
plt.xlabel("Payment Method")
plt.xticks(rotation=20)
plt.tight_layout()

plt.savefig(
    OUTPUT_DIR / "churn_by_payment_method.png",
    dpi=300
)

plt.close()


# Visualization 3: Tenure churn
plt.figure(figsize=(9, 5))

sns.barplot(
    data=tenure_analysis,
    x="Tenure Group",
    y="Churn Rate"
)

plt.title("Customer Churn Rate by Tenure")
plt.ylabel("Churn Rate (%)")
plt.xlabel("Customer Tenure")
plt.tight_layout()

plt.savefig(
    OUTPUT_DIR / "churn_by_tenure.png",
    dpi=300
)

plt.close()


print("\nBusiness insight tables and charts saved successfully!")
print(f"Output folder: {OUTPUT_DIR}")