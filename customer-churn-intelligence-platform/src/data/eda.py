import os
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

# Load dataset
file_path = "data/raw/Telco-Customer-Churn.csv"
df = pd.read_csv(file_path)

# Create output directory
os.makedirs("artifacts/eda", exist_ok=True)

# Basic preprocessing for EDA
df["TotalCharges"] = pd.to_numeric(
    df["TotalCharges"].astype(str).str.strip(),
    errors="coerce"
)

# Set visualization style
sns.set_theme(style="whitegrid")

# 1. Churn distribution
plt.figure(figsize=(7, 5))
sns.countplot(data=df, x="Churn")
plt.title("Customer Churn Distribution")
plt.xlabel("Churn")
plt.ylabel("Number of Customers")
plt.savefig("artifacts/eda/churn_distribution.png")
plt.close()

# 2. Churn percentage
print("\nChurn Percentage:")
print(df["Churn"].value_counts(normalize=True) * 100)

# 3. Numerical feature distributions
numerical_features = [
    "tenure",
    "MonthlyCharges",
    "TotalCharges"
]

for column in numerical_features:
    plt.figure(figsize=(8, 5))
    sns.histplot(data=df, x=column, kde=True)
    plt.title(f"Distribution of {column}")
    plt.savefig(f"artifacts/eda/{column}_distribution.png")
    plt.close()

# 4. Tenure vs churn
plt.figure(figsize=(8, 5))
sns.boxplot(data=df, x="Churn", y="tenure")
plt.title("Tenure vs Customer Churn")
plt.savefig("artifacts/eda/tenure_vs_churn.png")
plt.close()

# 5. Monthly charges vs churn
plt.figure(figsize=(8, 5))
sns.boxplot(data=df, x="Churn", y="MonthlyCharges")
plt.title("Monthly Charges vs Customer Churn")
plt.savefig("artifacts/eda/monthly_charges_vs_churn.png")
plt.close()

# 6. Categorical feature analysis
categorical_features = [
    "Contract",
    "InternetService",
    "PaymentMethod",
    "PaperlessBilling",
    "TechSupport"
]

for column in categorical_features:
    plt.figure(figsize=(10, 5))

    churn_rate = (
        df.groupby(column, observed=False)["Churn"]
        .apply(lambda x: (x == "Yes").mean() * 100)
        .reset_index(name="Churn_Percentage")
    )

    sns.barplot(
        data=churn_rate,
        x=column,
        y="Churn_Percentage"
    )

    plt.title(f"Churn Percentage by {column}")
    plt.xlabel(column)
    plt.ylabel("Churn Percentage")
    plt.xticks(rotation=30, ha="right")
    plt.tight_layout()

    plt.savefig(f"artifacts/eda/churn_by_{column}.png")
    plt.close()

# 7. Numerical correlation
numeric_df = df[numerical_features].copy()
correlation = numeric_df.corr()

plt.figure(figsize=(7, 5))
sns.heatmap(correlation, annot=True, cmap="coolwarm", fmt=".2f")
plt.title("Numerical Feature Correlation")
plt.tight_layout()
plt.savefig("artifacts/eda/correlation_heatmap.png")
plt.close()

print("\nEDA completed successfully!")
print("Charts saved inside artifacts/eda/")