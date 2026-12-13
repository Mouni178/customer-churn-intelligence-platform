
import os
import pandas as pd

# 1. Load original dataset
file_path = "data/raw/Telco-Customer-Churn.csv"

df = pd.read_csv(file_path)

print("Original dataset shape:", df.shape)

# 2. Inspect column data types
print("\nOriginal data types:")
print(df.dtypes)

# 3. Remove unnecessary spaces from column values
for column in df.select_dtypes(include="object").columns:
    df[column] = df[column].str.strip()

# 4. Convert TotalCharges into numeric format
df["TotalCharges"] = pd.to_numeric(
    df["TotalCharges"],
    errors="coerce"
)

# 5. Check missing values
print("\nMissing values before cleaning:")
print(df.isnull().sum())

# 6. Investigate rows with missing TotalCharges
missing_rows = df[df["TotalCharges"].isnull()]

print("\nRows with missing TotalCharges:")
print(missing_rows[["tenure", "MonthlyCharges", "TotalCharges"]])

# 7. Verify whether missing TotalCharges belongs to new customers
if not missing_rows.empty:
    if (missing_rows["tenure"] == 0).all():
        df["TotalCharges"] = df["TotalCharges"].fillna(0)
        print("\nMissing TotalCharges filled with 0.")
    else:
        raise ValueError(
            "Unexpected missing TotalCharges values. "
            "Investigate before imputing."
        )

# 8. Check duplicate customer IDs
print("\nDuplicate customer IDs:")
print(df["customerID"].duplicated().sum())

# 9. Remove duplicate customer records if any
df = df.drop_duplicates(subset=["customerID"])

# 10. Validate the target column
print("\nChurn categories:")
print(df["Churn"].value_counts(dropna=False))

# 11. Remove customerID from model features
# Keep the identifier in the cleaned dataset for traceability.
# We will exclude it when preparing model inputs.
print("\nCustomer ID retained for traceability.")

# 12. Final validation
print("\nMissing values after cleaning:")
print(df.isnull().sum())

print("\nFinal dataset shape:", df.shape)

# 13. Save cleaned dataset
os.makedirs("data/processed", exist_ok=True)

output_path = "data/processed/telecom_cleaned.csv"

df.to_csv(output_path, index=False)

print("\nCleaned dataset saved successfully!")