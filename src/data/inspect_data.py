import pandas as pd

# 1. Load the dataset
file_path = "data/raw/Telco-Customer-Churn.csv"

df = pd.read_csv(file_path)

# 2. Display dataset dimensions
print("\n========== DATASET SHAPE ==========")
print(df.shape)

# 3. Display first five records
print("\n========== FIRST FIVE RECORDS ==========")
print(df.head())

# 4. Display all column names
print("\n========== COLUMN NAMES ==========")
print(df.columns.tolist())

# 5. Display data types
print("\n========== DATA TYPES ==========")
print(df.dtypes)

# 6. Dataset information
print("\n========== DATASET INFORMATION ==========")
df.info()

# 7. Check missing values
print("\n========== MISSING VALUES ==========")
print(df.isnull().sum())

# 8. Check duplicate records
print("\n========== DUPLICATE RECORDS ==========")
print(df.duplicated().sum())

# 9. Check unique values
print("\n========== UNIQUE VALUES ==========")

for column in df.columns:
    print(f"{column}: {df[column].nunique()}")

# 10. Analyze target variable
print("\n========== CHURN DISTRIBUTION ==========")
print(df["Churn"].value_counts())

print("\n========== CHURN PERCENTAGES ==========")
print(df["Churn"].value_counts(normalize=True) * 100)

# 11. Statistical summary
print("\n========== NUMERICAL SUMMARY ==========")
print(df.describe())

print("\n========== DATASET INSPECTION COMPLETED ==========")