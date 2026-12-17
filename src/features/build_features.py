import os
import joblib
import pandas as pd
from pathlib import Path
from scipy.sparse import save_npz, issparse, csr_matrix

from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.model_selection import train_test_split


# ==========================================
# 1. FIND PROJECT ROOT DIRECTORY
# ==========================================

PROJECT_ROOT = Path(__file__).resolve().parents[2]

RAW_DATA_PATH = PROJECT_ROOT / "data" / "raw" / "Telco-Customer-Churn.csv"

CLEAN_DATA_PATH = PROJECT_ROOT / "data" / "processed" / "telecom_cleaned.csv"

OUTPUT_DIR = PROJECT_ROOT / "data" / "processed" / "features"

ARTIFACT_DIR = PROJECT_ROOT / "artifacts" / "preprocessing"


# ==========================================
# 2. LOAD DATASET
# ==========================================

print("\nLoading dataset...")

if CLEAN_DATA_PATH.exists():
    df = pd.read_csv(CLEAN_DATA_PATH)
    print("Loaded cleaned dataset.")

elif RAW_DATA_PATH.exists():
    df = pd.read_csv(RAW_DATA_PATH)
    print("Cleaned dataset not found. Loading raw dataset.")

else:
    raise FileNotFoundError(
        f"Dataset not found.\n"
        f"Expected raw dataset at: {RAW_DATA_PATH}"
    )

print("Original shape:", df.shape)


# ==========================================
# 3. BASIC DATA CLEANING
# ==========================================

print("\nPerforming basic cleaning...")

# Remove unwanted spaces
for column in df.select_dtypes(include="object").columns:
    df[column] = df[column].str.strip()

# Convert TotalCharges to numeric
df["TotalCharges"] = pd.to_numeric(
    df["TotalCharges"],
    errors="coerce"
)

# Handle missing TotalCharges
missing_total = df["TotalCharges"].isnull()

if missing_total.any():

    missing_tenure = df.loc[missing_total, "tenure"]

    if (missing_tenure == 0).all():
        df["TotalCharges"] = df["TotalCharges"].fillna(0)
    else:
        raise ValueError(
            "Unexpected missing TotalCharges values. "
            "Investigate before imputation."
        )

# Remove duplicate customer IDs
df = df.drop_duplicates(subset=["customerID"])

print("Shape after cleaning:", df.shape)


# ==========================================
# 4. VALIDATE TARGET VARIABLE
# ==========================================

print("\nChecking target variable...")

if "Churn" not in df.columns:
    raise ValueError("Churn column not found.")

y = df["Churn"].map({
    "No": 0,
    "Yes": 1
})

if y.isnull().any():
    raise ValueError("Unexpected values found in Churn column.")

print("\nChurn distribution:")
print(y.value_counts())


# ==========================================
# 5. SEPARATE FEATURES AND TARGET
# ==========================================

print("\nSeparating features and target...")

X = df.drop(
    columns=["Churn", "customerID"]
)

print("Feature shape:", X.shape)


# ==========================================
# 6. IDENTIFY FEATURE TYPES
# ==========================================

numerical_features = X.select_dtypes(
    include=["number"]
).columns.tolist()

categorical_features = X.select_dtypes(
    include=["object", "category", "bool"]
).columns.tolist()

print("\nNumerical features:")
print(numerical_features)

print("\nCategorical features:")
print(categorical_features)


# ==========================================
# 7. SPLIT TRAINING AND TESTING DATA
# ==========================================

print("\nSplitting dataset...")

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42,
    stratify=y
)

print("Training records:", len(X_train))
print("Testing records:", len(X_test))


# ==========================================
# 8. CREATE PREPROCESSING PIPELINE
# ==========================================

print("\nCreating preprocessing pipeline...")

preprocessor = ColumnTransformer(

    transformers=[

        (
            "numerical",
            StandardScaler(),
            numerical_features
        ),

        (
            "categorical",
            OneHotEncoder(handle_unknown="ignore"),
            categorical_features
        )

    ]
)


# ==========================================
# 9. FIT AND TRANSFORM TRAINING DATA
# ==========================================

print("\nProcessing training data...")

X_train_processed = preprocessor.fit_transform(
    X_train
)


# ==========================================
# 10. TRANSFORM TESTING DATA
# ==========================================

print("\nProcessing testing data...")

X_test_processed = preprocessor.transform(
    X_test
)


# ==========================================
# 11. CONVERT TO SPARSE MATRIX
# ==========================================

if not issparse(X_train_processed):
    X_train_processed = csr_matrix(X_train_processed)

if not issparse(X_test_processed):
    X_test_processed = csr_matrix(X_test_processed)


# ==========================================
# 12. CREATE OUTPUT DIRECTORIES
# ==========================================

os.makedirs(OUTPUT_DIR, exist_ok=True)

os.makedirs(ARTIFACT_DIR, exist_ok=True)


# ==========================================
# 13. SAVE PROCESSED FEATURES
# ==========================================

print("\nSaving processed datasets...")

save_npz(
    OUTPUT_DIR / "X_train.npz",
    X_train_processed
)

save_npz(
    OUTPUT_DIR / "X_test.npz",
    X_test_processed
)


# ==========================================
# 14. SAVE TARGET VARIABLES
# ==========================================

y_train.to_csv(
    OUTPUT_DIR / "y_train.csv",
    index=False
)

y_test.to_csv(
    OUTPUT_DIR / "y_test.csv",
    index=False
)


# ==========================================
# 15. SAVE PREPROCESSING OBJECT
# ==========================================

joblib.dump(
    preprocessor,
    ARTIFACT_DIR / "preprocessor.joblib"
)


# ==========================================
# 16. DISPLAY FINAL RESULTS
# ==========================================

print("\n========== FEATURE ENGINEERING RESULTS ==========")

print("Original dataset:", df.shape)

print("Training features:", X_train_processed.shape)

print("Testing features:", X_test_processed.shape)

print("Training targets:", y_train.shape)

print("Testing targets:", y_test.shape)

print("\nPreprocessing object saved successfully.")

print("\nFeature engineering completed successfully!")
