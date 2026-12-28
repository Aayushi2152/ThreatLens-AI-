
import pandas as pd
import numpy as np
import joblib

from pathlib import Path
from sklearn.impute import SimpleImputer

DATA_DIR = Path("data/processed")
ARTIFACT_DIR = Path("artifacts")

TRAIN_FILE = DATA_DIR / "train_grouped.csv.gz"
OUTPUT_FILE = ARTIFACT_DIR / "grouped_preprocessor.pkl"

ARTIFACT_DIR.mkdir(parents=True, exist_ok=True)

print("=" * 65)
print("THREATLENS AI - FITTING TRAINING DATA PREPROCESSOR")
print("=" * 65)

# Read column names first
columns = pd.read_csv(TRAIN_FILE, nrows=0).columns.tolist()

# Exclude labels and metadata
excluded = ["Label", "Source_Dataset", "Feature_Group_ID"]

feature_columns = [
    col for col in columns if col not in excluded
]

print("\nLoading training features...")

X_train = pd.read_csv(
    TRAIN_FILE,
    usecols=feature_columns
)

print("Training records:", len(X_train))
print("Features:", len(feature_columns))

# Convert infinite values into missing values
X_train = X_train.replace([np.inf, -np.inf], np.nan)

print("\nMissing values after infinity conversion:",
      X_train.isna().sum().sum())

# Fit only on training data
print("\nFitting median imputer...")

imputer = SimpleImputer(strategy="median")

imputer.fit(X_train)

# Save fitted preprocessing artifact and feature order
preprocessor = {
    "imputer": imputer,
    "feature_columns": feature_columns
}

joblib.dump(preprocessor, OUTPUT_FILE)

print("\n========== PREPROCESSING SUMMARY ==========")
print("Imputation strategy: Median")
print("Fitted records:", len(X_train))
print("Fitted features:", len(feature_columns))
print("Training-only fitting: Yes")

print("\nArtifact saved:", OUTPUT_FILE)
print("\nPreprocessor fitted successfully.")
