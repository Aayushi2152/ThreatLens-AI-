
import pandas as pd
import numpy as np
import joblib

from pathlib import Path

DATA_DIR = Path("data/processed")
ARTIFACT_DIR = Path("artifacts")

print("=" * 65)
print("THREATLENS AI - TRANSFORMING GROUPED DATASETS")
print("=" * 65)

# Load the fitted training-only preprocessor
preprocessor = joblib.load(
    ARTIFACT_DIR / "grouped_preprocessor.pkl"
)

imputer = preprocessor["imputer"]
feature_columns = preprocessor["feature_columns"]

def transform_dataset(input_file, output_prefix):
    print(f"\nProcessing {input_file.name}...")

    df = pd.read_csv(input_file)

    y = df["Label"].copy()

    X = df[feature_columns].replace(
        [np.inf, -np.inf], np.nan
    )

    X_transformed = imputer.transform(X)

    X_clean = pd.DataFrame(
        X_transformed,
        columns=feature_columns
    )

    # Save features and labels separately
    X_clean.to_csv(
        DATA_DIR / f"{output_prefix}_X.csv.gz",
        index=False,
        compression="gzip"
    )

    y.to_csv(
        DATA_DIR / f"{output_prefix}_y.csv.gz",
        index=False,
        compression="gzip"
    )

    print("Records:", len(X_clean))
    print("Features:", len(feature_columns))
    print("Remaining missing values:", X_clean.isna().sum().sum())

    return X_clean, y

X_train, y_train = transform_dataset(
    DATA_DIR / "train_grouped.csv.gz", "train"
)

X_test, y_test = transform_dataset(
    DATA_DIR / "test_grouped.csv.gz", "test"
)

print("\n========== FINAL VERIFICATION ==========")
print("Training shape:", X_train.shape)
print("Testing shape:", X_test.shape)
print("Training labels:", y_train.nunique())
print("Testing labels:", y_test.nunique())

print("\nPrepared datasets saved successfully.")
