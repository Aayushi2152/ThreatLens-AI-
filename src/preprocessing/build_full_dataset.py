
import pandas as pd
from pathlib import Path

RAW_DIR = Path("data/raw")
OUTPUT_DIR = Path("data/processed")

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

files = sorted(RAW_DIR.glob("*.csv"))

if len(files) != 8:
    raise ValueError(
        f"Expected 8 CSV files, found {len(files)}"
    )

datasets = []

print("=" * 70)
print("THREATLENS AI - BUILDING FULL CIC-IDS2017 DATASET")
print("=" * 70)

for file_path in files:
    print(f"\nReading: {file_path.name}")

    df = pd.read_csv(
        file_path,
        low_memory=False,
        encoding="cp1252"
    )

    # Normalize column names and label whitespace.
    df.columns = df.columns.str.strip()

    if "Label" not in df.columns:
        raise ValueError(f"Label column missing: {file_path.name}")

    df["Label"] = df["Label"].astype(str).str.strip()

    # Preserve source information for later evaluation.
    df["Source_Dataset"] = file_path.name

    print("Records:", len(df))
    print("Labels:", df["Label"].nunique())

    datasets.append(df)

print("\nCombining all datasets...")

combined = pd.concat(
    datasets,
    ignore_index=True,
    sort=False
)

# Normalize feature values to numeric.
# Invalid numeric values become NaN and will be handled later.
feature_columns = [
    col for col in combined.columns
    if col not in ["Label", "Source_Dataset"]
]

for col in feature_columns:
    combined[col] = pd.to_numeric(
        combined[col],
        errors="coerce"
    )

output_path = OUTPUT_DIR / "combined_all8_raw.csv"

combined.to_csv(output_path, index=False)

print("\n" + "=" * 70)
print("DATASET BUILD COMPLETE")
print("=" * 70)

print("Total records:", len(combined))
print("Total features:", len(feature_columns))
print("Total labels:", combined["Label"].nunique())

print("\nLabel distribution:")
print(combined["Label"].value_counts().to_string())

print("\nMissing values:", int(combined[feature_columns].isna().sum().sum()))
print("Infinite values:", int(combined[feature_columns].isin([float("inf"), float("-inf")]).sum().sum()))

print("\nSaved to:", output_path)
