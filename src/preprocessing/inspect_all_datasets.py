
import pandas as pd
from pathlib import Path

DATA_DIR = Path("data/raw")

files = sorted(DATA_DIR.glob("*.csv"))

if not files:
    raise FileNotFoundError("No CSV files found in data/raw")

reference_features = None
all_schemas_match = True

print("=" * 65)
print("THREATLENS AI - FULL DATASET INSPECTION")
print("=" * 65)

for file_path in files:

    print("\n" + "=" * 65)
    print("FILE:", file_path.name)

    # Read only the header first
    header = pd.read_csv(file_path, nrows=0)
    original_columns = list(header.columns)
    cleaned_columns = [col.strip() for col in original_columns]

    if "Label" not in cleaned_columns:
        print("ERROR: Label column not found!")
        continue

    label_column = original_columns[cleaned_columns.index("Label")]

    # Read only the label column to save memory
    labels = pd.read_csv(
        file_path,
        usecols=[label_column]
    )

    labels.columns = ["Label"]
    labels["Label"] = labels["Label"].astype(str).str.strip()

    print("Total records:", len(labels))
    print("\nAttack category distribution:")
    print(labels["Label"].value_counts().to_string())

    # Compare feature schemas
    feature_columns = [
        col for col in cleaned_columns
        if col not in ["Label", "Source_Dataset"]
    ]

    print("\nNumber of features:", len(feature_columns))

    if reference_features is None:
        reference_features = feature_columns
    elif set(feature_columns) != set(reference_features):
        all_schemas_match = False
        print("WARNING: Feature columns differ from first dataset.")

        print("Missing columns:", set(reference_features) - set(feature_columns))
        print("Extra columns:", set(feature_columns) - set(reference_features))
    else:
        print("Feature schema matches the first dataset.")

print("\n" + "=" * 65)
print("FINAL INSPECTION SUMMARY")
print("=" * 65)

print("CSV files found:", len(files))
print("Expected CSV files: 8")
print("All feature schemas match:", all_schemas_match)
