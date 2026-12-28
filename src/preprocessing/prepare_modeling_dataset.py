
import pandas as pd
from pathlib import Path

INPUT_FILE = Path("data/processed/combined_all8_labeled.csv")
OUTPUT_FILE = Path("data/processed/combined_all8_modeling.csv.gz")

print("=" * 70)
print("THREATLENS AI - PREPARING MODELING DATASET")
print("=" * 70)

df = pd.read_csv(INPUT_FILE, low_memory=False)

feature_columns = [
    col for col in df.columns
    if col not in ["Label", "Source_Dataset"]
]

print("\nOriginal records:", len(df))
print("Feature columns:", len(feature_columns))

# Create a stable fingerprint for each feature row.
# Identical feature rows receive the same group ID.
df["Feature_Group_ID"] = pd.util.hash_pandas_object(
    df[feature_columns],
    index=False
).values

# Find feature groups with more than one distinct label.
label_counts = (
    df.groupby("Feature_Group_ID")["Label"]
    .nunique()
)

conflicting_ids = label_counts[
    label_counts > 1
].index

conflict_mask = df["Feature_Group_ID"].isin(conflicting_ids)

conflicts = df[conflict_mask].copy()
modeling_df = df[~conflict_mask].copy()

print("\n========== CONFLICT SUMMARY ==========")
print("Conflicting feature groups:", len(conflicting_ids))
print("Records excluded from primary modeling:", len(conflicts))

print("\n========== MODELING DATASET ==========")
print("Remaining records:", len(modeling_df))
print("Unique feature groups:", modeling_df["Feature_Group_ID"].nunique())

print("\nLabel distribution:")
print(modeling_df["Label"].value_counts().to_string())

print("\nSource dataset distribution:")
print(modeling_df["Source_Dataset"].value_counts().to_string())

# Preserve the conflicting records separately for analysis.
conflict_output = Path("reports/ambiguous_records.csv.gz")
conflicts.to_csv(
    conflict_output,
    index=False,
    compression="gzip"
)

# Save the modeling dataset.
modeling_df.to_csv(
    OUTPUT_FILE,
    index=False,
    compression="gzip"
)

print("\n========== FILES SAVED ==========")
print("Modeling dataset:", OUTPUT_FILE)
print("Ambiguous records:", conflict_output)
print("Original dataset remains unchanged.")
