
import pandas as pd
from pathlib import Path

FILE = Path("data/processed/combined_all8_labeled.csv")

print("=" * 70)
print("THREATLENS AI - DUPLICATE RECORD ANALYSIS")
print("=" * 70)

df = pd.read_csv(FILE, low_memory=False)

feature_columns = [
    col for col in df.columns
    if col not in ["Label", "Source_Dataset"]
]

print("\nTotal records:", len(df))
print("Feature columns:", len(feature_columns))

# Exact duplicate feature rows, ignoring labels and source metadata.
duplicate_features = df.duplicated(
    subset=feature_columns,
    keep=False
)

print(
    "\nRecords belonging to duplicate feature groups:",
    int(duplicate_features.sum())
)

# Exact duplicate feature + label combinations.
duplicate_feature_label = df.duplicated(
    subset=feature_columns + ["Label"],
    keep=False
)

print(
    "Records belonging to duplicate feature + label groups:",
    int(duplicate_feature_label.sum())
)

# Conflicting labels for identical feature rows.
label_counts = (
    df.groupby(feature_columns, dropna=False)["Label"]
    .nunique()
)

conflicting_groups = int((label_counts > 1).sum())

print(
    "\nFeature groups with conflicting labels:",
    conflicting_groups
)

# Show duplicate counts by source file.
print("\nDuplicate feature records by source dataset:")

duplicate_by_source = (
    df.assign(Duplicate_Features=duplicate_features)
    .groupby("Source_Dataset")["Duplicate_Features"]
    .sum()
)

print(duplicate_by_source.to_string())

print("\nAnalysis completed. No records were deleted.")
