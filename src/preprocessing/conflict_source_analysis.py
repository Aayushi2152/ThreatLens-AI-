
import pandas as pd
from pathlib import Path

FILE = Path("data/processed/combined_all8_labeled.csv")

df = pd.read_csv(FILE, low_memory=False)

features = [
    col for col in df.columns
    if col not in ["Label", "Source_Dataset"]
]

# Normalize infinity and missing values consistently.
df[features] = df[features].replace(
    [float("inf"), float("-inf")],
    float("nan")
)

# Identify feature groups with multiple labels.
grouped = df.groupby(features, dropna=False)

label_counts = grouped["Label"].transform("nunique")
conflicts = df[label_counts > 1].copy()

# Count distinct labels and source files for each feature group.
conflict_summary = (
    conflicts.groupby(features, dropna=False)
    .agg(
        Labels=("Label", lambda x: sorted(set(x))),
        Sources=("Source_Dataset", lambda x: sorted(set(x))),
        Records=("Label", "size")
    )
    .reset_index()
)

conflict_summary["Number_of_Sources"] = (
    conflict_summary["Sources"].apply(len)
)

print("=" * 70)
print("THREATLENS AI - CONFLICT SOURCE ANALYSIS")
print("=" * 70)

print("\nTotal conflicting groups:", len(conflict_summary))

print("\nGroups appearing in multiple source files:")
print(
    conflict_summary["Number_of_Sources"]
    .value_counts()
    .sort_index()
    .to_string()
)

print("\nMost frequent conflicting groups:")
print(
    conflict_summary[
        ["Labels", "Sources", "Records", "Number_of_Sources"]
    ]
    .sort_values("Records", ascending=False)
    .head(15)
    .to_string(index=False)
)

output = Path("reports/conflict_source_analysis.csv")
conflict_summary.to_csv(output, index=False)

print("\nDetailed report saved to:", output)
