
import pandas as pd
from pathlib import Path

FILE = Path("data/processed/combined_all8_labeled.csv")

print("=" * 70)
print("THREATLENS AI - CONFLICTING LABEL INVESTIGATION")
print("=" * 70)

df = pd.read_csv(FILE, low_memory=False)

feature_columns = [
    col for col in df.columns
    if col not in ["Label", "Source_Dataset"]
]

print("\nTotal records:", len(df))

# Replace infinity with NaN for consistent grouping.
df[feature_columns] = df[feature_columns].replace(
    [float("inf"), float("-inf")],
    float("nan")
)

# Identify feature groups containing multiple labels.
label_counts = (
    df.groupby(feature_columns, dropna=False)["Label"]
    .transform("nunique")
)

conflicts = df[label_counts > 1].copy()

print(
    "\nRecords involved in conflicting label groups:",
    len(conflicts)
)

print(
    "Number of conflicting feature groups:",
    conflicts.groupby(feature_columns, dropna=False).ngroups
)

print("\nConflicting label combinations:")

combinations = (
    conflicts.groupby(feature_columns, dropna=False)["Label"]
    .agg(lambda labels: " | ".join(sorted(set(labels))))
    .value_counts()
)

print(combinations.head(20).to_string())

print("\nIndividual labels involved:")
print(conflicts["Label"].value_counts().to_string())

print("\nSource dataset distribution:")
print(conflicts["Source_Dataset"].value_counts().to_string())

# Save a sample for further inspection.
output = Path("reports/conflicting_labels_sample.csv")
output.parent.mkdir(parents=True, exist_ok=True)

conflicts.head(100).to_csv(output, index=False)

print("\nSample saved to:", output)
print("Original dataset remains unchanged.")
