
import pandas as pd
from pathlib import Path

DATA_FILE = Path("data/processed/combined_all8_modeling.csv.gz")

print("=" * 65)
print("THREATLENS AI - GROUP STRUCTURE INSPECTION")
print("=" * 65)

if not DATA_FILE.exists():
    raise FileNotFoundError(f"Dataset not found: {DATA_FILE}")

# Load only metadata columns to reduce memory usage
df = pd.read_csv(
    DATA_FILE,
    compression="gzip",
    usecols=["Label", "Feature_Group_ID", "Source_Dataset"]
)

print(f"\nTotal records: {len(df):,}")
print(f"Unique feature groups: {df['Feature_Group_ID'].nunique():,}")

# Check whether each feature group has only one label
labels_per_group = df.groupby("Feature_Group_ID")["Label"].nunique()
inconsistent_groups = (labels_per_group > 1).sum()

print("\n========== GROUP CONSISTENCY ==========")
print(f"Groups with multiple labels: {inconsistent_groups:,}")

# Count unique feature groups per attack label
unique_groups = df.drop_duplicates(
    subset=["Feature_Group_ID", "Label"]
)

print("\n========== UNIQUE GROUPS PER CLASS ==========")
group_counts = (
    unique_groups.groupby("Label")["Feature_Group_ID"]
    .nunique()
    .sort_values(ascending=False)
)

for label, count in group_counts.items():
    print(f"{label:<30} {count:>12,}")

# Extract capture day from source filename
unique_groups["Capture_Day"] = (
    unique_groups["Source_Dataset"].str.split("-").str[0]
)

print("\n========== CAPTURE DAYS ==========")
print(unique_groups["Capture_Day"].value_counts().to_string())

print("\n========== CLASS DISTRIBUTION BY CAPTURE DAY ==========")
day_class_counts = (
    unique_groups.groupby(["Capture_Day", "Label"])["Feature_Group_ID"]
    .nunique()
    .unstack(fill_value=0)
)

print(day_class_counts.to_string())

print("\n========== INSPECTION COMPLETE ==========")
