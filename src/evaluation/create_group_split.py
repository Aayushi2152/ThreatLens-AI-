
import pandas as pd
from pathlib import Path
from sklearn.model_selection import train_test_split

DATA_FILE = Path("data/processed/combined_all8_modeling.csv.gz")
OUTPUT_DIR = Path("data/processed")

TRAIN_FILE = OUTPUT_DIR / "train_group_ids.csv.gz"
TEST_FILE = OUTPUT_DIR / "test_group_ids.csv.gz"

print("=" * 65)
print("THREATLENS AI - GROUP-AWARE TRAIN/TEST SPLIT")
print("=" * 65)

# Load only the columns required for splitting
df = pd.read_csv(
    DATA_FILE,
    compression="gzip",
    usecols=["Feature_Group_ID", "Label"]
)

# Keep one row per unique feature group
groups = df.drop_duplicates(subset=["Feature_Group_ID"]).copy()

# Verify that every group has exactly one label
if groups["Feature_Group_ID"].duplicated().any():
    raise ValueError("Duplicate feature group IDs found.")

print(f"\nTotal original records: {len(df):,}")
print(f"Unique feature groups: {len(groups):,}")

# Stratified split at the unique feature-group level
train_groups, test_groups = train_test_split(
    groups,
    test_size=0.20,
    random_state=42,
    stratify=groups["Label"]
)

# Save only group IDs. Original dataset remains unchanged.
train_groups[["Feature_Group_ID"]].to_csv(
    TRAIN_FILE,
    index=False,
    compression="gzip"
)

test_groups[["Feature_Group_ID"]].to_csv(
    TEST_FILE,
    index=False,
    compression="gzip"
)

print("\n========== SPLIT SUMMARY ==========")
print(f"Training groups: {len(train_groups):,}")
print(f"Testing groups:  {len(test_groups):,}")

print("\n========== TRAINING CLASS DISTRIBUTION ==========")
print(train_groups["Label"].value_counts().to_string())

print("\n========== TESTING CLASS DISTRIBUTION ==========")
print(test_groups["Label"].value_counts().to_string())

# Verify no feature group appears in both sets
overlap = set(train_groups["Feature_Group_ID"]) & set(
    test_groups["Feature_Group_ID"]
)

print("\n========== LEAKAGE CHECK ==========")
print(f"Overlapping feature groups: {len(overlap)}")

if len(overlap) != 0:
    raise ValueError("Feature-group leakage detected!")

print("\n========== FILES SAVED ==========")
print(TRAIN_FILE)
print(TEST_FILE)

print("\nGroup-aware split completed successfully.")
