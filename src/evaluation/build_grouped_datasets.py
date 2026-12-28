
import pandas as pd
from pathlib import Path

DATA_DIR = Path("data/processed")

SOURCE_FILE = DATA_DIR / "combined_all8_modeling.csv.gz"
TRAIN_IDS_FILE = DATA_DIR / "train_group_ids.csv.gz"
TEST_IDS_FILE = DATA_DIR / "test_group_ids.csv.gz"

TRAIN_OUTPUT = DATA_DIR / "train_grouped.csv.gz"
TEST_OUTPUT = DATA_DIR / "test_grouped.csv.gz"

print("=" * 65)
print("THREATLENS AI - BUILDING GROUPED DATASETS")
print("=" * 65)

# Load the group IDs
train_ids = pd.read_csv(TRAIN_IDS_FILE)["Feature_Group_ID"]
test_ids = pd.read_csv(TEST_IDS_FILE)["Feature_Group_ID"]

# Load the original modeling dataset
print("\nLoading original dataset...")
df = pd.read_csv(SOURCE_FILE)

print("Original records:", len(df))

# Assign every record using its feature group ID
print("\nAssigning records to training and testing sets...")

train_mask = df["Feature_Group_ID"].isin(train_ids)

train_df = df.loc[train_mask].copy()
test_df = df.loc[~train_mask].copy()

# Verify that all testing groups belong to the saved test IDs
if not test_df["Feature_Group_ID"].isin(test_ids).all():
    raise ValueError("Unexpected feature groups found in testing data.")

# Save datasets
print("\nSaving training dataset...")
train_df.to_csv(
    TRAIN_OUTPUT,
    index=False,
    compression="gzip"
)

print("Saving testing dataset...")
test_df.to_csv(
    TEST_OUTPUT,
    index=False,
    compression="gzip"
)

# Verify group overlap
train_groups = set(train_df["Feature_Group_ID"])
test_groups = set(test_df["Feature_Group_ID"])

overlap = train_groups.intersection(test_groups)

print("\n========== FINAL VERIFICATION ==========")
print("Training records:", len(train_df))
print("Testing records:", len(test_df))
print("Training unique groups:", len(train_groups))
print("Testing unique groups:", len(test_groups))
print("Overlapping groups:", len(overlap))

print("\nTraining label distribution:")
print(train_df["Label"].value_counts().to_string())

print("\nTesting label distribution:")
print(test_df["Label"].value_counts().to_string())

if len(overlap) != 0:
    raise ValueError("Group leakage detected!")

print("\n========== OUTPUT FILES ==========")
print(TRAIN_OUTPUT)
print(TEST_OUTPUT)

print("\nGrouped datasets created successfully.")
