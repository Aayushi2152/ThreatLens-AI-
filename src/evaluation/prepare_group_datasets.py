
import pandas as pd
import gzip
from pathlib import Path

SOURCE_FILE = Path("data/processed/combined_all8_modeling.csv.gz")

TRAIN_IDS_FILE = Path("data/processed/train_group_ids.csv.gz")
TEST_IDS_FILE = Path("data/processed/test_group_ids.csv.gz")

TRAIN_OUTPUT = Path("data/processed/train_dataset.csv.gz")
TEST_OUTPUT = Path("data/processed/test_dataset.csv.gz")

CHUNK_SIZE = 100_000

print("=" * 65)
print("THREATLENS AI - PREPARING GROUP-AWARE DATASETS")
print("=" * 65)

# Load training and testing group IDs
train_ids = set(
    pd.read_csv(TRAIN_IDS_FILE)["Feature_Group_ID"]
)

test_ids = set(
    pd.read_csv(TEST_IDS_FILE)["Feature_Group_ID"]
)

print(f"\nTraining feature groups: {len(train_ids):,}")
print(f"Testing feature groups:  {len(test_ids):,}")

# Verify no overlap
overlap = train_ids.intersection(test_ids)

if overlap:
    raise ValueError("Training and testing groups overlap!")

# Remove old outputs if present
for output in [TRAIN_OUTPUT, TEST_OUTPUT]:
    if output.exists():
        output.unlink()

train_count = 0
test_count = 0
chunk_number = 0

# Stream source data in chunks and write compressed outputs
with gzip.open(TRAIN_OUTPUT, "wt", newline="", encoding="utf-8") as train_file, \
     gzip.open(TEST_OUTPUT, "wt", newline="", encoding="utf-8") as test_file:

    for chunk in pd.read_csv(
        SOURCE_FILE,
        compression="gzip",
        chunksize=CHUNK_SIZE
    ):

        chunk_number += 1

        train_mask = chunk["Feature_Group_ID"].isin(train_ids)
        test_mask = chunk["Feature_Group_ID"].isin(test_ids)

        train_chunk = chunk.loc[train_mask]
        test_chunk = chunk.loc[test_mask]

        if not train_chunk.empty:
            train_chunk.to_csv(
                train_file,
                index=False,
                header=(train_count == 0)
            )
            train_count += len(train_chunk)

        if not test_chunk.empty:
            test_chunk.to_csv(
                test_file,
                index=False,
                header=(test_count == 0)
            )
            test_count += len(test_chunk)

        print(
            f"Processed chunk {chunk_number} | "
            f"Training rows: {train_count:,} | "
            f"Testing rows: {test_count:,}"
        )

print("\n========== FINAL DATASET SUMMARY ==========")
print(f"Training records: {train_count:,}")
print(f"Testing records:  {test_count:,}")
print(f"Total records:    {train_count + test_count:,}")

print("\n========== FILES SAVED ==========")
print(TRAIN_OUTPUT)
print(TEST_OUTPUT)

print("\nGroup-aware dataset preparation completed.")
