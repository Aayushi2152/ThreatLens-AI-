
import pandas as pd
from pathlib import Path

TRAIN_FILE = Path("data/processed/train_dataset.csv.gz")
TEST_FILE = Path("data/processed/test_dataset.csv.gz")

CHUNK_SIZE = 100_000

def inspect_dataset(file_path):
    total_rows = 0
    group_ids = set()
    label_counts = {}

    for chunk in pd.read_csv(
        file_path,
        compression="gzip",
        usecols=["Feature_Group_ID", "Label"],
        chunksize=CHUNK_SIZE
    ):
        total_rows += len(chunk)

        group_ids.update(chunk["Feature_Group_ID"].unique())

        counts = chunk["Label"].value_counts()
        for label, count in counts.items():
            label_counts[label] = (
                label_counts.get(label, 0) + count
            )

    return total_rows, group_ids, label_counts


print("=" * 65)
print("THREATLENS AI - DATASET VERIFICATION")
print("=" * 65)

train_rows, train_groups, train_labels = inspect_dataset(TRAIN_FILE)
test_rows, test_groups, test_labels = inspect_dataset(TEST_FILE)

print("\n========== RECORD COUNTS ==========")
print(f"Training records: {train_rows:,}")
print(f"Testing records:  {test_rows:,}")
print(f"Total records:    {train_rows + test_rows:,}")

print("\n========== UNIQUE GROUPS ==========")
print(f"Training groups: {len(train_groups):,}")
print(f"Testing groups:  {len(test_groups):,}")

overlap = train_groups.intersection(test_groups)

print(f"Overlapping groups: {len(overlap):,}")

print("\n========== LABEL COUNTS ==========")
print("\nTraining:")
for label, count in sorted(train_labels.items()):
    print(f"{label:<30} {count:>12,}")

print("\nTesting:")
for label, count in sorted(test_labels.items()):
    print(f"{label:<30} {count:>12,}")

print("\n========== FINAL VALIDATION ==========")

assert train_rows + test_rows == 2_823_723
assert len(overlap) == 0
assert len(train_labels) == 15
assert len(test_labels) == 15

print("Record count: PASS")
print("Group separation: PASS")
print("All 15 labels in training: PASS")
print("All 15 labels in testing: PASS")

print("\nDATASET VERIFICATION SUCCESSFUL!")
