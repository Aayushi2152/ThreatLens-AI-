
import pandas as pd
from pathlib import Path

DATA_DIR = Path("data/processed")

train = pd.read_csv(DATA_DIR / "train.csv")
test = pd.read_csv(DATA_DIR / "test.csv")

# Exclude target and source metadata
feature_columns = [
    col for col in train.columns
    if col not in ["Label", "Source_Dataset"]
]

# Compare complete feature records
train_keys = pd.MultiIndex.from_frame(
    train[feature_columns]
)

test_keys = pd.MultiIndex.from_frame(
    test[feature_columns]
)

overlap = train_keys.isin(test_keys)

print("Training records:", len(train))
print("Testing records:", len(test))

print(
    "Training records also present in test:",
    overlap.sum()
)

print(
    "Leakage percentage:",
    round(overlap.mean() * 100, 4), "%"
)
