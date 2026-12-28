
import pandas as pd
import numpy as np
from pathlib import Path

DATA_DIR = Path("data/processed")

train_path = DATA_DIR / "train_grouped.csv.gz"
test_path = DATA_DIR / "test_grouped.csv.gz"

print("=" * 65)
print("THREATLENS AI - FEATURE QUALITY AUDIT")
print("=" * 65)

for name, path in [
    ("TRAINING", train_path),
    ("TESTING", test_path)
]:
    print(f"\n========== {name} DATASET ==========")

    df = pd.read_csv(path)

    # Exclude labels and metadata from model features
    excluded = ["Label", "Source_Dataset", "Feature_Group_ID"]
    feature_columns = [
        col for col in df.columns if col not in excluded
    ]

    X = df[feature_columns]

    print("Records:", len(df))
    print("Feature count:", len(feature_columns))

    non_numeric = X.select_dtypes(
        exclude=[np.number]
    ).columns.tolist()

    print("Non-numeric feature columns:", non_numeric)

    print("Missing feature values:", X.isna().sum().sum())

    numeric_values = X.select_dtypes(
        include=[np.number]
    )

    infinite_count = np.isinf(
        numeric_values.to_numpy()
    ).sum()

    print("Infinite feature values:", infinite_count)

    print("Excluded metadata columns:", excluded)

    if non_numeric:
        print("WARNING: Non-numeric columns require investigation.")

    print(f"{name} feature audit completed.")

print("\nFeature quality audit completed.")
