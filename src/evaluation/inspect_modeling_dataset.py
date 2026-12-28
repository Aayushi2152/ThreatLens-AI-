
import pandas as pd
from pathlib import Path

DATA_PATH = Path("data/processed/combined_all8_modeling.csv.gz")

print("=" * 65)
print("THREATLENS AI - MODELING DATASET VERIFICATION")
print("=" * 65)

if not DATA_PATH.exists():
    raise FileNotFoundError(f"Dataset not found: {DATA_PATH}")

df = pd.read_csv(DATA_PATH)

print("\nDataset shape:", df.shape)
print("\nColumns:", len(df.columns))

print("\nLabel distribution:")
print(df["Label"].value_counts())

print("\nSource dataset distribution:")
print(df["Source_Dataset"].value_counts())

print("\nFeature group information:")
print("Unique feature groups:", df["Feature_Group_ID"].nunique())
print("Missing group IDs:", df["Feature_Group_ID"].isna().sum())

print("\nMissing values:", df.isna().sum().sum())

print("\nDuplicate feature-group labels check:")
labels_per_group = df.groupby("Feature_Group_ID")["Label"].nunique()
print("Groups with multiple labels:", (labels_per_group > 1).sum())

print("\nDataset verification completed.")
