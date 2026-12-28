
import pandas as pd
from pathlib import Path

DATA_DIR = Path("data/raw")

files = [
    "Friday-WorkingHours-Afternoon-DDos.pcap_ISCX.csv",
    "Friday-WorkingHours-Afternoon-PortScan.pcap_ISCX.csv"
]

datasets = []

for filename in files:
    df = pd.read_csv(DATA_DIR / filename)
    df.columns = df.columns.str.strip()

    # Keep the source filename for investigation
    df["Source_Dataset"] = filename
    datasets.append(df)

# Combine both datasets
combined = pd.concat(datasets, ignore_index=True)

# Separate features and target
features = combined.drop(
    columns=["Label", "Source_Dataset"]
)

# Check whether identical features have different labels
label_counts = combined.groupby(
    list(features.columns),
    dropna=False
)["Label"].nunique()

conflicting_groups = label_counts[label_counts > 1]

print("Combined dataset shape:", combined.shape)

print("\nDuplicate rows across combined datasets:")
print(combined.duplicated(
    subset=features.columns.tolist()
).sum())

print("\nNumber of feature groups with conflicting labels:")
print(len(conflicting_groups))

print("\nLabel distribution after combining:")
print(combined["Label"].value_counts())

print("\nDuplicate groups by label:")
print(
    combined.groupby(
        list(features.columns),
        dropna=False
    )["Label"].first().value_counts()
)
