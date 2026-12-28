
import pandas as pd
import numpy as np
from pathlib import Path

DATA_DIR = Path("data/raw")
OUTPUT_DIR = Path("data/processed")

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

files = [
    "Friday-WorkingHours-Afternoon-DDos.pcap_ISCX.csv",
    "Friday-WorkingHours-Afternoon-PortScan.pcap_ISCX.csv"
]

dataframes = []

# Step 1: Load both datasets
for filename in files:
    file_path = DATA_DIR / filename

    print("Loading:", filename)

    df = pd.read_csv(file_path)

    # Step 2: Clean column names
    df.columns = df.columns.str.strip()

    # Step 3: Add source information
    df["Source_Dataset"] = filename

    dataframes.append(df)

# Step 4: Combine datasets
data = pd.concat(dataframes, ignore_index=True)

print("\nCombined shape before cleaning:", data.shape)

# Step 5: Remove exact duplicate feature records
# Keep one copy of each identical feature vector.
# Source_Dataset is excluded from duplicate comparison.
feature_columns = [
    col for col in data.columns
    if col not in ["Label", "Source_Dataset"]
]

before = len(data)

data = data.drop_duplicates(
    subset=feature_columns + ["Label"]
).copy()

print("Duplicate rows removed:", before - len(data))

# Step 6: Convert infinite values into NaN
numeric_columns = data.select_dtypes(
    include=np.number
).columns

data[numeric_columns] = data[numeric_columns].replace(
    [np.inf, -np.inf], np.nan
)

# Step 7: Remove rows with missing target labels
data = data.dropna(subset=["Label"]).copy()

# Step 8: Display data quality
print("\nMissing values after infinity conversion:")
print(data.isnull().sum().sum())

print("\nLabel distribution after duplicate removal:")
print(data["Label"].value_counts())

print("\nFinal shape:", data.shape)

# Step 9: Save intermediate cleaned dataset
output_file = OUTPUT_DIR / "combined_cleaned.csv"

data.to_csv(output_file, index=False)

print("\nCleaned dataset saved to:", output_file)
