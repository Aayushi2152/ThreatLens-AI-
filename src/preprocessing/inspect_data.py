
import pandas as pd
import numpy as np
from pathlib import Path

DATA_DIR = Path("data/raw")

files = [
    "Friday-WorkingHours-Afternoon-DDos.pcap_ISCX.csv",
    "Friday-WorkingHours-Afternoon-PortScan.pcap_ISCX.csv"
]

for filename in files:
    print("\n" + "=" * 60)
    print("DATASET:", filename)
    print("=" * 60)

    df = pd.read_csv(DATA_DIR / filename)

    # Clean column names
    df.columns = df.columns.str.strip()

    print("\nDataset shape:", df.shape)

    # Attack distribution
    print("\nLabel distribution:")
    print(df["Label"].value_counts())

    # Missing values
    print("\nTotal missing values:", df.isnull().sum().sum())

    # Infinite values
    numeric_df = df.select_dtypes(include=np.number)
    print(
        "Total infinite values:",
        np.isinf(numeric_df).sum().sum()
    )

    # Duplicate rows
    print("\nDuplicate rows:", df.duplicated().sum())

    # Data types
    print("\nData types:")
    print(df.dtypes.value_counts())
