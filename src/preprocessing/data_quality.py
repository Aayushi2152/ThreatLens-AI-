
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
    df.columns = df.columns.str.strip()

    numeric_cols = df.select_dtypes(include=np.number).columns

    # Missing values by column
    print("\nColumns with missing values:")
    print(df.isnull().sum()[df.isnull().sum() > 0])

    # Infinite values by column
    inf_counts = np.isinf(df[numeric_cols]).sum()
    print("\nColumns with infinite values:")
    print(inf_counts[inf_counts > 0])

    # Duplicate investigation
    print("\nTotal duplicate rows:", df.duplicated().sum())

    print("\nDuplicate rows by label:")
    print(
        df[df.duplicated(keep=False)]["Label"]
        .value_counts()
    )

    # Show example duplicate records
    print("\nExample duplicate records:")
    print(df[df.duplicated(keep=False)].head(5))
