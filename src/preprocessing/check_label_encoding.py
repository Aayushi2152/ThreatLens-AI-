
import pandas as pd
from pathlib import Path

files = sorted(Path("data/raw").glob("*.csv"))

print("=" * 65)
print("THREATLENS AI - LABEL ENCODING INSPECTION")
print("=" * 65)

for file_path in files:
    if "WebAttacks" not in file_path.name:
        continue

    print("\nFILE:", file_path.name)

    for encoding in ["utf-8", "cp1252", "latin1"]:
        try:
            df = pd.read_csv(
                file_path,
                usecols=lambda col: col.strip() == "Label",
                encoding=encoding,
                encoding_errors="replace",
                low_memory=False
            )

            df.columns = df.columns.str.strip()

            print(f"\nEncoding: {encoding}")
            for label in sorted(df["Label"].astype(str).unique()):
                print(repr(label))

        except Exception as error:
            print(f"{encoding} failed: {error}")
