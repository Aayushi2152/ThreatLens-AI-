
import pandas as pd
from pathlib import Path

INPUT_FILE = Path("data/processed/combined_all8_raw.csv")
OUTPUT_FILE = Path("data/processed/combined_all8_labeled.csv")

df = pd.read_csv(INPUT_FILE, low_memory=False)

df["Label"] = df["Label"].astype(str).str.strip()

label_mapping = {
    "Web Attack ï¿½ Brute Force": "Web Attack - Brute Force",
    "Web Attack � Brute Force": "Web Attack - Brute Force",

    "Web Attack ï¿½ Sql Injection": "Web Attack - SQL Injection",
    "Web Attack � Sql Injection": "Web Attack - SQL Injection",

    "Web Attack ï¿½ XSS": "Web Attack - XSS",
    "Web Attack � XSS": "Web Attack - XSS"
}

df["Label"] = df["Label"].replace(label_mapping)

print("=" * 65)
print("THREATLENS AI - LABEL NORMALIZATION")
print("=" * 65)

print("\nNormalized label distribution:")
print(df["Label"].value_counts().to_string())

print("\nTotal unique labels:", df["Label"].nunique())

df.to_csv(OUTPUT_FILE, index=False)

print("\nSaved normalized dataset to:", OUTPUT_FILE)
print("Total records:", len(df))
