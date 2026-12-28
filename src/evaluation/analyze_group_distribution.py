
import pandas as pd

DATA_PATH = "data/processed/combined_all8_modeling.csv.gz"

print("=" * 65)
print("THREATLENS AI - GROUP DISTRIBUTION ANALYSIS")
print("=" * 65)

df = pd.read_csv(DATA_PATH, usecols=["Feature_Group_ID", "Label"])

# One row per unique feature group
groups = df.drop_duplicates(subset=["Feature_Group_ID"])

print("\nTotal records:", len(df))
print("Unique feature groups:", len(groups))

print("\nUnique feature groups per attack category:")
group_counts = (
    groups["Label"]
    .value_counts()
    .sort_values(ascending=False)
)

print(group_counts.to_string())

print("\nSmallest class group count:", group_counts.min())

print("\nClasses with fewer than 2 groups:")
print(group_counts[group_counts < 2])

print("\nClasses with fewer than 10 groups:")
print(group_counts[group_counts < 10])

print("\nGroup distribution analysis completed.")
