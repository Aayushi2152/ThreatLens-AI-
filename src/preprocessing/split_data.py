
import pandas as pd
from pathlib import Path
from sklearn.model_selection import train_test_split

# File paths
INPUT_FILE = Path("data/processed/combined_cleaned.csv")
OUTPUT_DIR = Path("data/processed")

print("Loading cleaned dataset...")

data = pd.read_csv(INPUT_FILE)

print("Original dataset shape:", data.shape)

# Split while preserving class proportions
train_data, test_data = train_test_split(
    data,
    test_size=0.20,
    random_state=42,
    stratify=data["Label"]
)

# Save datasets
train_data.to_csv(
    OUTPUT_DIR / "train.csv",
    index=False
)

test_data.to_csv(
    OUTPUT_DIR / "test.csv",
    index=False
)

# Display results
print("\nTraining dataset:", train_data.shape)
print("Testing dataset:", test_data.shape)

print("\nTraining label distribution:")
print(train_data["Label"].value_counts())

print("\nTesting label distribution:")
print(test_data["Label"].value_counts())

print("\nTraining percentage:", round(len(train_data) / len(data) * 100, 2))
print("Testing percentage:", round(len(test_data) / len(data) * 100, 2))

print("\nTrain and test files saved successfully!")
