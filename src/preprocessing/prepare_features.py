
import pandas as pd
from pathlib import Path
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import LabelEncoder
import joblib

DATA_DIR = Path("data/processed")
ARTIFACT_DIR = Path("artifacts")
ARTIFACT_DIR.mkdir(exist_ok=True)

# Load train and test data
train = pd.read_csv(DATA_DIR / "train.csv")
test = pd.read_csv(DATA_DIR / "test.csv")

# Separate target
y_train = train["Label"]
y_test = test["Label"]

# Remove target and source metadata from features
X_train = train.drop(
    columns=["Label", "Source_Dataset"]
)

X_test = test.drop(
    columns=["Label", "Source_Dataset"]
)

# Encode labels
label_encoder = LabelEncoder()

y_train_encoded = label_encoder.fit_transform(y_train)
y_test_encoded = label_encoder.transform(y_test)

# Impute missing values using training data only
imputer = SimpleImputer(strategy="median")

X_train_imputed = imputer.fit_transform(X_train)
X_test_imputed = imputer.transform(X_test)

# Save processed arrays
joblib.dump(X_train_imputed, DATA_DIR / "X_train.pkl")
joblib.dump(X_test_imputed, DATA_DIR / "X_test.pkl")

joblib.dump(y_train_encoded, DATA_DIR / "y_train.pkl")
joblib.dump(y_test_encoded, DATA_DIR / "y_test.pkl")

# Save preprocessing objects
joblib.dump(imputer, ARTIFACT_DIR / "imputer.pkl")
joblib.dump(label_encoder, ARTIFACT_DIR / "label_encoder.pkl")

# Display information
print("Feature preparation completed!")

print("\nTraining feature shape:", X_train_imputed.shape)
print("Testing feature shape:", X_test_imputed.shape)

print("\nEncoded attack classes:")
for index, label in enumerate(label_encoder.classes_):
    print(label, "=", index)

print("\nRemaining missing values:")
print(pd.isna(X_train_imputed).sum())

print("\nSaved preprocessing artifacts successfully!")
