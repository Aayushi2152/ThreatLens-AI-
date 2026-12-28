
import time
import joblib
import numpy as np
import pandas as pd

from pathlib import Path
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    classification_report,
    confusion_matrix
)
from xgboost import XGBClassifier

TRAIN_FILE = Path("data/processed/train_dataset.csv.gz")
TEST_FILE = Path("data/processed/test_dataset.csv.gz")

ARTIFACT_DIR = Path("artifacts")
REPORT_DIR = Path("reports")

ARTIFACT_DIR.mkdir(exist_ok=True)
REPORT_DIR.mkdir(exist_ok=True)

print("=" * 70)
print("THREATLENS AI - FULL MULTICLASS XGBOOST TRAINING")
print("=" * 70)

start_time = time.time()

# Load datasets
print("\nLoading training dataset...")
train_df = pd.read_csv(TRAIN_FILE, compression="gzip")

print("Loading testing dataset...")
test_df = pd.read_csv(TEST_FILE, compression="gzip")

print(f"\nTraining records: {len(train_df):,}")
print(f"Testing records: {len(test_df):,}")

# Exclude metadata and labels
excluded_columns = [
    "Label",
    "Source_Dataset",
    "Feature_Group_ID"
]

feature_columns = [
    col for col in train_df.columns
    if col not in excluded_columns
]

if feature_columns != [
    col for col in test_df.columns
    if col not in excluded_columns
]:
    raise ValueError("Feature columns do not match!")

print("Number of features:", len(feature_columns))

# Prepare features
print("\nPreparing features...")

X_train = (
    train_df[feature_columns]
    .apply(pd.to_numeric, errors="coerce")
    .replace([np.inf, -np.inf], np.nan)
    .to_numpy(dtype=np.float32)
)

X_test = (
    test_df[feature_columns]
    .apply(pd.to_numeric, errors="coerce")
    .replace([np.inf, -np.inf], np.nan)
    .to_numpy(dtype=np.float32)
)

y_train_raw = train_df["Label"].astype(str)
y_test_raw = test_df["Label"].astype(str)

del train_df, test_df

# Encode labels
encoder = LabelEncoder()
y_train = encoder.fit_transform(y_train_raw)

unknown_labels = set(y_test_raw) - set(encoder.classes_)

if unknown_labels:
    raise ValueError(f"Unknown test labels: {unknown_labels}")

y_test = encoder.transform(y_test_raw)

print("\nNumber of classes:", len(encoder.classes_))
print("Classes:", list(encoder.classes_))

# Fit imputer on training data only
print("\nFitting median imputer...")

imputer = SimpleImputer(strategy="median")

X_train = imputer.fit_transform(X_train).astype(np.float32)
X_test = imputer.transform(X_test).astype(np.float32)

print("Imputation completed.")

# Initialize model
model = XGBClassifier(
    objective="multi:softprob",
    num_class=len(encoder.classes_),
    n_estimators=200,
    max_depth=8,
    learning_rate=0.1,
    subsample=0.8,
    colsample_bytree=0.8,
    eval_metric="mlogloss",
    tree_method="hist",
    max_bin=256,
    random_state=42,
    n_jobs=-1
)

# Train
print("\n========== TRAINING XGBOOST ==========")
print("Training samples:", len(X_train))
print("Features:", X_train.shape[1])

training_start = time.time()

model.fit(X_train, y_train)

training_time = time.time() - training_start

# Predict
print("\nGenerating predictions...")

prediction_start = time.time()
y_pred = model.predict(X_test)
inference_time = time.time() - prediction_start

# Evaluate
print("\n========== XGBOOST RESULTS ==========")

accuracy = accuracy_score(y_test, y_pred)
precision = precision_score(
    y_test, y_pred, average="macro", zero_division=0
)
recall = recall_score(
    y_test, y_pred, average="macro", zero_division=0
)
macro_f1 = f1_score(
    y_test, y_pred, average="macro", zero_division=0
)
weighted_f1 = f1_score(
    y_test, y_pred, average="weighted", zero_division=0
)

print(f"Accuracy:          {accuracy:.6f}")
print(f"Precision (macro): {precision:.6f}")
print(f"Recall (macro):    {recall:.6f}")
print(f"F1 (macro):        {macro_f1:.6f}")
print(f"F1 (weighted):     {weighted_f1:.6f}")

report = classification_report(
    y_test,
    y_pred,
    labels=np.arange(len(encoder.classes_)),
    target_names=encoder.classes_,
    digits=4,
    zero_division=0
)

print("\nClassification Report:")
print(report)

# Save confusion matrix
cm = confusion_matrix(
    y_test,
    y_pred,
    labels=np.arange(len(encoder.classes_))
)

pd.DataFrame(
    cm,
    index=encoder.classes_,
    columns=encoder.classes_
).to_csv(REPORT_DIR / "xgboost_multiclass_confusion_matrix.csv")

# Save model and preprocessing objects
joblib.dump(model, ARTIFACT_DIR / "xgboost_multiclass.pkl")
joblib.dump(imputer, ARTIFACT_DIR / "multiclass_imputer.pkl")
joblib.dump(encoder, ARTIFACT_DIR / "multiclass_label_encoder.pkl")
joblib.dump(feature_columns, ARTIFACT_DIR / "multiclass_feature_columns.pkl")

with open(
    REPORT_DIR / "xgboost_multiclass_report.txt",
    "w",
    encoding="utf-8"
) as file:
    file.write(report)

print("\n========== ARTIFACTS SAVED ==========")
print("artifacts/xgboost_multiclass.pkl")
print("artifacts/multiclass_imputer.pkl")
print("artifacts/multiclass_label_encoder.pkl")
print("artifacts/multiclass_feature_columns.pkl")
print("reports/xgboost_multiclass_report.txt")
print("reports/xgboost_multiclass_confusion_matrix.csv")

print(f"\nTraining time: {training_time:.2f} seconds")
print(f"Inference time: {inference_time:.4f} seconds")
print(f"Total time: {time.time() - start_time:.2f} seconds")

print("\nMULTICLASS XGBOOST TRAINING COMPLETED!")
