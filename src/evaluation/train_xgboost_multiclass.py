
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

TRAIN_FILE = "data/processed/train_dataset.csv.gz"
TEST_FILE = "data/processed/test_dataset.csv.gz"

MODEL_FILE = "artifacts/xgboost_multiclass.pkl"
IMPUTER_FILE = "artifacts/multiclass_imputer.pkl"
ENCODER_FILE = "artifacts/multiclass_label_encoder.pkl"

Path("artifacts").mkdir(exist_ok=True)
Path("reports").mkdir(exist_ok=True)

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
print(f"Testing records:  {len(test_df):,}")

# Exclude labels and metadata from model features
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
    raise ValueError("Training and testing feature columns differ.")

print(f"Number of model features: {len(feature_columns)}")

# Prepare features
print("\nPreparing numeric features...")

X_train = train_df[feature_columns].apply(
    pd.to_numeric, errors="coerce"
).replace([np.inf, -np.inf], np.nan).to_numpy(
    dtype=np.float32
)

X_test = test_df[feature_columns].apply(
    pd.to_numeric, errors="coerce"
).replace([np.inf, -np.inf], np.nan).to_numpy(
    dtype=np.float32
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

print(f"Number of classes: {len(encoder.classes_)}")
print("Classes:", list(encoder.classes_))

# Fit imputer on training data only
print("\nFitting median imputer on training data...")

imputer = SimpleImputer(strategy="median")
X_train = imputer.fit_transform(X_train).astype(np.float32)
X_test = imputer.transform(X_test).astype(np.float32)

print("Missing values handled.")

# Train XGBoost
print("\nTraining XGBoost...")
print(f"Training samples: {len(X_train):,}")
print(f"Testing samples:  {len(X_test):,}")
print(f"Features: {X_train.shape[1]}")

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

model.fit(X_train, y_train)

print("\nGenerating predictions...")
y_pred = model.predict(X_test)

# Evaluation
print("\n" + "=" * 70)
print("MULTICLASS XGBOOST RESULTS")
print("=" * 70)

print(f"Accuracy:          {accuracy_score(y_test, y_pred):.6f}")
print(
    f"Precision (macro): {precision_score(y_test, y_pred, average='macro', zero_division=0):.6f}"
)
print(
    f"Recall (macro):    {recall_score(y_test, y_pred, average='macro', zero_division=0):.6f}"
)
print(
    f"F1 Score (macro):  {f1_score(y_test, y_pred, average='macro', zero_division=0):.6f}"
)
print(
    f"F1 Score (weighted): {f1_score(y_test, y_pred, average='weighted', zero_division=0):.6f}"
)

report = classification_report(
    y_test,
    y_pred,
    labels=np.arange(len(encoder.classes_)),
    target_names=encoder.classes_,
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
).to_csv("reports/xgboost_multiclass_confusion_matrix.csv")

# Save model and preprocessing artifacts
joblib.dump(model, MODEL_FILE)
joblib.dump(imputer, IMPUTER_FILE)
joblib.dump(encoder, ENCODER_FILE)

with open("reports/xgboost_multiclass_report.txt", "w", encoding="utf-8") as f:
    f.write(report)

elapsed = time.time() - start_time

print("\n========== ARTIFACTS SAVED ==========")
print(MODEL_FILE)
print(IMPUTER_FILE)
print(ENCODER_FILE)
print("reports/xgboost_multiclass_report.txt")
print("reports/xgboost_multiclass_confusion_matrix.csv")

print(f"\nTotal execution time: {elapsed:.2f} seconds")
print("\nMULTICLASS XGBOOST TRAINING COMPLETED!")
