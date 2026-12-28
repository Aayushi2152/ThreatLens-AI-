
import time
import gc
import joblib
import numpy as np
import pandas as pd

from pathlib import Path
from xgboost import XGBClassifier
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    classification_report,
    confusion_matrix
)

DATA_DIR = Path("data/processed")
ARTIFACT_DIR = Path("artifacts")
REPORT_DIR = Path("reports")

ARTIFACT_DIR.mkdir(exist_ok=True)
REPORT_DIR.mkdir(exist_ok=True)

print("=" * 70)
print("THREATLENS AI - GROUP-AWARE XGBOOST TRAINING")
print("=" * 70)

# ------------------------------------------------------------
# LOAD DATA
# ------------------------------------------------------------

print("\nLoading prepared datasets...")

X_train = pd.read_csv(DATA_DIR / "train_X.csv.gz").to_numpy(
    dtype=np.float32
)
y_train_raw = pd.read_csv(DATA_DIR / "train_y.csv.gz")["Label"].astype(str)

X_test = pd.read_csv(DATA_DIR / "test_X.csv.gz").to_numpy(
    dtype=np.float32
)
y_test_raw = pd.read_csv(DATA_DIR / "test_y.csv.gz")["Label"].astype(str)

if len(X_train) != len(y_train_raw):
    raise ValueError("Training feature/label mismatch.")

if len(X_test) != len(y_test_raw):
    raise ValueError("Testing feature/label mismatch.")

if X_train.shape[1] != X_test.shape[1]:
    raise ValueError("Feature count mismatch.")

if not np.isfinite(X_train).all() or not np.isfinite(X_test).all():
    raise ValueError("Non-finite feature values detected.")

print("Training records:", len(X_train))
print("Testing records:", len(X_test))
print("Features:", X_train.shape[1])

# ------------------------------------------------------------
# LABEL ENCODING
# ------------------------------------------------------------

print("\nEncoding labels...")

encoder = LabelEncoder()
y_train = encoder.fit_transform(y_train_raw)

unknown_labels = set(y_test_raw) - set(encoder.classes_)
if unknown_labels:
    raise ValueError(f"Unknown test labels: {unknown_labels}")

y_test = encoder.transform(y_test_raw)

print("Classes:", len(encoder.classes_))
print("Class names:", list(encoder.classes_))

del y_train_raw, y_test_raw
gc.collect()

# ------------------------------------------------------------
# INITIALIZE XGBOOST
# ------------------------------------------------------------

print("\nInitializing XGBoost...")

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
    n_jobs=4
)

# ------------------------------------------------------------
# TRAIN
# ------------------------------------------------------------

print("\n========== TRAINING XGBOOST ==========")

start_time = time.time()

model.fit(X_train, y_train)

training_time = time.time() - start_time

print("\nTraining completed.")
print("Training time:", round(training_time, 2), "seconds")

# ------------------------------------------------------------
# PREDICT
# ------------------------------------------------------------

print("\nGenerating predictions...")

start_time = time.time()

predictions = model.predict(X_test)

inference_time = time.time() - start_time

# ------------------------------------------------------------
# EVALUATION
# ------------------------------------------------------------

accuracy = accuracy_score(y_test, predictions)

macro_precision = precision_score(
    y_test, predictions, average="macro", zero_division=0
)

macro_recall = recall_score(
    y_test, predictions, average="macro", zero_division=0
)

macro_f1 = f1_score(
    y_test, predictions, average="macro", zero_division=0
)

weighted_f1 = f1_score(
    y_test, predictions, average="weighted", zero_division=0
)

report = classification_report(
    y_test,
    predictions,
    labels=np.arange(len(encoder.classes_)),
    target_names=encoder.classes_,
    digits=4,
    zero_division=0
)

print("\n========== XGBOOST RESULTS ==========")
print(f"Accuracy:          {accuracy:.6f}")
print(f"Macro Precision:   {macro_precision:.6f}")
print(f"Macro Recall:      {macro_recall:.6f}")
print(f"Macro F1:          {macro_f1:.6f}")
print(f"Weighted F1:       {weighted_f1:.6f}")

print("\nClassification Report:")
print(report)

# ------------------------------------------------------------
# CONFUSION MATRIX
# ------------------------------------------------------------

cm = confusion_matrix(
    y_test,
    predictions,
    labels=np.arange(len(encoder.classes_))
)

cm_df = pd.DataFrame(
    cm,
    index=encoder.classes_,
    columns=encoder.classes_
)

cm_df.to_csv(
    REPORT_DIR / "xgboost_grouped_confusion_matrix.csv"
)

# ------------------------------------------------------------
# SAVE ARTIFACTS
# ------------------------------------------------------------

print("\nSaving artifacts...")

joblib.dump(
    model,
    ARTIFACT_DIR / "xgboost_grouped.pkl"
)

joblib.dump(
    encoder,
    ARTIFACT_DIR / "xgboost_grouped_label_encoder.pkl"
)

feature_columns = pd.read_csv(
    DATA_DIR / "train_X.csv.gz", nrows=0
).columns.tolist()

joblib.dump(
    feature_columns,
    ARTIFACT_DIR / "xgboost_grouped_feature_columns.pkl"
)

with open(
    REPORT_DIR / "xgboost_grouped_report.txt",
    "w",
    encoding="utf-8"
) as file:

    file.write("THREATLENS AI - GROUP-AWARE XGBOOST\n\n")
    file.write(report)
    file.write("\nOverall Metrics\n")
    file.write(f"Accuracy: {accuracy:.6f}\n")
    file.write(f"Macro Precision: {macro_precision:.6f}\n")
    file.write(f"Macro Recall: {macro_recall:.6f}\n")
    file.write(f"Macro F1: {macro_f1:.6f}\n")
    file.write(f"Weighted F1: {weighted_f1:.6f}\n")
    file.write(f"Training Time: {training_time:.2f} seconds\n")
    file.write(f"Inference Time: {inference_time:.4f} seconds\n")

print("\n========== SAVED FILES ==========")
print("artifacts/xgboost_grouped.pkl")
print("artifacts/xgboost_grouped_label_encoder.pkl")
print("artifacts/xgboost_grouped_feature_columns.pkl")
print("reports/xgboost_grouped_report.txt")
print("reports/xgboost_grouped_confusion_matrix.csv")

print("\nTraining time:", round(training_time, 2), "seconds")
print("Inference time:", round(inference_time, 4), "seconds")

print("\nGROUP-AWARE XGBOOST COMPLETED!")
