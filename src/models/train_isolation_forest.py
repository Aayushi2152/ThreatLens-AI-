
import os
import time
import joblib
import numpy as np
import pandas as pd

from sklearn.ensemble import IsolationForest
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
    classification_report,
    roc_auc_score
)

print("=" * 70)
print("THREATLENS AI - ISOLATION FOREST ANOMALY DETECTION")
print("=" * 70)

# --------------------------------------------------
# 1. LOAD PREPROCESSED DATA
# --------------------------------------------------

print("\nLoading prepared datasets...")

X_train = pd.read_csv(
    "data/processed/train_X.csv.gz",
    compression="gzip"
)

y_train = pd.read_csv(
    "data/processed/train_y.csv.gz",
    compression="gzip"
)

X_test = pd.read_csv(
    "data/processed/test_X.csv.gz",
    compression="gzip"
)

y_test = pd.read_csv(
    "data/processed/test_y.csv.gz",
    compression="gzip"
)

feature_columns = X_train.columns.tolist()

print("Training records:", len(X_train))
print("Testing records:", len(X_test))
print("Features:", len(feature_columns))

# --------------------------------------------------
# 2. PREPARE BINARY LABELS
# --------------------------------------------------

print("\nPreparing binary labels...")

# BENIGN = 0
# Attack = 1

y_train_binary = (
    y_train["Label"] != "BENIGN"
).astype(int)

y_test_binary = (
    y_test["Label"] != "BENIGN"
).astype(int)

print("\nTraining distribution:")
print(y_train_binary.value_counts().rename({
    0: "BENIGN",
    1: "ATTACK"
}))

print("\nTesting distribution:")
print(y_test_binary.value_counts().rename({
    0: "BENIGN",
    1: "ATTACK"
}))

# --------------------------------------------------
# 3. SELECT ONLY BENIGN TRAINING RECORDS
# --------------------------------------------------

print("\nSelecting BENIGN training records...")

X_train_benign = X_train.loc[
    y_train_binary == 0
]

print(
    "BENIGN training records:",
    len(X_train_benign)
)

# --------------------------------------------------
# 4. TRAIN ISOLATION FOREST
# --------------------------------------------------

print("\nInitializing Isolation Forest...")

model = IsolationForest(
    n_estimators=150,
    contamination="auto",
    max_samples=2048,
    max_features=1.0,
    bootstrap=False,
    random_state=42,
    n_jobs=4
)

print("\n========== TRAINING ISOLATION FOREST ==========")

start_time = time.time()

model.fit(X_train_benign)

training_time = time.time() - start_time

print("Training completed.")
print(f"Training time: {training_time:.2f} seconds")

# --------------------------------------------------
# 5. GENERATE ANOMALY PREDICTIONS
# --------------------------------------------------

print("\nGenerating predictions...")

start_time = time.time()

# Isolation Forest:
#  1 = normal
# -1 = anomaly

raw_predictions = model.predict(X_test)

# Convert:
#  1 = BENIGN
# -1 = ATTACK

y_pred = np.where(
    raw_predictions == -1,
    1,
    0
)

inference_time = time.time() - start_time

print("Predictions generated.")

# --------------------------------------------------
# 6. CALCULATE ANOMALY SCORES
# --------------------------------------------------

print("\nCalculating anomaly scores...")

# Lower decision_function values indicate
# more anomalous observations.

anomaly_scores = -model.decision_function(X_test)

# --------------------------------------------------
# 7. EVALUATE MODEL
# --------------------------------------------------

print("\n========== ISOLATION FOREST RESULTS ==========")

accuracy = accuracy_score(
    y_test_binary,
    y_pred
)

precision = precision_score(
    y_test_binary,
    y_pred,
    zero_division=0
)

recall = recall_score(
    y_test_binary,
    y_pred,
    zero_division=0
)

f1 = f1_score(
    y_test_binary,
    y_pred,
    zero_division=0
)

roc_auc = roc_auc_score(
    y_test_binary,
    anomaly_scores
)

print(f"Accuracy:  {accuracy:.6f}")
print(f"Precision: {precision:.6f}")
print(f"Recall:    {recall:.6f}")
print(f"F1 Score:  {f1:.6f}")
print(f"ROC-AUC:   {roc_auc:.6f}")

print("\nClassification Report:")

report = classification_report(
    y_test_binary,
    y_pred,
    target_names=["BENIGN", "ATTACK"],
    zero_division=0
)

print(report)

# --------------------------------------------------
# 8. CONFUSION MATRIX
# --------------------------------------------------

cm = confusion_matrix(
    y_test_binary,
    y_pred
)

print("\nConfusion Matrix:")
print(cm)

# --------------------------------------------------
# 9. CREATE OUTPUT DIRECTORIES
# --------------------------------------------------

os.makedirs("artifacts", exist_ok=True)
os.makedirs("reports", exist_ok=True)

# --------------------------------------------------
# 10. SAVE TRAINED MODEL
# --------------------------------------------------

print("\nSaving Isolation Forest artifacts...")

joblib.dump(
    model,
    "artifacts/isolation_forest.pkl"
)

joblib.dump(
    feature_columns,
    "artifacts/isolation_forest_feature_columns.pkl"
)

# --------------------------------------------------
# 11. SAVE EVALUATION REPORT
# --------------------------------------------------

with open(
    "reports/isolation_forest_report.txt",
    "w",
    encoding="utf-8"
) as file:

    file.write(
        "THREATLENS AI - ISOLATION FOREST RESULTS\n"
    )

    file.write("=" * 60 + "\n")

    file.write(f"Accuracy: {accuracy:.6f}\n")
    file.write(f"Precision: {precision:.6f}\n")
    file.write(f"Recall: {recall:.6f}\n")
    file.write(f"F1 Score: {f1:.6f}\n")
    file.write(f"ROC-AUC: {roc_auc:.6f}\n")

    file.write("\nClassification Report:\n")
    file.write(report)

    file.write("\nConfusion Matrix:\n")
    file.write(str(cm))

    file.write(
        f"\nTraining Time: {training_time:.2f} seconds\n"
    )

    file.write(
        f"Inference Time: {inference_time:.2f} seconds\n"
    )

# --------------------------------------------------
# 12. SAVE PREDICTIONS AND ANOMALY SCORES
# --------------------------------------------------

results = pd.DataFrame({
    "Actual_Label": y_test["Label"],
    "Actual_Binary": y_test_binary,
    "Predicted_Binary": y_pred,
    "Anomaly_Score": anomaly_scores
})

results.to_csv(
    "reports/isolation_forest_predictions.csv",
    index=False
)

pd.DataFrame(
    cm,
    index=["Actual_BENIGN", "Actual_ATTACK"],
    columns=["Predicted_BENIGN", "Predicted_ATTACK"]
).to_csv(
    "reports/isolation_forest_confusion_matrix.csv"
)

# --------------------------------------------------
# 13. FINAL SUMMARY
# --------------------------------------------------

print("\n========== SAVED FILES ==========")

print("artifacts/isolation_forest.pkl")
print("artifacts/isolation_forest_feature_columns.pkl")
print("reports/isolation_forest_report.txt")
print("reports/isolation_forest_predictions.csv")
print("reports/isolation_forest_confusion_matrix.csv")

print("\nTraining time:", round(training_time, 2), "seconds")
print("Inference time:", round(inference_time, 2), "seconds")

print("\nISOLATION FOREST TRAINING COMPLETED!")
