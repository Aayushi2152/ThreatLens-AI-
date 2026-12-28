
import time
import joblib
import numpy as np
import pandas as pd

from pathlib import Path
from xgboost import XGBClassifier

from sklearn.model_selection import train_test_split
from sklearn.impute import SimpleImputer

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
    classification_report,
    roc_auc_score,
    average_precision_score
)

# ==========================================
# 1. LOAD PORTSCAN DATA
# ==========================================

DATA_DIR = Path("data/processed")
ARTIFACT_DIR = Path("artifacts")
ARTIFACT_DIR.mkdir(exist_ok=True)

data = pd.read_csv(DATA_DIR / "combined_cleaned.csv")

portscan_file = (
    "Friday-WorkingHours-Afternoon-PortScan.pcap_ISCX.csv"
)

portscan_data = data[
    data["Source_Dataset"] == portscan_file
].copy()

if portscan_data.empty:
    raise ValueError("PortScan dataset not found.")

# ==========================================
# 2. PREPARE FEATURES AND LABELS
# ==========================================

# BENIGN = 0
# ATTACK = 1

y = (portscan_data["Label"] != "BENIGN").astype(int)

X = portscan_data.drop(
    columns=["Label", "Source_Dataset"]
)

X = X.replace([np.inf, -np.inf], np.nan)

# ==========================================
# 3. TRAIN/TEST SPLIT
# ==========================================

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42,
    stratify=y
)

print("Experiment: PortScan same-capture evaluation")
print("Training records:", len(X_train))
print("Testing records:", len(X_test))

print("\nTraining label distribution:")
print(y_train.value_counts())

print("\nTesting label distribution:")
print(y_test.value_counts())

# ==========================================
# 4. IMPUTATION
# ==========================================

imputer = SimpleImputer(strategy="median")

X_train = imputer.fit_transform(X_train)
X_test = imputer.transform(X_test)

# ==========================================
# 5. TRAIN XGBOOST
# ==========================================

model = XGBClassifier(
    objective="binary:logistic",
    n_estimators=300,
    max_depth=8,
    learning_rate=0.1,
    subsample=0.8,
    colsample_bytree=0.8,
    eval_metric="logloss",
    tree_method="hist",
    random_state=42,
    n_jobs=-1
)

print("\nTraining PortScan XGBoost model...")

start = time.time()
model.fit(X_train, y_train)
training_time = time.time() - start

# ==========================================
# 6. EVALUATION
# ==========================================

start = time.time()

y_pred = model.predict(X_test)
attack_probabilities = model.predict_proba(X_test)[:, 1]

inference_time = time.time() - start

print("\n========== PORTSCAN SAME-CAPTURE RESULTS ==========")

print("Accuracy:", accuracy_score(y_test, y_pred))

print(
    "Precision:",
    precision_score(y_test, y_pred, zero_division=0)
)

print(
    "Recall:",
    recall_score(y_test, y_pred, zero_division=0)
)

print(
    "F1 Score:",
    f1_score(y_test, y_pred, zero_division=0)
)

print(
    "ROC-AUC:",
    roc_auc_score(y_test, attack_probabilities)
)

print(
    "Average Precision:",
    average_precision_score(y_test, attack_probabilities)
)

print("\nClassification Report:")

print(
    classification_report(
        y_test,
        y_pred,
        labels=[0, 1],
        target_names=["BENIGN", "ATTACK"],
        digits=4,
        zero_division=0
    )
)

print("\nConfusion Matrix:")
print(confusion_matrix(y_test, y_pred, labels=[0, 1]))

# ==========================================
# 7. SAVE EXPERIMENTAL MODEL
# ==========================================

joblib.dump(
    model,
    ARTIFACT_DIR / "xgboost_portscan_same_capture.pkl"
)

joblib.dump(
    imputer,
    ARTIFACT_DIR / "portscan_same_capture_imputer.pkl"
)

print("\nTraining time:", round(training_time, 2), "seconds")
print("Inference time:", round(inference_time, 4), "seconds")

print("\nPortScan same-capture model saved successfully!")
