import time
import joblib
import numpy as np
import pandas as pd

from pathlib import Path
from xgboost import XGBClassifier
from sklearn.impute import SimpleImputer
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
    classification_report
)

# ==========================================
# 1. PATHS AND DATA LOADING
# ==========================================

DATA_DIR = Path("data/processed")
ARTIFACT_DIR = Path("artifacts")
ARTIFACT_DIR.mkdir(exist_ok=True)

data = pd.read_csv(DATA_DIR / "combined_cleaned.csv")

ddos_file = "Friday-WorkingHours-Afternoon-DDos.pcap_ISCX.csv"
portscan_file = "Friday-WorkingHours-Afternoon-PortScan.pcap_ISCX.csv"

train_data = data[data["Source_Dataset"] == ddos_file].copy()
test_data = data[data["Source_Dataset"] == portscan_file].copy()

if train_data.empty or test_data.empty:
    raise ValueError("Could not find one or both capture files.")

# ==========================================
# 2. PREPARE BINARY LABELS
# ==========================================

# BENIGN = 0
# ATTACK = 1

y_train = (train_data["Label"] != "BENIGN").astype(int)
y_test = (test_data["Label"] != "BENIGN").astype(int)

X_train = train_data.drop(
    columns=["Label", "Source_Dataset"]
)

X_test = test_data.drop(
    columns=["Label", "Source_Dataset"]
)

# ==========================================
# 3. HANDLE INFINITE AND MISSING VALUES
# ==========================================

X_train = X_train.replace([np.inf, -np.inf], np.nan)
X_test = X_test.replace([np.inf, -np.inf], np.nan)

# Fit only on training data
imputer = SimpleImputer(strategy="median")

X_train = imputer.fit_transform(X_train)
X_test = imputer.transform(X_test)

print("Training capture: DDoS")
print("Testing capture: PortScan")

print("\nTraining records:", len(X_train))
print("Testing records:", len(X_test))

print("\nTraining labels:")
print(y_train.value_counts())

print("\nTesting labels:")
print(y_test.value_counts())

# ==========================================
# 4. TRAIN XGBOOST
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

print("\nTraining cross-capture XGBoost model...")

start = time.time()
model.fit(X_train, y_train)
training_time = time.time() - start

# ==========================================
# 5. PREDICTIONS AND PROBABILITIES
# ==========================================

start = time.time()

y_pred = model.predict(X_test)

attack_probabilities = model.predict_proba(X_test)[:, 1]

inference_time = time.time() - start

# ==========================================
# 6. CLASSIFICATION RESULTS
# ==========================================

print("\n========== CROSS-CAPTURE RESULTS ==========")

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

# ==========================================
# 7. CONFUSION MATRIX
# ==========================================

cm = confusion_matrix(y_test, y_pred, labels=[0, 1])

print("Confusion Matrix:")
print(cm)

tn, fp, fn, tp = cm.ravel()

false_positive_rate = fp / (fp + tn) if (fp + tn) else 0

print("\nTrue Negatives:", tn)
print("False Positives:", fp)
print("False Negatives:", fn)
print("True Positives:", tp)

print("False Positive Rate:", false_positive_rate)

# ==========================================
# 8. PROBABILITY ANALYSIS
# ==========================================

print("\n========== PROBABILITY ANALYSIS ==========")

print(
    "Minimum attack probability:",
    attack_probabilities.min()
)

print(
    "Maximum attack probability:",
    attack_probabilities.max()
)

print(
    "Mean attack probability:",
    attack_probabilities.mean()
)

print("\nProbability distribution:")

print(
    pd.Series(attack_probabilities).describe(
        percentiles=[0.25, 0.50, 0.75, 0.90, 0.95, 0.99]
    )
)

# Compare probabilities for benign and attack records
probability_data = pd.DataFrame({
    "Actual_Label": y_test.to_numpy(),
    "Attack_Probability": attack_probabilities
})

print("\nAverage probability by actual class:")

print(
    probability_data.groupby("Actual_Label")[
        "Attack_Probability"
    ].mean()
)

print("\nProbability distribution by actual class:")

print(
    probability_data.groupby("Actual_Label")[
        "Attack_Probability"
    ].describe(
        percentiles=[0.25, 0.50, 0.75, 0.90, 0.95, 0.99]
    )
)

# Count actual attacks receiving different probability levels
actual_attacks = y_test.to_numpy() == 1

print("\nActual attacks receiving probability >= 0.5:",
      ((attack_probabilities >= 0.5) & actual_attacks).sum())

print("Actual attacks receiving probability >= 0.3:",
      ((attack_probabilities >= 0.3) & actual_attacks).sum())

print("Actual attacks receiving probability >= 0.1:",
      ((attack_probabilities >= 0.1) & actual_attacks).sum())

# ==========================================
# 9. TRAINING AND INFERENCE TIME
# ==========================================

print("\nTraining time:", round(training_time, 2), "seconds")
print("Inference time:", round(inference_time, 4), "seconds")

# ==========================================
# 10. SAVE EXPERIMENTAL MODEL
# ==========================================

joblib.dump(
    model,
    ARTIFACT_DIR / "xgboost_cross_capture_ddos_to_portscan.pkl"
)

joblib.dump(
    imputer,
    ARTIFACT_DIR / "cross_capture_imputer.pkl"
)

print("\nCross-capture model saved successfully!")
