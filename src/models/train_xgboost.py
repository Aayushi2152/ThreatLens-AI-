
import time
import joblib
import xgboost as xgb

from pathlib import Path
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score
)

DATA_DIR = Path("data/processed")
ARTIFACT_DIR = Path("artifacts")

# Load prepared data
X_train = joblib.load(DATA_DIR / "X_train.pkl")
X_test = joblib.load(DATA_DIR / "X_test.pkl")

y_train = joblib.load(DATA_DIR / "y_train.pkl")
y_test = joblib.load(DATA_DIR / "y_test.pkl")

label_encoder = joblib.load(
    ARTIFACT_DIR / "label_encoder.pkl"
)

class_names = label_encoder.classes_

print("Training XGBoost...")
print("Training samples:", X_train.shape[0])
print("Features:", X_train.shape[1])

# Initialize classifier
model = xgb.XGBClassifier(
    objective="multi:softprob",
    num_class=len(class_names),
    n_estimators=300,
    max_depth=8,
    learning_rate=0.1,
    subsample=0.8,
    colsample_bytree=0.8,
    eval_metric="mlogloss",
    tree_method="hist",
    random_state=42,
    n_jobs=-1
)

# Train
start_time = time.time()

model.fit(X_train, y_train)

training_time = time.time() - start_time

# Predict
start_time = time.time()

y_pred = model.predict(X_test)

inference_time = time.time() - start_time

# Evaluate
print("\n========== XGBOOST RESULTS ==========")

print("Accuracy:", accuracy_score(y_test, y_pred))

print(
    "Precision (macro):",
    precision_score(y_test, y_pred, average="macro")
)

print(
    "Recall (macro):",
    recall_score(y_test, y_pred, average="macro")
)

print(
    "F1 Score (macro):",
    f1_score(y_test, y_pred, average="macro")
)

print("\nClassification Report:")

print(
    classification_report(
        y_test,
        y_pred,
        target_names=class_names,
        digits=4
    )
)

print("Confusion Matrix:")
print(confusion_matrix(y_test, y_pred))

print("\nTraining time:", round(training_time, 2), "seconds")
print("Inference time:", round(inference_time, 4), "seconds")

# Save model
joblib.dump(
    model,
    ARTIFACT_DIR / "xgboost.pkl"
)

print("\nXGBoost model saved successfully!")
