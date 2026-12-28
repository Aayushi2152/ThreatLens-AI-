
import time
import joblib

from pathlib import Path
from sklearn.ensemble import RandomForestClassifier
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

# Load prepared features and labels
X_train = joblib.load(DATA_DIR / "X_train.pkl")
X_test = joblib.load(DATA_DIR / "X_test.pkl")

y_train = joblib.load(DATA_DIR / "y_train.pkl")
y_test = joblib.load(DATA_DIR / "y_test.pkl")

# Load label encoder
label_encoder = joblib.load(
    ARTIFACT_DIR / "label_encoder.pkl"
)

class_names = label_encoder.classes_

print("Training Random Forest...")
print("Training samples:", X_train.shape[0])
print("Features:", X_train.shape[1])

# Initialize model
model = RandomForestClassifier(
    n_estimators=200,
    max_features="sqrt",
    min_samples_leaf=1,
    class_weight="balanced_subsample",
    random_state=42,
    n_jobs=-1
)

# Train and measure time
start_time = time.time()

model.fit(X_train, y_train)

training_time = time.time() - start_time

# Predictions
start_time = time.time()

y_pred = model.predict(X_test)

inference_time = time.time() - start_time

# Evaluation
print("\n========== MODEL RESULTS ==========")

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

# Save trained model
joblib.dump(
    model,
    ARTIFACT_DIR / "random_forest.pkl"
)

print("\nRandom Forest model saved successfully!")
