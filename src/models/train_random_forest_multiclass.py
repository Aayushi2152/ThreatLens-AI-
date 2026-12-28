
import time
import joblib
import numpy as np
import pandas as pd

from sklearn.ensemble import RandomForestClassifier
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

print("=" * 70)
print("THREATLENS AI - RANDOM FOREST MULTICLASS TRAINING")
print("=" * 70)

# Load group-aware datasets
print("\nLoading datasets...")

train_df = pd.read_csv(
    "data/processed/train_dataset.csv.gz"
)

test_df = pd.read_csv(
    "data/processed/test_dataset.csv.gz"
)

excluded_columns = [
    "Label",
    "Source_Dataset",
    "Feature_Group_ID"
]

feature_columns = [
    col for col in train_df.columns
    if col not in excluded_columns
]

X_train = train_df[feature_columns].astype(np.float32)
X_test = test_df[feature_columns].astype(np.float32)

X_train = X_train.replace([np.inf, -np.inf], np.nan)
X_test = X_test.replace([np.inf, -np.inf], np.nan)

y_train = train_df["Label"].astype(str)
y_test = test_df["Label"].astype(str)

# Encode labels
encoder = LabelEncoder()

y_train_encoded = encoder.fit_transform(y_train)
y_test_encoded = encoder.transform(y_test)

print("Training records:", len(X_train))
print("Testing records:", len(X_test))
print("Features:", len(feature_columns))
print("Classes:", len(encoder.classes_))

# Imputation: fit only on training data
print("\nPreparing missing values...")

imputer = SimpleImputer(strategy="median")

X_train = imputer.fit_transform(X_train)
X_test = imputer.transform(X_test)

# Train Random Forest
print("\nTraining Random Forest...")

model = RandomForestClassifier(
    n_estimators=200,
    max_features="sqrt",
    min_samples_leaf=1,
    class_weight=None,
    random_state=42,
    n_jobs=-1
)

start_time = time.time()

model.fit(X_train, y_train_encoded)

training_time = time.time() - start_time

print("Training completed.")

# Predictions
print("\nGenerating predictions...")

start_time = time.time()

predictions = model.predict(X_test)

inference_time = time.time() - start_time

# Evaluation
accuracy = accuracy_score(y_test_encoded, predictions)

precision = precision_score(
    y_test_encoded,
    predictions,
    average="macro",
    zero_division=0
)

recall = recall_score(
    y_test_encoded,
    predictions,
    average="macro",
    zero_division=0
)

f1 = f1_score(
    y_test_encoded,
    predictions,
    average="macro",
    zero_division=0
)

weighted_f1 = f1_score(
    y_test_encoded,
    predictions,
    average="weighted",
    zero_division=0
)

print("\n========== RANDOM FOREST RESULTS ==========")

print(f"Accuracy: {accuracy:.6f}")
print(f"Macro Precision: {precision:.6f}")
print(f"Macro Recall: {recall:.6f}")
print(f"Macro F1 Score: {f1:.6f}")
print(f"Weighted F1 Score: {weighted_f1:.6f}")

print("\nClassification Report:")

report = classification_report(
    y_test_encoded,
    predictions,
    labels=np.arange(len(encoder.classes_)),
    target_names=encoder.classes_,
    zero_division=0
)

print(report)

# Save confusion matrix
cm = confusion_matrix(
    y_test_encoded,
    predictions,
    labels=np.arange(len(encoder.classes_))
)

cm_df = pd.DataFrame(
    cm,
    index=encoder.classes_,
    columns=encoder.classes_
)

cm_df.to_csv(
    "reports/random_forest_multiclass_confusion_matrix.csv"
)

# Save model artifacts
joblib.dump(
    model,
    "artifacts/random_forest_multiclass.pkl"
)

joblib.dump(
    imputer,
    "artifacts/random_forest_multiclass_imputer.pkl"
)

joblib.dump(
    encoder,
    "artifacts/random_forest_multiclass_label_encoder.pkl"
)

joblib.dump(
    feature_columns,
    "artifacts/random_forest_multiclass_feature_columns.pkl"
)

# Save report
with open(
    "reports/random_forest_multiclass_report.txt",
    "w"
) as file:
    file.write(report)

    file.write("\nOverall Metrics\n")
    file.write(f"Accuracy: {accuracy:.6f}\n")
    file.write(f"Macro Precision: {precision:.6f}\n")
    file.write(f"Macro Recall: {recall:.6f}\n")
    file.write(f"Macro F1: {f1:.6f}\n")
    file.write(f"Weighted F1: {weighted_f1:.6f}\n")
    file.write(f"Training Time: {training_time:.2f} seconds\n")
    file.write(f"Inference Time: {inference_time:.4f} seconds\n")

print("\nTraining Time:", round(training_time, 2), "seconds")
print("Inference Time:", round(inference_time, 4), "seconds")

print("\nAll Random Forest artifacts saved successfully.")
