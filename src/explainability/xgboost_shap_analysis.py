
import os
import joblib
import shap
import pandas as pd
import matplotlib.pyplot as plt

print("=" * 70)
print("THREATLENS AI - XGBOOST SHAP EXPLAINABILITY")
print("=" * 70)

# --------------------------------------------------
# 1. LOAD TRAINED MODEL AND FEATURE INFORMATION
# --------------------------------------------------

print("\nLoading trained XGBoost model...")

model = joblib.load("artifacts/xgboost_grouped.pkl")

feature_columns = joblib.load(
    "artifacts/xgboost_grouped_feature_columns.pkl"
)

label_encoder = joblib.load(
    "artifacts/xgboost_grouped_label_encoder.pkl"
)

print("Model loaded successfully.")
print("Number of features:", len(feature_columns))
print("Number of classes:", len(label_encoder.classes_))

# --------------------------------------------------
# 2. LOAD TEST DATA
# --------------------------------------------------

print("\nLoading test dataset...")

X_test = pd.read_csv(
    "data/processed/test_X.csv.gz",
    compression="gzip"
)

y_test = pd.read_csv(
    "data/processed/test_y.csv.gz",
    compression="gzip"
)

X_test = X_test[feature_columns]

print("Test records:", len(X_test))
print("Features:", len(X_test.columns))

# --------------------------------------------------
# 3. SELECT A SAMPLE FOR SHAP
# --------------------------------------------------

SAMPLE_SIZE = 1000

print("\nSelecting test samples for SHAP analysis...")

X_sample = X_test.sample(
    n=min(SAMPLE_SIZE, len(X_test)),
    random_state=42
)

print("SHAP sample size:", len(X_sample))

# --------------------------------------------------
# 4. CREATE SHAP EXPLAINER
# --------------------------------------------------

print("\nInitializing SHAP TreeExplainer...")

explainer = shap.TreeExplainer(model)

# --------------------------------------------------
# 5. CALCULATE SHAP VALUES
# --------------------------------------------------

print("\nCalculating SHAP values...")

shap_values = explainer.shap_values(X_sample)

print("SHAP values calculated successfully.")

# --------------------------------------------------
# 6. HANDLE MULTICLASS SHAP VALUES
# --------------------------------------------------

print("\nProcessing multiclass SHAP values...")

# XGBoost multiclass SHAP values may be returned as:
# list of class arrays or a 3D NumPy array.

import numpy as np

if isinstance(shap_values, list):
    shap_array = np.stack(shap_values, axis=0)
else:
    shap_array = np.asarray(shap_values)

# Expected dimensions:
# (classes, samples, features)
# or (samples, features, classes)

if shap_array.ndim != 3:
    raise ValueError(
        f"Unexpected SHAP dimensions: {shap_array.shape}"
    )

if shap_array.shape[0] == len(label_encoder.classes_):
    class_axis = 0
elif shap_array.shape[-1] == len(label_encoder.classes_):
    class_axis = 2
else:
    raise ValueError(
        f"Cannot identify class axis: {shap_array.shape}"
    )

# Mean absolute SHAP importance across samples and classes
if class_axis == 0:
    mean_importance = np.abs(shap_array).mean(axis=(0, 1))
else:
    mean_importance = np.abs(shap_array).mean(axis=(0, 2))

importance_df = pd.DataFrame({
    "Feature": feature_columns,
    "Mean_Absolute_SHAP": mean_importance
}).sort_values(
    "Mean_Absolute_SHAP",
    ascending=False
)

# --------------------------------------------------
# 7. SAVE GLOBAL SHAP IMPORTANCE
# --------------------------------------------------

os.makedirs("reports", exist_ok=True)
os.makedirs("artifacts/shap", exist_ok=True)

importance_path = (
    "reports/xgboost_shap_feature_importance.csv"
)

importance_df.to_csv(
    importance_path,
    index=False
)

print("\nTOP 20 SHAP FEATURES")

print(
    importance_df.head(20).to_string(index=False)
)

# --------------------------------------------------
# 8. GENERATE GLOBAL SHAP BAR PLOT
# --------------------------------------------------

print("\nGenerating SHAP feature importance plot...")

plt.figure(figsize=(12, 8))

plt.barh(
    importance_df.head(20)["Feature"][::-1],
    importance_df.head(20)["Mean_Absolute_SHAP"][::-1]
)

plt.xlabel("Mean Absolute SHAP Value")
plt.ylabel("Network Flow Features")
plt.title("ThreatLens AI - Global SHAP Feature Importance")

plt.tight_layout()

plt.savefig(
    "artifacts/shap/xgboost_shap_global_importance.png",
    dpi=300,
    bbox_inches="tight"
)

plt.close()

# --------------------------------------------------
# 9. GENERATE CLASS-SPECIFIC SHAP IMPORTANCE
# --------------------------------------------------

print("\nGenerating class-specific SHAP reports...")

class_importance = []

for class_index, class_name in enumerate(
    label_encoder.classes_
):

    if class_axis == 0:
        class_values = shap_array[class_index]
    else:
        class_values = shap_array[:, :, class_index]

    values = np.abs(class_values).mean(axis=0)

    for feature, value in zip(feature_columns, values):
        class_importance.append({
            "Class": class_name,
            "Feature": feature,
            "Mean_Absolute_SHAP": value
        })

class_df = pd.DataFrame(class_importance)

class_df.to_csv(
    "reports/xgboost_shap_class_importance.csv",
    index=False
)

# --------------------------------------------------
# 10. GENERATE INDIVIDUAL PREDICTION EXPLANATION
# --------------------------------------------------

print("\nGenerating individual prediction explanation...")

sample_record = X_sample.iloc[[0]]

prediction = model.predict(sample_record)[0]

predicted_class = label_encoder.inverse_transform(
    [int(prediction)]
)[0]

print("Predicted class:", predicted_class)

if class_axis == 0:
    individual_values = shap_array[:, 0, :]
else:
    individual_values = shap_array[0, :, :]

class_index = list(label_encoder.classes_).index(
    predicted_class
)

if class_axis == 0:
    selected_shap = individual_values[class_index]
else:
    selected_shap = individual_values[:, class_index]

individual_df = pd.DataFrame({
    "Feature": feature_columns,
    "Feature_Value": sample_record.iloc[0].values,
    "SHAP_Value": selected_shap
})

individual_df["Absolute_SHAP"] = (
    individual_df["SHAP_Value"].abs()
)

individual_df = individual_df.sort_values(
    "Absolute_SHAP",
    ascending=False
)

individual_df.to_csv(
    "reports/xgboost_individual_explanation.csv",
    index=False
)

print("\nTOP 10 CONTRIBUTING FEATURES")

print(
    individual_df.head(10).to_string(index=False)
)

# --------------------------------------------------
# 11. SAVE SAMPLE AND ANALYSIS INFORMATION
# --------------------------------------------------

X_sample.to_csv(
    "reports/xgboost_shap_sample.csv",
    index=False
)

print("\n========== SAVED FILES ==========")

print("reports/xgboost_shap_feature_importance.csv")
print("reports/xgboost_shap_class_importance.csv")
print("reports/xgboost_individual_explanation.csv")
print("reports/xgboost_shap_sample.csv")

print(
    "artifacts/shap/xgboost_shap_global_importance.png"
)

print("\nSHAP EXPLAINABILITY COMPLETED!")
