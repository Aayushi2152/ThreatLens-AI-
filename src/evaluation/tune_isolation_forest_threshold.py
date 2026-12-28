
import os
import numpy as np
import pandas as pd

from sklearn.metrics import (
    precision_score,
    recall_score,
    f1_score,
    accuracy_score,
    roc_auc_score,
    confusion_matrix
)

print("=" * 70)
print("THREATLENS AI - ISOLATION FOREST THRESHOLD TUNING")
print("=" * 70)

# --------------------------------------------------
# 1. LOAD EXISTING PREDICTIONS
# --------------------------------------------------

print("\nLoading Isolation Forest predictions...")

df = pd.read_csv(
    "reports/isolation_forest_predictions.csv"
)

y_true = df["Actual_Binary"].values
anomaly_scores = df["Anomaly_Score"].values

print("Total records:", len(df))
print("Actual attacks:", int(y_true.sum()))
print("Actual benign:", int((y_true == 0).sum()))

# --------------------------------------------------
# 2. CHECK ANOMALY SCORES
# --------------------------------------------------

print("\nChecking anomaly scores...")

print("Minimum score:", anomaly_scores.min())
print("Maximum score:", anomaly_scores.max())
print("Mean score:", anomaly_scores.mean())

# --------------------------------------------------
# 3. BASELINE PERFORMANCE
# --------------------------------------------------

baseline_predictions = df["Predicted_Binary"].values

baseline_precision = precision_score(
    y_true,
    baseline_predictions,
    zero_division=0
)

baseline_recall = recall_score(
    y_true,
    baseline_predictions,
    zero_division=0
)

baseline_f1 = f1_score(
    y_true,
    baseline_predictions,
    zero_division=0
)

print("\n========== BASELINE PERFORMANCE ==========")

print(f"Precision: {baseline_precision:.4f}")
print(f"Recall:    {baseline_recall:.4f}")
print(f"F1 Score:  {baseline_f1:.4f}")

# --------------------------------------------------
# 4. EVALUATE DIFFERENT THRESHOLDS
# --------------------------------------------------

print("\nEvaluating different anomaly thresholds...")

# Higher anomaly scores indicate more unusual traffic.
thresholds = np.quantile(
    anomaly_scores,
    np.linspace(0.50, 0.995, 100)
)

results = []

for threshold in thresholds:

    predictions = (
        anomaly_scores >= threshold
    ).astype(int)

    precision = precision_score(
        y_true,
        predictions,
        zero_division=0
    )

    recall = recall_score(
        y_true,
        predictions,
        zero_division=0
    )

    f1 = f1_score(
        y_true,
        predictions,
        zero_division=0
    )

    accuracy = accuracy_score(
        y_true,
        predictions
    )

    tn, fp, fn, tp = confusion_matrix(
        y_true,
        predictions,
        labels=[0, 1]
    ).ravel()

    results.append({
        "Threshold": threshold,
        "Accuracy": accuracy,
        "Precision": precision,
        "Recall": recall,
        "F1_Score": f1,
        "True_Negatives": tn,
        "False_Positives": fp,
        "False_Negatives": fn,
        "True_Positives": tp
    })

results_df = pd.DataFrame(results)

# --------------------------------------------------
# 5. IDENTIFY BEST THRESHOLDS
# --------------------------------------------------

print("\n========== BEST THRESHOLD BY F1 ==========")

best_f1 = results_df.loc[
    results_df["F1_Score"].idxmax()
]

print(best_f1.to_string())

print("\n========== BEST THRESHOLD BY RECALL ==========")

best_recall = results_df.loc[
    results_df["Recall"].idxmax()
]

print(best_recall.to_string())

print("\n========== BEST THRESHOLD BY PRECISION ==========")

best_precision = results_df.loc[
    results_df["Precision"].idxmax()
]

print(best_precision.to_string())

# --------------------------------------------------
# 6. SAVE RESULTS
# --------------------------------------------------

os.makedirs("reports", exist_ok=True)

results_df.to_csv(
    "reports/isolation_forest_threshold_results.csv",
    index=False
)

best_f1.to_frame().T.to_csv(
    "reports/isolation_forest_best_threshold.csv",
    index=False
)

# --------------------------------------------------
# 7. PRINT TOP 10 THRESHOLDS
# --------------------------------------------------

print("\n========== TOP 10 THRESHOLDS BY F1 ==========")

top_results = results_df.sort_values(
    "F1_Score",
    ascending=False
).head(10)

print(
    top_results.to_string(index=False)
)

# --------------------------------------------------
# 8. ROC-AUC
# --------------------------------------------------

roc_auc = roc_auc_score(
    y_true,
    anomaly_scores
)

print("\nROC-AUC:", round(roc_auc, 6))

# --------------------------------------------------
# 9. FINAL SUMMARY
# --------------------------------------------------

print("\n========== SAVED FILES ==========")

print("reports/isolation_forest_threshold_results.csv")
print("reports/isolation_forest_best_threshold.csv")

print("\nTHRESHOLD TUNING COMPLETED!")
