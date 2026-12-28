
import pandas as pd

FILE = "reports/xgboost_multiclass_confusion_matrix.csv"

cm = pd.read_csv(FILE, index_col=0)

print("=" * 70)
print("THREATLENS AI - XGBOOST CONFUSION MATRIX ANALYSIS")
print("=" * 70)

print("\n========== CONFUSION MATRIX ==========")
print(cm.to_string())

print("\n========== MISCLASSIFICATION ANALYSIS ==========")

errors = []

for actual_label in cm.index:
    for predicted_label in cm.columns:
        if actual_label != predicted_label:
            count = int(cm.loc[actual_label, predicted_label])

            if count > 0:
                errors.append({
                    "Actual": actual_label,
                    "Predicted": predicted_label,
                    "Misclassified": count
                })

errors_df = pd.DataFrame(errors)

if errors_df.empty:
    print("No misclassifications found.")
else:
    errors_df = errors_df.sort_values(
        "Misclassified",
        ascending=False
    )

    print(errors_df.to_string(index=False))

    errors_df.to_csv(
        "reports/xgboost_misclassification_analysis.csv",
        index=False
    )

print("\n========== PER-CLASS RECALL ==========")

for label in cm.index:
    total = cm.loc[label].sum()
    correct = cm.loc[label, label]

    recall = correct / total if total else 0

    print(
        f"{label:<30} "
        f"{recall * 100:>8.2f}% "
        f"({int(correct)}/{int(total)})"
    )

print("\nAnalysis saved successfully.")
