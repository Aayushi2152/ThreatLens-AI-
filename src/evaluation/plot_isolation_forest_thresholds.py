
import os
import pandas as pd
import matplotlib.pyplot as plt

print("=" * 70)
print("THREATLENS AI - ISOLATION FOREST THRESHOLD VISUALIZATION")
print("=" * 70)

# --------------------------------------------------
# 1. LOAD THRESHOLD RESULTS
# --------------------------------------------------

print("\nLoading threshold evaluation results...")

df = pd.read_csv(
    "reports/isolation_forest_threshold_results.csv"
)

print("Threshold configurations:", len(df))

# Sort thresholds for plotting
df = df.sort_values("Threshold")

# --------------------------------------------------
# 2. CREATE OUTPUT DIRECTORY
# --------------------------------------------------

os.makedirs("artifacts", exist_ok=True)

# --------------------------------------------------
# 3. PRECISION, RECALL AND F1 GRAPH
# --------------------------------------------------

print("\nGenerating precision-recall-F1 visualization...")

plt.figure(figsize=(12, 7))

plt.plot(
    df["Threshold"],
    df["Precision"],
    label="Precision",
    linewidth=2
)

plt.plot(
    df["Threshold"],
    df["Recall"],
    label="Recall",
    linewidth=2
)

plt.plot(
    df["Threshold"],
    df["F1_Score"],
    label="F1 Score",
    linewidth=2
)

# Mark best F1 threshold
best_row = df.loc[df["F1_Score"].idxmax()]

plt.axvline(
    x=best_row["Threshold"],
    linestyle="--",
    label=f"Best F1 Threshold: {best_row['Threshold']:.4f}"
)

plt.xlabel("Anomaly Threshold")
plt.ylabel("Metric Score")
plt.title("Isolation Forest - Threshold Performance Analysis")

plt.legend()
plt.grid(alpha=0.3)
plt.tight_layout()

plt.savefig(
    "artifacts/isolation_forest_threshold_metrics.png",
    dpi=300
)

plt.close()

# --------------------------------------------------
# 4. FALSE POSITIVES VS MISSED ATTACKS
# --------------------------------------------------

print("Generating false-positive vs missed-attack visualization...")

plt.figure(figsize=(12, 7))

plt.plot(
    df["Threshold"],
    df["False_Positives"],
    label="False Positives",
    linewidth=2
)

plt.plot(
    df["Threshold"],
    df["False_Negatives"],
    label="Missed Attacks",
    linewidth=2
)

plt.axvline(
    x=best_row["Threshold"],
    linestyle="--",
    label=f"Best F1 Threshold: {best_row['Threshold']:.4f}"
)

plt.xlabel("Anomaly Threshold")
plt.ylabel("Number of Records")
plt.title("Isolation Forest - False Positives vs Missed Attacks")

plt.legend()
plt.grid(alpha=0.3)
plt.tight_layout()

plt.savefig(
    "artifacts/isolation_forest_error_tradeoff.png",
    dpi=300
)

plt.close()

# --------------------------------------------------
# 5. DISPLAY BEST THRESHOLD
# --------------------------------------------------

print("\n========== BEST F1 THRESHOLD ==========")

print(f"Threshold: {best_row['Threshold']:.6f}")
print(f"Precision: {best_row['Precision']:.4f}")
print(f"Recall:    {best_row['Recall']:.4f}")
print(f"F1 Score:  {best_row['F1_Score']:.4f}")

# --------------------------------------------------
# 6. OUTPUT SUMMARY
# --------------------------------------------------

print("\n========== GENERATED VISUALIZATIONS ==========")

print(
    "artifacts/isolation_forest_threshold_metrics.png"
)

print(
    "artifacts/isolation_forest_error_tradeoff.png"
)

print("\nTHRESHOLD VISUALIZATION COMPLETED!")
