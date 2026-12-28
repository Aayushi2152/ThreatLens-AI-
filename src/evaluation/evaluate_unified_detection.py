
import os
import json
import joblib
import pandas as pd

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    classification_report,
    confusion_matrix,
    balanced_accuracy_score
)


# ==========================================================
# THREATLENS AI - INDEPENDENT MODEL EVALUATION
# ==========================================================

PREDICTIONS_FILE = "reports/unified_detection_results.csv"
GROUND_TRUTH_FILE = "data/processed/test_y.csv.gz"
ENCODER_FILE = "artifacts/xgboost_grouped_label_encoder.pkl"

OUTPUT_DIR = "reports/evaluation"

EXPECTED_RECORDS = 568187
BENIGN_LABEL = "BENIGN"


def main():

    print("=" * 70)
    print("THREATLENS AI - INDEPENDENT MODEL EVALUATION")
    print("=" * 70)

    os.makedirs(OUTPUT_DIR, exist_ok=True)

    # ------------------------------------------------------
    # LOAD FILES
    # ------------------------------------------------------

    print("\nLoading prediction results...")

    predictions_df = pd.read_csv(PREDICTIONS_FILE)

    print("Loading ground-truth labels...")

    ground_truth_df = pd.read_csv(GROUND_TRUTH_FILE)

    label_encoder = joblib.load(ENCODER_FILE)

    # ------------------------------------------------------
    # VALIDATE INPUTS
    # ------------------------------------------------------

    required_columns = [
        "Record_ID",
        "Predicted_Class"
    ]

    for column in required_columns:
        if column not in predictions_df.columns:
            raise ValueError(
                f"Missing prediction column: {column}"
            )

    if "Label" not in ground_truth_df.columns:
        raise ValueError(
            "Ground-truth file must contain a 'Label' column."
        )

    if len(predictions_df) != len(ground_truth_df):
        raise ValueError(
            "Prediction and ground-truth record counts do not match."
        )

    if len(predictions_df) != EXPECTED_RECORDS:
        raise ValueError(
            f"Expected {EXPECTED_RECORDS:,} records, "
            f"found {len(predictions_df):,}."
        )

    expected_ids = list(range(1, EXPECTED_RECORDS + 1))

    if predictions_df["Record_ID"].tolist() != expected_ids:
        raise ValueError(
            "Record_ID values are missing, duplicated, or out of order."
        )

    y_true = ground_truth_df["Label"].astype(str).str.strip()
    y_pred = predictions_df["Predicted_Class"].astype(str).str.strip()

    if y_true.isna().any() or y_pred.isna().any():
        raise ValueError("Missing labels found.")

    # Ensure the labels are known to the trained model.
    class_names = [
        str(label) for label in label_encoder.classes_
    ]

    unknown_true = sorted(set(y_true) - set(class_names))
    unknown_pred = sorted(set(y_pred) - set(class_names))

    if unknown_true:
        raise ValueError(
            f"Unknown ground-truth labels: {unknown_true}"
        )

    if unknown_pred:
        raise ValueError(
            f"Unknown predicted labels: {unknown_pred}"
        )

    print("\nInput validation successful.")

    print(f"Prediction records: {len(y_pred):,}")
    print(f"Ground-truth records: {len(y_true):,}")
    print(f"Number of classes: {len(class_names)}")

    # ------------------------------------------------------
    # MULTICLASS EVALUATION
    # ------------------------------------------------------

    print("\n" + "=" * 70)
    print("MULTICLASS EVALUATION")
    print("=" * 70)

    accuracy = accuracy_score(y_true, y_pred)

    macro_precision = precision_score(
        y_true,
        y_pred,
        labels=class_names,
        average="macro",
        zero_division=0
    )

    macro_recall = recall_score(
        y_true,
        y_pred,
        labels=class_names,
        average="macro",
        zero_division=0
    )

    macro_f1 = f1_score(
        y_true,
        y_pred,
        labels=class_names,
        average="macro",
        zero_division=0
    )

    weighted_precision = precision_score(
        y_true,
        y_pred,
        labels=class_names,
        average="weighted",
        zero_division=0
    )

    weighted_recall = recall_score(
        y_true,
        y_pred,
        labels=class_names,
        average="weighted",
        zero_division=0
    )

    weighted_f1 = f1_score(
        y_true,
        y_pred,
        labels=class_names,
        average="weighted",
        zero_division=0
    )

    balanced_accuracy = balanced_accuracy_score(
        y_true,
        y_pred
    )

    print(f"\nAccuracy:           {accuracy:.6f}")
    print(f"Macro Precision:    {macro_precision:.6f}")
    print(f"Macro Recall:       {macro_recall:.6f}")
    print(f"Macro F1:           {macro_f1:.6f}")
    print(f"Weighted Precision: {weighted_precision:.6f}")
    print(f"Weighted Recall:    {weighted_recall:.6f}")
    print(f"Weighted F1:        {weighted_f1:.6f}")
    print(f"Balanced Accuracy:  {balanced_accuracy:.6f}")

    # ------------------------------------------------------
    # PER-CLASS CLASSIFICATION REPORT
    # ------------------------------------------------------

    print("\nGenerating per-class classification report...")

    report = classification_report(
        y_true,
        y_pred,
        labels=class_names,
        output_dict=True,
        zero_division=0
    )

    report_df = pd.DataFrame(report).transpose()

    report_df.to_csv(
        os.path.join(
            OUTPUT_DIR,
            "multiclass_classification_report.csv"
        )
    )

    print("\nPer-class performance:")
    print(
        report_df.loc[
            class_names,
            ["precision", "recall", "f1-score", "support"]
        ].round(4).to_string()
    )

    # ------------------------------------------------------
    # MULTICLASS CONFUSION MATRIX
    # ------------------------------------------------------

    cm = confusion_matrix(
        y_true,
        y_pred,
        labels=class_names
    )

    cm_df = pd.DataFrame(
        cm,
        index=class_names,
        columns=class_names
    )

    cm_df.index.name = "Actual"
    cm_df.columns.name = "Predicted"

    cm_df.to_csv(
        os.path.join(
            OUTPUT_DIR,
            "multiclass_confusion_matrix.csv"
        )
    )

    # ------------------------------------------------------
    # BINARY ATTACK DETECTION EVALUATION
    # ------------------------------------------------------

    print("\n" + "=" * 70)
    print("BINARY ATTACK DETECTION EVALUATION")
    print("=" * 70)

    y_true_binary = y_true.apply(
        lambda label: (
            "BENIGN" if label == BENIGN_LABEL else "ATTACK"
        )
    )

    y_pred_binary = y_pred.apply(
        lambda label: (
            "BENIGN" if label == BENIGN_LABEL else "ATTACK"
        )
    )

    binary_labels = ["BENIGN", "ATTACK"]

    binary_accuracy = accuracy_score(
        y_true_binary,
        y_pred_binary
    )

    binary_precision = precision_score(
        y_true_binary,
        y_pred_binary,
        pos_label="ATTACK",
        zero_division=0
    )

    binary_recall = recall_score(
        y_true_binary,
        y_pred_binary,
        pos_label="ATTACK",
        zero_division=0
    )

    binary_f1 = f1_score(
        y_true_binary,
        y_pred_binary,
        pos_label="ATTACK",
        zero_division=0
    )

    print(f"\nBinary Accuracy:  {binary_accuracy:.6f}")
    print(f"Attack Precision: {binary_precision:.6f}")
    print(f"Attack Recall:    {binary_recall:.6f}")
    print(f"Attack F1:        {binary_f1:.6f}")

    binary_cm = confusion_matrix(
        y_true_binary,
        y_pred_binary,
        labels=binary_labels
    )

    binary_cm_df = pd.DataFrame(
        binary_cm,
        index=binary_labels,
        columns=binary_labels
    )

    binary_cm_df.index.name = "Actual"
    binary_cm_df.columns.name = "Predicted"

    binary_cm_df.to_csv(
        os.path.join(
            OUTPUT_DIR,
            "binary_confusion_matrix.csv"
        )
    )

    binary_report = classification_report(
        y_true_binary,
        y_pred_binary,
        labels=binary_labels,
        output_dict=True,
        zero_division=0
    )

    pd.DataFrame(binary_report).transpose().to_csv(
        os.path.join(
            OUTPUT_DIR,
            "binary_classification_report.csv"
        )
    )

    # ------------------------------------------------------
    # SAVE EVALUATION SUMMARY
    # ------------------------------------------------------

    summary = {
        "total_records": int(len(y_true)),
        "number_of_classes": int(len(class_names)),
        "multiclass": {
            "accuracy": float(accuracy),
            "macro_precision": float(macro_precision),
            "macro_recall": float(macro_recall),
            "macro_f1": float(macro_f1),
            "weighted_precision": float(weighted_precision),
            "weighted_recall": float(weighted_recall),
            "weighted_f1": float(weighted_f1),
            "balanced_accuracy": float(balanced_accuracy)
        },
        "binary_attack_detection": {
            "accuracy": float(binary_accuracy),
            "attack_precision": float(binary_precision),
            "attack_recall": float(binary_recall),
            "attack_f1": float(binary_f1)
        }
    }

    summary_path = os.path.join(
        OUTPUT_DIR,
        "evaluation_summary.json"
    )

    with open(summary_path, "w", encoding="utf-8") as file:
        json.dump(summary, file, indent=4)

    # ------------------------------------------------------
    # FINAL OUTPUT
    # ------------------------------------------------------

    print("\n" + "=" * 70)
    print("INDEPENDENT EVALUATION COMPLETED SUCCESSFULLY")
    print("=" * 70)

    print(f"\nRecords evaluated: {len(y_true):,}")

    print("\nGenerated reports:")

    print("1. multiclass_classification_report.csv")
    print("2. multiclass_confusion_matrix.csv")
    print("3. binary_classification_report.csv")
    print("4. binary_confusion_matrix.csv")
    print("5. evaluation_summary.json")

    print(f"\nOutput directory: {OUTPUT_DIR}")


if __name__ == "__main__":
    main()
