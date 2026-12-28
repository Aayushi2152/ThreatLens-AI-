
import os
import sys
import joblib
import shap
import numpy as np
import pandas as pd

from datetime import datetime, timezone


# ============================================================
# THREATLENS AI - EXPLAINABLE THREAT INVESTIGATION ENGINE
# ============================================================

PROJECT_ROOT = os.path.abspath(
    os.path.join(os.path.dirname(__file__), "..", "..")
)

ARTIFACT_DIR = os.path.join(PROJECT_ROOT, "artifacts")
REPORT_DIR = os.path.join(PROJECT_ROOT, "reports")
DATA_DIR = os.path.join(PROJECT_ROOT, "data", "processed")

DETECTION_FILE = os.path.join(
    REPORT_DIR, "unified_detection_results.csv"
)

TEST_FEATURES_FILE = os.path.join(
    DATA_DIR, "test_X.csv.gz"
)

MODEL_FILE = os.path.join(
    ARTIFACT_DIR, "xgboost_grouped.pkl"
)

ENCODER_FILE = os.path.join(
    ARTIFACT_DIR, "xgboost_grouped_label_encoder.pkl"
)

FEATURE_FILE = os.path.join(
    ARTIFACT_DIR, "xgboost_grouped_feature_columns.pkl"
)

PREPROCESSOR_FILE = os.path.join(
    ARTIFACT_DIR, "grouped_preprocessor.pkl"
)

INDIVIDUAL_EXPLANATION_FILE = os.path.join(
    REPORT_DIR, "individual_threat_explanation.csv"
)

INVESTIGATION_REPORT_FILE = os.path.join(
    REPORT_DIR, "threat_investigation_report.txt"
)


# ============================================================
# INVESTIGATION ENGINE
# ============================================================

class ThreatInvestigator:

    def __init__(self):

        print("=" * 70)
        print("THREATLENS AI - EXPLAINABLE THREAT INVESTIGATION")
        print("=" * 70)

        os.makedirs(REPORT_DIR, exist_ok=True)

        self.load_artifacts()
        self.load_detection_results()
        self.load_test_data()

        print("\nInitializing SHAP TreeExplainer...")

        self.explainer = shap.TreeExplainer(self.model)

        print("SHAP explainer initialized.")
        print("\nInvestigation engine initialized.")

    # --------------------------------------------------------
    # LOAD MODEL ARTIFACTS
    # --------------------------------------------------------

    def load_artifacts(self):

        print("\nLoading explainability artifacts...")

        required_files = [
            MODEL_FILE,
            ENCODER_FILE,
            FEATURE_FILE,
            PREPROCESSOR_FILE
        ]

        for path in required_files:

            if not os.path.exists(path):

                raise FileNotFoundError(
                    f"Required artifact not found: {path}"
                )

        self.model = joblib.load(MODEL_FILE)

        print("XGBoost model loaded.")

        self.encoder = joblib.load(ENCODER_FILE)

        print("Label encoder loaded.")

        self.feature_columns = joblib.load(FEATURE_FILE)

        preprocessor_artifact = joblib.load(
            PREPROCESSOR_FILE
        )

        if isinstance(preprocessor_artifact, dict):

            self.preprocessor = preprocessor_artifact["imputer"]

            saved_features = preprocessor_artifact.get(
                "feature_columns"
            )

            if saved_features is not None:

                if list(saved_features) != list(self.feature_columns):

                    raise ValueError(
                        "Feature order mismatch between "
                        "preprocessor and model artifacts."
                    )

        else:

            self.preprocessor = preprocessor_artifact

        print("Preprocessor loaded.")

        if len(self.feature_columns) != 78:

            raise ValueError(
                f"Expected 78 features, found "
                f"{len(self.feature_columns)}."
            )

        print("Feature validation passed.")

    # --------------------------------------------------------
    # LOAD DETECTION RESULTS
    # --------------------------------------------------------

    def load_detection_results(self):

        if not os.path.exists(DETECTION_FILE):

            raise FileNotFoundError(
                f"Detection results not found: {DETECTION_FILE}"
            )

        self.detection_data = pd.read_csv(
            DETECTION_FILE
        )

        required_columns = [
            "Record_ID",
            "Predicted_Class",
            "Model_Confidence",
            "Anomaly_Score",
            "Is_Anomalous",
            "Unified_Assessment",
            "Investigation_Priority"
        ]

        missing = [
            col for col in required_columns
            if col not in self.detection_data.columns
        ]

        if missing:

            raise ValueError(
                f"Missing detection columns: {missing}"
            )

        if self.detection_data.empty:

            raise ValueError(
                "Detection results contain no records."
            )

        if self.detection_data["Record_ID"].duplicated().any():

            raise ValueError(
                "Duplicate Record_ID values found."
            )

        print(
            f"Detection records loaded: "
            f"{len(self.detection_data):,}"
        )

    # --------------------------------------------------------
    # LOAD ORIGINAL TEST DATA
    # --------------------------------------------------------

    def load_test_data(self):

        if not os.path.exists(TEST_FEATURES_FILE):

            raise FileNotFoundError(
                f"Test features not found: {TEST_FEATURES_FILE}"
            )

        print("\nLoading original test records...")

        # Load only the required feature columns.
        self.test_data = pd.read_csv(
            TEST_FEATURES_FILE,
            usecols=self.feature_columns
        )

        if len(self.test_data) < len(self.detection_data):

            raise ValueError(
                "Test dataset contains fewer rows than "
                "the detection results."
            )

        print(
            f"Test records available: "
            f"{len(self.test_data):,}"
        )

    # --------------------------------------------------------
    # SELECT RECORD FOR INVESTIGATION
    # --------------------------------------------------------

    def select_record(self):

        priority_order = {
            "HIGH": 3,
            "REVIEW": 2,
            "LOW": 1
        }

        candidates = self.detection_data.copy()

        candidates["_priority_rank"] = (
            candidates["Investigation_Priority"]
            .map(priority_order)
            .fillna(0)
        )

        candidates = candidates.sort_values(
            by=[
                "_priority_rank",
                "Anomaly_Score"
            ],
            ascending=[False, False]
        )

        selected = candidates.iloc[0].drop(
            labels=["_priority_rank"]
        )

        print(
            f"\nInvestigating Record ID: "
            f"{int(selected['Record_ID'])}"
        )

        return selected

    # --------------------------------------------------------
    # RETRIEVE AND PREPROCESS ORIGINAL RECORD
    # --------------------------------------------------------

    def retrieve_test_record(self, record):

        record_id = int(record["Record_ID"])

        # Record_ID is one-based.
        row_index = record_id - 1

        if row_index < 0 or row_index >= len(self.test_data):

            raise IndexError(
                f"Invalid Record_ID: {record_id}"
            )

        original_record = self.test_data.iloc[
            [row_index]
        ].copy()

        missing_features = [
            feature
            for feature in self.feature_columns
            if feature not in original_record.columns
        ]

        if missing_features:

            raise ValueError(
                f"Missing features: {missing_features}"
            )

        original_record = original_record[
            self.feature_columns
        ]

        original_record = original_record.apply(
            pd.to_numeric,
            errors="coerce"
        )

        original_record.replace(
            [np.inf, -np.inf],
            np.nan,
            inplace=True
        )

        transformed_values = self.preprocessor.transform(
            original_record
        )

        transformed_record = pd.DataFrame(
            transformed_values,
            columns=self.feature_columns,
            index=original_record.index
        ).astype(np.float32)

        if not np.isfinite(
            transformed_record.to_numpy()
        ).all():

            raise ValueError(
                "Non-finite values found after preprocessing."
            )

        return transformed_record

    # --------------------------------------------------------
    # VERIFY MODEL PREDICTION
    # --------------------------------------------------------

    def verify_prediction(self, record, transformed_record):

        prediction = self.model.predict(
            transformed_record
        )

        predicted_class = self.encoder.inverse_transform(
            prediction.astype(int)
        )[0]

        saved_prediction = str(
            record["Predicted_Class"]
        )

        if str(predicted_class) != saved_prediction:

            raise ValueError(
                "Prediction consistency check failed.\n"
                f"Saved prediction: {saved_prediction}\n"
                f"Reconstructed prediction: {predicted_class}\n"
                "Check Record_ID-to-test-data alignment."
            )

        print(
            "Prediction consistency check passed."
        )

        return predicted_class

    # --------------------------------------------------------
    # GENERATE RECORD-SPECIFIC SHAP EXPLANATION
    # --------------------------------------------------------

    def generate_shap_explanation(
        self,
        transformed_record,
        predicted_class
    ):

        print("\nCalculating SHAP explanation...")

        raw_values = self.explainer.shap_values(
            transformed_record
        )

        # Support older SHAP list-based output.
        if isinstance(raw_values, list):

            shap_array = np.stack(
                raw_values,
                axis=-1
            )

        else:

            shap_array = np.asarray(raw_values)

        number_of_classes = len(
            self.encoder.classes_
        )

        number_of_features = len(
            self.feature_columns
        )

        # Some SHAP versions may append a bias term.
        if shap_array.ndim == 4:

            if shap_array.shape[0] != 1:

                raise ValueError(
                    f"Unexpected SHAP shape: {shap_array.shape}"
                )

            shap_array = shap_array[0]

        if shap_array.ndim != 3:

            raise ValueError(
                f"Expected 3D multiclass SHAP output, "
                f"received {shap_array.shape}."
            )

        # Convert to (samples, features, classes).
        if shap_array.shape[0] == number_of_classes:

            shap_array = np.transpose(
                shap_array,
                (1, 2, 0)
            )

        elif shap_array.shape[-1] != number_of_classes:

            raise ValueError(
                f"Cannot identify SHAP class axis: "
                f"{shap_array.shape}"
            )

        if shap_array.shape[0] != 1:

            raise ValueError(
                "SHAP explanation should contain exactly "
                "one sample."
            )

        if shap_array.shape[1] != number_of_features:

            raise ValueError(
                "SHAP feature count does not match "
                "the model feature count."
            )

        class_index = list(
            self.encoder.classes_
        ).index(predicted_class)

        selected_shap_values = shap_array[
            0, :, class_index
        ]

        explanation = pd.DataFrame({

            "Feature": self.feature_columns,

            "Feature_Value": transformed_record.iloc[0].values,

            "SHAP_Value": selected_shap_values,

            "Absolute_SHAP_Value": np.abs(
                selected_shap_values
            )

        })

        explanation = explanation.sort_values(
            by="Absolute_SHAP_Value",
            ascending=False
        ).reset_index(drop=True)

        explanation.to_csv(
            INDIVIDUAL_EXPLANATION_FILE,
            index=False
        )

        print(
            "SHAP explanation generated successfully."
        )

        return explanation

    # --------------------------------------------------------
    # CLASSIFY THREAT CATEGORY
    # --------------------------------------------------------

    def identify_threat(self, predicted_class):

        if predicted_class == "BENIGN":

            return "BENIGN TRAFFIC / ANOMALOUS ACTIVITY"

        return predicted_class.upper()

    # --------------------------------------------------------
    # GENERATE INVESTIGATION RECOMMENDATIONS
    # --------------------------------------------------------

    def generate_recommendations(self, record):

        recommendations = []

        assessment = str(
            record["Unified_Assessment"]
        )

        priority = str(
            record["Investigation_Priority"]
        )

        predicted_class = str(
            record["Predicted_Class"]
        )

        anomalous = str(
            record["Is_Anomalous"]
        ).strip().lower() in ("true", "1", "yes")

        if predicted_class != "BENIGN":

            recommendations.extend([

                "Review the predicted attack classification.",

                "Examine related network flows and source/destination "
                "context where available.",

                "Check whether similar traffic patterns appear "
                "across other records."

            ])

        if anomalous:

            recommendations.extend([

                "Investigate the anomalous traffic pattern.",

                "Compare the record with established benign "
                "traffic baselines.",

                "Determine whether the anomaly has a legitimate "
                "operational explanation."

            ])

        if assessment == "ATTACK_AND_ANOMALY":

            recommendations.append(
                "Prioritize analyst review because both "
                "detection signals are present."
            )

        elif assessment == "ANOMALOUS_BENIGN_CLASSIFICATION":

            recommendations.append(
                "Do not automatically classify this record "
                "as malicious; investigate the anomaly."
            )

        elif assessment == "SUPERVISED_ATTACK_DETECTION":

            recommendations.append(
                "Review the supervised model's attack classification "
                "even though the anomaly detector did not flag it."
            )

        if priority == "HIGH":

            recommendations.append(
                "Escalate for prompt human security analyst review."
            )

        elif priority == "REVIEW":

            recommendations.append(
                "Include this record in the analyst investigation queue."
            )

        recommendations.append(
            "Do not automatically block traffic based solely "
            "on this model output."
        )

        return list(dict.fromkeys(recommendations))

    # --------------------------------------------------------
    # BUILD INVESTIGATION REPORT
    # --------------------------------------------------------

    def build_report(
        self,
        record,
        predicted_class,
        explanation
    ):

        timestamp = datetime.now(
            timezone.utc
        ).isoformat()

        threat_category = self.identify_threat(
            predicted_class
        )

        recommendations = self.generate_recommendations(
            record
        )

        top_features = explanation.head(10)

        report = []

        report.append("=" * 70)
        report.append("THREATLENS AI - THREAT INVESTIGATION REPORT")
        report.append("=" * 70)

        report.append(
            f"\nInvestigation Time: {timestamp}"
        )

        report.append(
            f"Record ID: {int(record['Record_ID'])}"
        )

        report.append(
            f"Predicted Class: {predicted_class}"
        )

        report.append(
            f"Threat Category: {threat_category}"
        )

        report.append(
            f"Model Confidence: "
            f"{float(record['Model_Confidence']):.6f}"
        )

        report.append(
            f"Anomaly Score: "
            f"{float(record['Anomaly_Score']):.6f}"
        )

        report.append(
            f"Is Anomalous: {record['Is_Anomalous']}"
        )

        report.append(
            f"Unified Assessment: "
            f"{record['Unified_Assessment']}"
        )

        report.append(
            f"Investigation Priority: "
            f"{record['Investigation_Priority']}"
        )

        report.append("\n" + "-" * 70)

        report.append("TOP 10 SHAP CONTRIBUTIONS")

        report.append("-" * 70)

        for _, row in top_features.iterrows():

            report.append(

                f"{row['Feature']}: "

                f"Value={row['Feature_Value']:.6f}, "

                f"SHAP={row['SHAP_Value']:+.6f}"

            )

        report.append("\n" + "-" * 70)

        report.append("INVESTIGATION RECOMMENDATIONS")

        report.append("-" * 70)

        for number, recommendation in enumerate(
            recommendations,
            start=1
        ):

            report.append(
                f"{number}. {recommendation}"
            )

        report.append("\n" + "-" * 70)

        report.append("ANALYST NOTES")

        report.append("-" * 70)

        report.append(
            "SHAP values describe feature contributions "
            "to the selected model output. They do not establish "
            "causation or independently prove malicious activity."
        )

        report.append(
            "Model confidence represents confidence in the "
            "predicted class, not the probability that traffic "
            "is safe."
        )

        report.append(
            "Anomaly detection indicates deviation from learned "
            "benign patterns and does not independently prove "
            "an attack."
        )

        report.append(
            "This report is a decision-support artifact. "
            "Human analyst validation is required."
        )

        report.append("\n" + "=" * 70)

        return "\n".join(report)

    # --------------------------------------------------------
    # SAVE REPORT
    # --------------------------------------------------------

    def save_report(self, report):

        with open(
            INVESTIGATION_REPORT_FILE,
            "w",
            encoding="utf-8"
        ) as file:

            file.write(report)

        print(
            "\nInvestigation report saved to:"
        )

        print(
            INVESTIGATION_REPORT_FILE
        )

    # --------------------------------------------------------
    # RUN INVESTIGATION
    # --------------------------------------------------------

    def investigate(self):

        record = self.select_record()

        transformed_record = self.retrieve_test_record(
            record
        )

        predicted_class = self.verify_prediction(
            record,
            transformed_record
        )

        explanation = self.generate_shap_explanation(
            transformed_record,
            predicted_class
        )

        report = self.build_report(
            record,
            predicted_class,
            explanation
        )

        print("\n")
        print(report)

        self.save_report(report)

        print(
            "\nIndividual SHAP explanation saved to:"
        )

        print(
            INDIVIDUAL_EXPLANATION_FILE
        )

        return report


# ============================================================
# MAIN
# ============================================================

def main():

    try:

        investigator = ThreatInvestigator()

        investigator.investigate()

    except Exception as error:

        print("\n" + "=" * 70)
        print("THREAT INVESTIGATION FAILED")
        print("=" * 70)

        print(
            f"{type(error).__name__}: {error}"
        )

        raise


if __name__ == "__main__":

    main()
