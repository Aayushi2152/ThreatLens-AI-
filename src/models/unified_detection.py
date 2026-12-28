
import os
import joblib
import numpy as np
import pandas as pd

from xgboost import XGBClassifier
from sklearn.ensemble import IsolationForest


class UnifiedThreatDetector:

    def __init__(self):

        print("=" * 70)
        print("THREATLENS AI - UNIFIED THREAT DETECTION")
        print("=" * 70)

        self.xgb_model = None
        self.isolation_forest = None
        self.label_encoder = None
        self.feature_columns = None
        self.imputer = None
        self.if_feature_columns = None

        self.output_file = "reports/unified_detection_results.csv"

        self.load_artifacts()

    # ------------------------------------------------------
    # LOAD TRAINED MODELS AND PREPROCESSING ARTIFACTS
    # ------------------------------------------------------

    def load_artifacts(self):

        print("\nLoading trained models...")

        self.xgb_model = joblib.load(
            "artifacts/xgboost_grouped.pkl"
        )
        print("XGBoost model loaded.")

        self.isolation_forest = joblib.load(
            "artifacts/isolation_forest.pkl"
        )
        print("Isolation Forest model loaded.")

        self.label_encoder = joblib.load(
            "artifacts/xgboost_grouped_label_encoder.pkl"
        )
        print("Label encoder loaded.")

        self.feature_columns = joblib.load(
            "artifacts/xgboost_grouped_feature_columns.pkl"
        )
        print("XGBoost feature columns loaded.")

        preprocessor = joblib.load(
            "artifacts/grouped_preprocessor.pkl"
        )

        if isinstance(preprocessor, dict):
            self.imputer = preprocessor["imputer"]
            self.if_feature_columns = preprocessor.get(
                "feature_columns",
                self.feature_columns
            )
        else:
            self.imputer = preprocessor
            self.if_feature_columns = self.feature_columns

        print("Median imputer loaded.")

        # Isolation Forest feature columns
        if os.path.exists(
            "artifacts/isolation_forest_feature_columns.pkl"
        ):
            self.if_feature_columns = joblib.load(
                "artifacts/isolation_forest_feature_columns.pkl"
            )

        print("Isolation Forest feature columns loaded.")

        print("\nAll model artifacts loaded successfully.")

        if len(self.feature_columns) != 78:
            raise ValueError(
                f"Expected 78 XGBoost features, "
                f"found {len(self.feature_columns)}"
            )

        print("Feature validation passed.")
        print(f"Expected features: {len(self.feature_columns)}")

    # ------------------------------------------------------
    # INPUT VALIDATION
    # ------------------------------------------------------

    def validate_input(self, data):

        if not isinstance(data, pd.DataFrame):
            raise TypeError("Input must be a pandas DataFrame.")

        if data.empty:
            raise ValueError("Input dataset is empty.")

        if len(data.columns) != 78:
            raise ValueError(
                f"Expected 78 input features, "
                f"received {len(data.columns)}"
            )

        missing_columns = [
            col for col in self.feature_columns
            if col not in data.columns
        ]

        if missing_columns:
            raise ValueError(
                f"Missing required features: {missing_columns}"
            )

        return True

    # ------------------------------------------------------
    # PREPROCESS INPUT
    # ------------------------------------------------------

    def preprocess(self, data):

        print("\nPreprocessing network traffic...")

        self.validate_input(data)

        # Preserve the exact training feature order
        X = data[self.feature_columns].copy()

        # Convert all columns to numeric
        for col in X.columns:
            X[col] = pd.to_numeric(
                X[col],
                errors="coerce"
            )

        # Replace infinite values
        X.replace(
            [np.inf, -np.inf],
            np.nan,
            inplace=True
        )

        # Apply the training-fitted imputer
        X_transformed = self.imputer.transform(X)

        X_transformed = np.asarray(
            X_transformed,
            dtype=np.float32
        )

        if not np.isfinite(X_transformed).all():
            raise ValueError(
                "Preprocessing produced non-finite values."
            )

        print("Preprocessing completed.")

        return X_transformed

    # ------------------------------------------------------
    # RUN UNIFIED DETECTION
    # ------------------------------------------------------

    def predict(self, data):

        print("\nPreparing input data...")

        X = self.preprocess(data)

        # ----------------------------------------------
        # XGBOOST CLASSIFICATION
        # ----------------------------------------------

        print("\nRunning XGBoost classification...")

        probabilities = self.xgb_model.predict_proba(X)

        predicted_indices = np.argmax(
            probabilities,
            axis=1
        )

        predicted_classes = self.label_encoder.inverse_transform(
            predicted_indices
        )

        model_confidence = np.max(
            probabilities,
            axis=1
        )

        # ----------------------------------------------
        # ISOLATION FOREST ANOMALY DETECTION
        # ----------------------------------------------

        print("\nRunning Isolation Forest anomaly detection...")

        anomaly_scores = -self.isolation_forest.decision_function(X)

        # Provisional threshold selected during exploratory
        # threshold tuning. Validate on a separate validation
        # set before making production claims.
        anomaly_threshold = -0.034801

        is_anomalous = (
            anomaly_scores > anomaly_threshold
        )

        # ----------------------------------------------
        # UNIFIED ASSESSMENT
        # ----------------------------------------------

        unified_assessments = []
        investigation_priorities = []

        for predicted_class, anomalous in zip(
            predicted_classes,
            is_anomalous
        ):

            if predicted_class != "BENIGN" and anomalous:

                assessment = "ATTACK_AND_ANOMALY"
                priority = "HIGH"

            elif predicted_class != "BENIGN":

                assessment = "SUPERVISED_ATTACK_DETECTION"
                priority = "HIGH"

            elif anomalous:

                assessment = "ANOMALOUS_BENIGN_CLASSIFICATION"
                priority = "REVIEW"

            else:

                assessment = "BENIGN_CLASSIFICATION"
                priority = "LOW"

            unified_assessments.append(assessment)
            investigation_priorities.append(priority)

        # ----------------------------------------------
        # BUILD RESULTS
        # ----------------------------------------------

        results = pd.DataFrame({

            "Record_ID": np.arange(
                1,
                len(data) + 1
            ),

            "Predicted_Class": predicted_classes,

            "Model_Confidence": model_confidence,

            "Anomaly_Score": anomaly_scores,

            "Is_Anomalous": is_anomalous,

            "Unified_Assessment": unified_assessments,

            "Investigation_Priority": investigation_priorities

        })

        return results

    # ------------------------------------------------------
    # DISPLAY SUMMARY
    # ------------------------------------------------------

    def display_summary(self, results):

        print("\n" + "=" * 70)
        print("UNIFIED THREAT DETECTION SUMMARY")
        print("=" * 70)

        print(f"\nTotal records: {len(results):,}")

        print("\nPredicted class distribution:")
        print(
            results["Predicted_Class"].value_counts()
        )

        print("\nUnified assessment distribution:")
        print(
            results["Unified_Assessment"].value_counts()
        )

        print("\nInvestigation priority distribution:")
        print(
            results["Investigation_Priority"].value_counts()
        )

        print("\nAnomalous records:")
        print(
            int(results["Is_Anomalous"].sum())
        )

        print("\nAverage model confidence:")
        print(
            round(results["Model_Confidence"].mean(), 4)
        )

        print("\nPrediction confidence summary:")
        print(
            results["Model_Confidence"].describe()
        )

    # ------------------------------------------------------
    # SAVE RESULTS
    # ------------------------------------------------------

    def save_results(self, results):

        os.makedirs(
            "reports",
            exist_ok=True
        )

        results.to_csv(
            self.output_file,
            index=False
        )

        print(
            f"\nResults saved to: {self.output_file}"
        )


# ==========================================================
# RUN UNIFIED DETECTION ON THE COMPLETE TEST DATASET
# ==========================================================

if __name__ == "__main__":

    TEST_FILE = "data/processed/test_X.csv.gz"

    EXPECTED_RECORDS = 568187
    EXPECTED_FEATURES = 78

    detector = UnifiedThreatDetector()

    print("\nLoading FULL test dataset...")

    test_data = pd.read_csv(TEST_FILE)

    print(
        f"Test records loaded: {len(test_data):,}"
    )

    print(
        f"Feature count: {len(test_data.columns)}"
    )

    if len(test_data) != EXPECTED_RECORDS:
        raise ValueError(
            f"Expected {EXPECTED_RECORDS:,} test records, "
            f"but loaded {len(test_data):,}."
        )

    if len(test_data.columns) != EXPECTED_FEATURES:
        raise ValueError(
            f"Expected {EXPECTED_FEATURES} features, "
            f"but loaded {len(test_data.columns)}."
        )

    print("\nRunning unified detection on FULL test dataset...")

    results = detector.predict(test_data)

    if len(results) != len(test_data):
        raise RuntimeError(
            "Input and output record counts do not match."
        )

    if results["Record_ID"].duplicated().any():
        raise RuntimeError(
            "Duplicate Record_ID values detected."
        )

    detector.display_summary(results)

    detector.save_results(results)

    print("\n" + "=" * 70)
    print("FULL DATASET UNIFIED DETECTION COMPLETED")
    print("=" * 70)

    print(
        f"Input records:  {len(test_data):,}"
    )

    print(
        f"Output records: {len(results):,}"
    )
