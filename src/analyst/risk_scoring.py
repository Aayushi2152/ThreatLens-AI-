
import os
import pandas as pd
import numpy as np


# ============================================================
# THREATLENS AI - RISK SCORING AND SEVERITY ENGINE
# ============================================================

PROJECT_ROOT = os.path.abspath(
    os.path.join(os.path.dirname(__file__), "..", "..")
)

REPORT_DIR = os.path.join(PROJECT_ROOT, "reports")

INPUT_FILE = os.path.join(
    REPORT_DIR,
    "unified_detection_results.csv"
)

OUTPUT_FILE = os.path.join(
    REPORT_DIR,
    "risk_scoring_results.csv"
)


class ThreatRiskScorer:

    def __init__(self):

        print("=" * 70)
        print("THREATLENS AI - RISK SCORING ENGINE")
        print("=" * 70)

        os.makedirs(REPORT_DIR, exist_ok=True)

        self.data = None

        self.load_data()

    # --------------------------------------------------------
    # LOAD DETECTION RESULTS
    # --------------------------------------------------------

    def load_data(self):

        if not os.path.exists(INPUT_FILE):

            raise FileNotFoundError(
                f"Detection file not found: {INPUT_FILE}"
            )

        self.data = pd.read_csv(INPUT_FILE)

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
            if col not in self.data.columns
        ]

        if missing:

            raise ValueError(
                f"Missing required columns: {missing}"
            )

        if self.data.empty:

            raise ValueError(
                "Detection results are empty."
            )

        print(
            f"\nDetection records loaded: {len(self.data):,}"
        )

    # --------------------------------------------------------
    # NORMALIZE BOOLEAN VALUES
    # --------------------------------------------------------

    @staticmethod
    def normalize_boolean(value):

        if isinstance(value, (bool, np.bool_)):
            return bool(value)

        if pd.isna(value):
            return False

        return str(value).strip().lower() in (
            "true", "1", "yes"
        )

    # --------------------------------------------------------
    # CALCULATE RISK SCORE
    # --------------------------------------------------------

    def calculate_risk_score(self, record):

        predicted_class = str(
            record["Predicted_Class"]
        ).strip()

        confidence = float(
            record["Model_Confidence"]
        )

        assessment = str(
            record["Unified_Assessment"]
        ).strip()

        priority = str(
            record["Investigation_Priority"]
        ).strip().upper()

        anomalous = self.normalize_boolean(
            record["Is_Anomalous"]
        )

        # Validate model confidence.
        if not np.isfinite(confidence):
            raise ValueError(
                "Model confidence must be finite."
            )

        if not 0 <= confidence <= 1:
            raise ValueError(
                f"Invalid model confidence: {confidence}"
            )

        # ----------------------------------------------------
        # COMPONENT 1: SUPERVISED CLASSIFICATION
        # ----------------------------------------------------

        if predicted_class == "BENIGN":

            classification_score = 0

        else:

            classification_score = 40

            # Confidence adjusts the classification signal.
            classification_score += round(
                confidence * 20
            )

        # ----------------------------------------------------
        # COMPONENT 2: ANOMALY DETECTION
        # ----------------------------------------------------

        anomaly_score = 20 if anomalous else 0

        # ----------------------------------------------------
        # COMPONENT 3: MODEL AGREEMENT
        # ----------------------------------------------------

        if assessment == "ATTACK_AND_ANOMALY":

            agreement_score = 20

        elif assessment == "SUPERVISED_ATTACK_DETECTION":

            agreement_score = 10

        elif assessment == "ANOMALOUS_BENIGN_CLASSIFICATION":

            agreement_score = 5

        else:

            agreement_score = 0

        # ----------------------------------------------------
        # COMPONENT 4: EXISTING INVESTIGATION PRIORITY
        # ----------------------------------------------------

        priority_score = {
            "HIGH": 10,
            "REVIEW": 5,
            "LOW": 0
        }.get(priority, 0)

        # ----------------------------------------------------
        # FINAL SCORE
        # ----------------------------------------------------

        raw_score = (
            classification_score
            + anomaly_score
            + agreement_score
            + priority_score
        )

        risk_score = min(
            max(raw_score, 0),
            100
        )

        return {
            "Classification_Score": classification_score,
            "Anomaly_Component": anomaly_score,
            "Agreement_Score": agreement_score,
            "Priority_Component": priority_score,
            "Risk_Score": risk_score
        }

    # --------------------------------------------------------
    # MAP SCORE TO SEVERITY
    # --------------------------------------------------------

    @staticmethod
    def assign_severity(risk_score):

        if risk_score >= 75:
            return "CRITICAL"

        elif risk_score >= 50:
            return "HIGH"

        elif risk_score >= 25:
            return "MEDIUM"

        return "LOW"

    # --------------------------------------------------------
    # GENERATE RISK EXPLANATION
    # --------------------------------------------------------

    def generate_risk_explanation(self, record):

        reasons = []

        predicted_class = str(
            record["Predicted_Class"]
        )

        anomalous = self.normalize_boolean(
            record["Is_Anomalous"]
        )

        assessment = str(
            record["Unified_Assessment"]
        )

        if predicted_class != "BENIGN":

            reasons.append(
                f"Supervised model classified traffic as "
                f"{predicted_class}."
            )

        else:

            reasons.append(
                "Supervised model classified traffic as BENIGN."
            )

        if anomalous:

            reasons.append(
                "Isolation Forest flagged unusual traffic behavior."
            )

        else:

            reasons.append(
                "Isolation Forest did not flag this record as anomalous."
            )

        if assessment == "ATTACK_AND_ANOMALY":

            reasons.append(
                "Both supervised and anomaly detection signals "
                "are present."
            )

        elif assessment == "ANOMALOUS_BENIGN_CLASSIFICATION":

            reasons.append(
                "Anomaly detection and supervised classification "
                "disagree; analyst review is recommended."
            )

        elif assessment == "SUPERVISED_ATTACK_DETECTION":

            reasons.append(
                "Supervised classification detected an attack, "
                "but anomaly detection did not flag it."
            )

        return " ".join(reasons)

    # --------------------------------------------------------
    # GENERATE RECOMMENDATION
    # --------------------------------------------------------

    @staticmethod
    def generate_recommendation(severity):

        recommendations = {

            "CRITICAL":
                "Prioritize immediate human analyst investigation. "
                "Validate evidence and assess containment options.",

            "HIGH":
                "Escalate for prompt security analyst review. "
                "Investigate related network activity.",

            "MEDIUM":
                "Monitor the record and investigate suspicious "
                "behavior using additional network context.",

            "LOW":
                "No immediate escalation indicated. Continue "
                "routine monitoring."
        }

        return recommendations[severity]

    # --------------------------------------------------------
    # PROCESS ALL RECORDS
    # --------------------------------------------------------

    def process_records(self):

        print("\nCalculating risk scores...")

        results = []

        for _, record in self.data.iterrows():

            components = self.calculate_risk_score(
                record
            )

            severity = self.assign_severity(
                components["Risk_Score"]
            )

            result = {

                "Record_ID": record["Record_ID"],

                "Predicted_Class": record["Predicted_Class"],

                "Model_Confidence": record["Model_Confidence"],

                "Is_Anomalous": self.normalize_boolean(
                    record["Is_Anomalous"]
                ),

                "Unified_Assessment": record["Unified_Assessment"],

                **components,

                "Severity": severity,

                "Risk_Explanation":
                    self.generate_risk_explanation(record),

                "Recommendation":
                    self.generate_recommendation(severity)

            }

            results.append(result)

        results_df = pd.DataFrame(results)

        results_df.to_csv(
            OUTPUT_FILE,
            index=False
        )

        print(
            "\nRisk scoring completed successfully."
        )

        print(
            f"Results saved to: {OUTPUT_FILE}"
        )

        return results_df

    # --------------------------------------------------------
    # DISPLAY SUMMARY
    # --------------------------------------------------------

    @staticmethod
    def display_summary(results):

        print("\n" + "=" * 70)
        print("RISK SCORING SUMMARY")
        print("=" * 70)

        print(
            f"\nTotal records analyzed: {len(results):,}"
        )

        print("\nSeverity distribution:")

        distribution = (
            results["Severity"]
            .value_counts()
            .reindex(
                ["CRITICAL", "HIGH", "MEDIUM", "LOW"],
                fill_value=0
            )
        )

        print(distribution.to_string())

        print("\nAverage risk score:")

        print(
            f"{results['Risk_Score'].mean():.2f}/100"
        )

        print("\nHighest-risk records:")

        top_records = results.sort_values(
            "Risk_Score",
            ascending=False
        ).head(10)

        print(
            top_records[
                [
                    "Record_ID",
                    "Predicted_Class",
                    "Risk_Score",
                    "Severity"
                ]
            ].to_string(index=False)
        )

    # --------------------------------------------------------
    # MAIN EXECUTION
    # --------------------------------------------------------

    def run(self):

        results = self.process_records()

        self.display_summary(results)

        print("\nRisk scoring engine completed.")


# ============================================================
# MAIN
# ============================================================

def main():

    scorer = ThreatRiskScorer()

    scorer.run()


if __name__ == "__main__":

    main()
