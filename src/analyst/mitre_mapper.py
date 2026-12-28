
"""
ThreatLens AI - MITRE ATT&CK Mapping Engine

Evidence-qualified mapping of predicted attack classes
to candidate MITRE ATT&CK techniques.

Mappings are hypotheses for analyst investigation,
not confirmation of attacker behavior.

Input:
    reports/risk_scoring_results.csv

Output:
    reports/mitre_attack_mapping.csv
"""

from pathlib import Path

import pandas as pd


# =========================================================
# PATHS
# =========================================================

ROOT_DIR = Path(__file__).resolve().parents[2]

INPUT_FILE = ROOT_DIR / "reports" / "risk_scoring_results.csv"
DETECTION_FILE = ROOT_DIR / "reports" / "unified_detection_results.csv"

OUTPUT_FILE = ROOT_DIR / "reports" / "mitre_attack_mapping.csv"


# =========================================================
# REQUIRED INPUT
# =========================================================

REQUIRED_COLUMNS = [
    "Record_ID",
    "Predicted_Class",
    "Risk_Score",
    "Severity",
]


# =========================================================
# MITRE ATT&CK CANDIDATE MAPPINGS
# =========================================================

MITRE_MAPPINGS = {

    "ddos": [
        {
            "id": "T1498",
            "name": "Network Denial of Service",
            "tactic": "Impact",
            "confidence": "Moderate",
            "reason": (
                "The predicted DDoS category is consistent with "
                "network denial-of-service activity."
            ),
            "evidence": (
                "Traffic volume, packet rates, target availability "
                "impact, and evidence of bandwidth exhaustion."
            ),
        }
    ],

    "dos hulk": [
        {
            "id": "T1498",
            "name": "Network Denial of Service",
            "tactic": "Impact",
            "confidence": "Low",
            "reason": (
                "The predicted DoS category may be consistent with "
                "network denial-of-service activity."
            ),
            "evidence": (
                "Network traffic characteristics and evidence "
                "of bandwidth exhaustion."
            ),
        },
        {
            "id": "T1499",
            "name": "Endpoint Denial of Service",
            "tactic": "Impact",
            "confidence": "Low",
            "reason": (
                "The predicted DoS category may involve endpoint "
                "or application resource exhaustion."
            ),
            "evidence": (
                "Server resource utilization, service degradation, "
                "and endpoint availability."
            ),
        },
    ],

    "dos goldeneye": [
        {
            "id": "T1498",
            "name": "Network Denial of Service",
            "tactic": "Impact",
            "confidence": "Low",
            "reason": (
                "The predicted DoS category is a candidate for "
                "network denial-of-service behavior."
            ),
            "evidence": (
                "Traffic characteristics and evidence of network "
                "availability impact."
            ),
        },
        {
            "id": "T1499",
            "name": "Endpoint Denial of Service",
            "tactic": "Impact",
            "confidence": "Low",
            "reason": (
                "The predicted DoS category may involve endpoint "
                "resource exhaustion."
            ),
            "evidence": (
                "Target server resource utilization and service "
                "availability evidence."
            ),
        },
    ],

    "dos slowhttptest": [
        {
            "id": "T1498",
            "name": "Network Denial of Service",
            "tactic": "Impact",
            "confidence": "Low",
            "reason": (
                "The predicted DoS category may be consistent with "
                "network denial-of-service activity."
            ),
            "evidence": (
                "Traffic characteristics and evidence of network "
                "availability impact."
            ),
        },
        {
            "id": "T1499",
            "name": "Endpoint Denial of Service",
            "tactic": "Impact",
            "confidence": "Low",
            "reason": (
                "The predicted DoS category may involve application "
                "or endpoint resource exhaustion."
            ),
            "evidence": (
                "Web server resource metrics and service availability."
            ),
        },
    ],

    "dos slowloris": [
        {
            "id": "T1498",
            "name": "Network Denial of Service",
            "tactic": "Impact",
            "confidence": "Low",
            "reason": (
                "The predicted DoS category may be consistent with "
                "network denial-of-service activity."
            ),
            "evidence": (
                "Network-level impact and traffic characteristics."
            ),
        },
        {
            "id": "T1499",
            "name": "Endpoint Denial of Service",
            "tactic": "Impact",
            "confidence": "Low",
            "reason": (
                "The predicted DoS category may involve exhaustion "
                "of endpoint or application resources."
            ),
            "evidence": (
                "Web server connection limits and resource utilization."
            ),
        },
    ],

    "portscan": [
        {
            "id": "T1046",
            "name": "Network Service Discovery",
            "tactic": "Discovery",
            "confidence": "Moderate",
            "reason": (
                "The predicted PortScan category is consistent "
                "with network service discovery behavior."
            ),
            "evidence": (
                "Destination diversity, port probing patterns, "
                "and connection behavior across hosts."
            ),
        }
    ],

    "ftp-patator": [
        {
            "id": "T1110",
            "name": "Brute Force",
            "tactic": "Credential Access",
            "confidence": "Moderate",
            "reason": (
                "The predicted FTP-Patator category is consistent "
                "with repeated credential-guessing attempts."
            ),
            "evidence": (
                "FTP authentication logs and repeated failed logins."
            ),
        }
    ],

    "ssh-patator": [
        {
            "id": "T1110",
            "name": "Brute Force",
            "tactic": "Credential Access",
            "confidence": "Moderate",
            "reason": (
                "The predicted SSH-Patator category is consistent "
                "with repeated credential-guessing attempts."
            ),
            "evidence": (
                "SSH authentication logs and repeated failed logins."
            ),
        }
    ],

    "web attack - brute force": [
        {
            "id": "T1110",
            "name": "Brute Force",
            "tactic": "Credential Access",
            "confidence": "Low",
            "reason": (
                "The predicted web brute-force category is a "
                "candidate for credential-guessing activity."
            ),
            "evidence": (
                "Web authentication logs and repeated failed logins."
            ),
        }
    ],

    "web attack - sql injection": [
        {
            "id": "T1190",
            "name": "Exploit Public-Facing Application",
            "tactic": "Initial Access",
            "confidence": "Low",
            "reason": (
                "The predicted SQL injection category may indicate "
                "attempted exploitation of an application weakness."
            ),
            "evidence": (
                "HTTP requests, application logs, database errors, "
                "and evidence of successful exploitation."
            ),
        }
    ],

    "web attack - xss": [
        {
            "id": "T1189",
            "name": "Drive-by Compromise",
            "tactic": "Initial Access",
            "confidence": "Low",
            "reason": (
                "XSS alone does not establish Drive-by Compromise. "
                "This candidate requires evidence of malicious-site "
                "delivery and victim interaction."
            ),
            "evidence": (
                "Browser telemetry, delivery mechanism, victim "
                "interaction, and evidence of compromise."
            ),
        }
    ],
}


# =========================================================
# LABELS REQUIRING MANUAL REVIEW
# =========================================================

REVIEW_REQUIRED_CLASSES = {
    "bot",
    "infiltration",
    "heartbleed",
}


# =========================================================
# HELPERS
# =========================================================

def normalize_label(label):

    if pd.isna(label):
        return ""

    return " ".join(
        str(label).strip().lower().split()
    )


def get_mapping(predicted_class):

    label = normalize_label(predicted_class)

    if label == "benign":
        return [], "NOT_APPLICABLE"

    mappings = MITRE_MAPPINGS.get(label)

    if mappings:
        return mappings, "CANDIDATE_MAPPING"

    return [], "REVIEW_REQUIRED"


def safe_value(row, column, default=None):

    value = row.get(column, default)

    if pd.isna(value):
        return default

    return value


# =========================================================
# LOAD DETECTION CONTEXT
# =========================================================

def load_detection_context():

    if not DETECTION_FILE.exists():
        raise FileNotFoundError(
            f"Detection file not found: {DETECTION_FILE}"
        )

    detection = pd.read_csv(DETECTION_FILE)

    required = [
        "Record_ID",
        "Model_Confidence",
        "Unified_Assessment",
        "Investigation_Priority",
    ]

    missing = [
        col for col in required
        if col not in detection.columns
    ]

    if missing:
        raise ValueError(
            f"Detection file missing columns: {missing}"
        )

    if detection["Record_ID"].duplicated().any():
        raise ValueError(
            "Duplicate Record_ID in detection results."
        )

    return detection[required]


# =========================================================
# BUILD MAPPING RECORD
# =========================================================

def build_output_record(row, detection_lookup):

    record_id = row["Record_ID"]

    predicted_class = row["Predicted_Class"]

    mappings, status = get_mapping(predicted_class)

    detection = detection_lookup.get(record_id, {})

    record = {

        "Record_ID": record_id,

        "Predicted_Class": predicted_class,

        "Risk_Score": safe_value(row, "Risk_Score"),

        "Severity": safe_value(row, "Severity"),

        "Model_Confidence": detection.get(
            "Model_Confidence"
        ),

        "Unified_Assessment": detection.get(
            "Unified_Assessment"
        ),

        "Investigation_Priority": detection.get(
            "Investigation_Priority"
        ),

        "Mapping_Status": status,

    }

    if not mappings:

        record.update({

            "Technique_IDs": "",

            "Technique_Names": "",

            "Tactics": "",

            "Mapping_Confidence": "",

            "Mapping_Reason": (
                "No specific ATT&CK technique assigned "
                "from the available prediction evidence."
            ),

            "Additional_Evidence_Required": (
                "Review relevant network, authentication, "
                "endpoint, and application telemetry."
            ),

            "Technique_URLs": "",

            "Candidate_Count": 0,

        })

        return record

    record.update({

        "Technique_IDs": "; ".join(
            item["id"] for item in mappings
        ),

        "Technique_Names": "; ".join(
            item["name"] for item in mappings
        ),

        "Tactics": "; ".join(
            item["tactic"] for item in mappings
        ),

        "Mapping_Confidence": "; ".join(
            item["confidence"] for item in mappings
        ),

        "Mapping_Reason": " | ".join(
            item["reason"] for item in mappings
        ),

        "Additional_Evidence_Required": " | ".join(
            item["evidence"] for item in mappings
        ),

        "Technique_URLs": "; ".join(
            f"https://attack.mitre.org/techniques/{item['id']}/"
            for item in mappings
        ),

        "Candidate_Count": len(mappings),

    })

    return record


# =========================================================
# MAIN ENGINE
# =========================================================

def main():

    print("=" * 70)
    print("THREATLENS AI - MITRE ATT&CK MAPPING ENGINE")
    print("=" * 70)

    # Load risk scores
    if not INPUT_FILE.exists():
        raise FileNotFoundError(
            f"Risk scoring file not found: {INPUT_FILE}"
        )

    risk_df = pd.read_csv(INPUT_FILE)

    print(
        f"\nRisk scoring records loaded: {len(risk_df):,}"
    )

    missing = [
        col for col in REQUIRED_COLUMNS
        if col not in risk_df.columns
    ]

    if missing:
        raise ValueError(
            f"Missing required risk columns: {missing}"
        )

    if risk_df["Record_ID"].duplicated().any():
        raise ValueError(
            "Duplicate Record_ID values in risk scoring data."
        )

    # Load detection context
    detection_df = load_detection_context()

    print(
        f"Detection context records: {len(detection_df):,}"
    )

    if set(risk_df["Record_ID"]) != set(
        detection_df["Record_ID"]
    ):
        raise ValueError(
            "Risk scoring and detection Record_ID values do not match."
        )

    detection_lookup = (
        detection_df.set_index("Record_ID")
        .to_dict(orient="index")
    )

    # Generate mappings
    print("\nGenerating ATT&CK candidate mappings...")

    output_records = []

    for row in risk_df.to_dict(orient="records"):

        output_records.append(
            build_output_record(
                row,
                detection_lookup
            )
        )

    results = pd.DataFrame(output_records)

    # Validate output
    if len(results) != len(risk_df):
        raise RuntimeError(
            "Output count does not match input count."
        )

    if results["Record_ID"].duplicated().any():
        raise RuntimeError(
            "Duplicate output Record_ID values."
        )

    # Save
    OUTPUT_FILE.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    results.to_csv(
        OUTPUT_FILE,
        index=False
    )

    # Summary
    print("\nMITRE MAPPING COMPLETED")
    print("-" * 70)

    print(f"Input records: {len(risk_df):,}")
    print(f"Output records: {len(results):,}")

    print("\nMapping status distribution:")

    print(
        results["Mapping_Status"]
        .value_counts()
        .to_string()
    )

    print("\nPredicted class distribution:")

    print(
        results["Predicted_Class"]
        .value_counts()
        .to_string()
    )

    print("\nTechnique distribution:")

    technique_counts = {}

    for value in results["Technique_IDs"].fillna(""):

        for technique_id in value.split(";"):

            technique_id = technique_id.strip()

            if technique_id:

                technique_counts[technique_id] = (
                    technique_counts.get(technique_id, 0) + 1
                )

    if technique_counts:

        for technique_id, count in sorted(
            technique_counts.items(),
            key=lambda item: item[1],
            reverse=True
        ):

            print(
                f"{technique_id}: {count:,} records"
            )

    else:
        print("No candidate techniques assigned.")

    print("\nClasses requiring analyst review:")

    review = results[
        results["Mapping_Status"] == "REVIEW_REQUIRED"
    ]

    if not review.empty:

        print(
            review["Predicted_Class"]
            .value_counts()
            .to_string()
        )

    else:
        print("None")

    print("\nOutput validation:")

    print(
        "One row per detection:",
        len(results) == len(risk_df)
    )

    print(
        "Unique Record_ID values:",
        results["Record_ID"].nunique()
    )

    print("\nOutput saved:")
    print(OUTPUT_FILE)

    print("\n" + "=" * 70)
    print("MITRE ATT&CK MAPPING ENGINE FINISHED")
    print("=" * 70)


if __name__ == "__main__":
    main()
