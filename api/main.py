
from __future__ import annotations

import os
import sys
from contextlib import asynccontextmanager
from datetime import datetime, timezone
from io import BytesIO
from pathlib import Path

import numpy as np
import pandas as pd

from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse


# ============================================================
# PROJECT CONFIGURATION
# ============================================================

ROOT_DIR = Path(__file__).resolve().parents[1]

MAX_UPLOAD_BYTES = 25 * 1024 * 1024
MAX_ROWS = 10_000
ANOMALY_THRESHOLD = -0.034801

sys.path.insert(0, str(ROOT_DIR))

detector = None


# ============================================================
# APPLICATION STARTUP
# ============================================================

@asynccontextmanager
async def lifespan(app: FastAPI):
    global detector

    # Existing detection code uses project-relative paths.
    os.chdir(ROOT_DIR)

    try:
        from src.models.unified_detection import UnifiedThreatDetector

        detector = UnifiedThreatDetector()
        print("\nThreatLens AI API: models loaded successfully.")

    except Exception as exc:
        detector = None
        print(f"\nMODEL LOADING FAILED: {exc}")
        raise

    yield

    detector = None


# ============================================================
# FASTAPI APPLICATION
# ============================================================

app = FastAPI(
    title="ThreatLens AI",
    description=(
        "Explainable AI-powered network intrusion detection "
        "and threat investigation API."
    ),
    version="2.0.0",
    lifespan=lifespan,
)


# ============================================================
# CORS CONFIGURATION
# Allows the Next.js frontend to communicate with FastAPI.
# ============================================================

app.add_middleware(
    CORSMiddleware,
    allow_origins=[
        "http://localhost:3000",
        "http://127.0.0.1:3000",
    ],
    allow_credentials=False,
    allow_methods=["GET", "POST"],
    allow_headers=["*"],
)


# ============================================================
# HEALTH AND INFORMATION ENDPOINTS
# ============================================================

@app.get("/")
def home():
    return {
        "project": "ThreatLens AI",
        "message": "Welcome to ThreatLens AI",
        "status": "Running",
        "documentation": "/docs",
    }


@app.get("/health")
def health_check():
    return {
        "status": "healthy" if detector is not None else "unavailable",
        "models_loaded": detector is not None,
        "project": "ThreatLens AI",
        "timestamp": datetime.now(timezone.utc).isoformat(),
    }


@app.get("/model-info")
def model_info():
    if detector is None:
        raise HTTPException(
            status_code=503,
            detail="Detection models are not available.",
        )

    return {
        "classification_model": "XGBoost",
        "anomaly_detection_model": "Isolation Forest",
        "features_required": len(detector.feature_columns),
        "classes": detector.label_encoder.classes_.tolist(),
        "preprocessing": "Training-fitted median imputer",
        "anomaly_threshold": ANOMALY_THRESHOLD,
        "anomaly_threshold_status": "Provisional; requires validation",
    }


# ============================================================
# RISK SCORING
# Preserves the existing risk_scoring.py rules.
# ============================================================

def calculate_risk(record):

    predicted_class = str(record["Predicted_Class"])
    confidence = float(record["Model_Confidence"])
    anomalous = bool(record["Is_Anomalous"])
    assessment = str(record["Unified_Assessment"])
    priority = str(record["Investigation_Priority"]).upper()

    if not np.isfinite(confidence) or not 0 <= confidence <= 1:
        raise ValueError("Invalid model confidence.")

    # Component 1: supervised classification
    classification_score = (
        0 if predicted_class == "BENIGN"
        else 40 + round(confidence * 20)
    )

    # Component 2: anomaly detection
    anomaly_component = 20 if anomalous else 0

    # Component 3: agreement
    agreement_score = {
        "ATTACK_AND_ANOMALY": 20,
        "SUPERVISED_ATTACK_DETECTION": 10,
        "ANOMALOUS_BENIGN_CLASSIFICATION": 5,
        "BENIGN_CLASSIFICATION": 0,
    }.get(assessment, 0)

    # Component 4: investigation priority
    priority_component = {
        "HIGH": 10,
        "REVIEW": 5,
        "LOW": 0,
    }.get(priority, 0)

    risk_score = min(
        classification_score
        + anomaly_component
        + agreement_score
        + priority_component,
        100,
    )

    if risk_score >= 75:
        severity = "CRITICAL"
    elif risk_score >= 50:
        severity = "HIGH"
    elif risk_score >= 25:
        severity = "MEDIUM"
    else:
        severity = "LOW"

    return {
        "Classification_Score": classification_score,
        "Anomaly_Component": anomaly_component,
        "Agreement_Score": agreement_score,
        "Priority_Component": priority_component,
        "Risk_Score": risk_score,
        "Severity": severity,
    }


def generate_risk_explanation(record):

    predicted = str(record["Predicted_Class"])
    anomalous = bool(record["Is_Anomalous"])
    assessment = str(record["Unified_Assessment"])

    reasons = []

    if predicted == "BENIGN":
        reasons.append(
            "Supervised model classified traffic as BENIGN."
        )
    else:
        reasons.append(
            f"Supervised model classified traffic as {predicted}."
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
            "Both supervised and anomaly detection signals are present."
        )
    elif assessment == "ANOMALOUS_BENIGN_CLASSIFICATION":
        reasons.append(
            "Detection signals disagree; analyst review is recommended."
        )
    elif assessment == "SUPERVISED_ATTACK_DETECTION":
        reasons.append(
            "Supervised classification detected an attack."
        )

    return " ".join(reasons)


def generate_recommendation(severity):

    return {
        "CRITICAL": (
            "Prioritize immediate human analyst investigation. "
            "Validate evidence and assess containment options."
        ),
        "HIGH": (
            "Escalate for prompt security analyst review. "
            "Investigate related network activity."
        ),
        "MEDIUM": (
            "Monitor the record and investigate suspicious behavior "
            "using additional network context."
        ),
        "LOW": (
            "No immediate escalation indicated. "
            "Continue routine monitoring."
        ),
    }[severity]


# ============================================================
# MITRE ATT&CK CANDIDATE MAPPING
# Reuses the existing mitre_mapper.py mapping definitions.
# ============================================================

def map_mitre(predicted_class):

    from src.analyst.mitre_mapper import get_mapping

    mappings, status = get_mapping(predicted_class)

    return {
        "Mapping_Status": status,
        "Technique_IDs": [item["id"] for item in mappings],
        "Technique_Names": [item["name"] for item in mappings],
        "Tactics": [item["tactic"] for item in mappings],
        "Mapping_Confidence": [
            item["confidence"] for item in mappings
        ],
        "Mapping_Reason": [
            item["reason"] for item in mappings
        ],
        "Additional_Evidence_Required": [
            item["evidence"] for item in mappings
        ],
        "Technique_URLs": [
            f"https://attack.mitre.org/techniques/{item['id']}/"
            for item in mappings
        ],
        "Candidate_Count": len(mappings),
    }


# ============================================================
# INPUT VALIDATION
# ============================================================

def validate_uploaded_data(data: pd.DataFrame):

    if data.empty:
        raise ValueError("Uploaded CSV contains no records.")

    if len(data) > MAX_ROWS:
        raise ValueError(
            f"Maximum allowed records per request: {MAX_ROWS:,}."
        )

    if data.columns.duplicated().any():
        raise ValueError("Duplicate column names detected.")

    expected = set(detector.feature_columns)
    received = set(data.columns)

    missing = sorted(expected - received)
    extra = sorted(received - expected)

    if missing or extra:
        raise ValueError({
            "missing_features": missing,
            "unexpected_columns": extra,
            "expected_feature_count": len(expected),
            "received_feature_count": len(data.columns),
        })

    # Check that each feature has at least one numeric value.
    for column in detector.feature_columns:
        numeric = pd.to_numeric(data[column], errors="coerce")

        finite_values = numeric.replace(
            [np.inf, -np.inf], np.nan
        ).dropna()

        if finite_values.empty:
            raise ValueError(
                f"Feature '{column}' contains no valid numeric values."
            )

    return True


# ============================================================
# CSV PREDICTION ENDPOINT
# ============================================================

@app.post("/predict")
async def predict(file: UploadFile = File(...)):

    if detector is None:
        raise HTTPException(
            status_code=503,
            detail="Detection models are not loaded.",
        )

    filename = file.filename or ""

    if not filename.lower().endswith(".csv"):
        raise HTTPException(
            status_code=400,
            detail="Only CSV files are accepted.",
        )

    try:
        raw_data = await file.read(MAX_UPLOAD_BYTES + 1)

        if len(raw_data) > MAX_UPLOAD_BYTES:
            raise HTTPException(
                status_code=413,
                detail="File exceeds the 25 MB upload limit.",
            )

        if not raw_data:
            raise HTTPException(
                status_code=400,
                detail="Uploaded file is empty.",
            )

        try:
            input_data = pd.read_csv(BytesIO(raw_data))
        except Exception as exc:
            raise HTTPException(
                status_code=400,
                detail=f"Unable to read CSV file: {str(exc)}",
            )

        try:
            validate_uploaded_data(input_data)
        except ValueError as exc:
            raise HTTPException(
                status_code=422,
                detail=str(exc),
            )

        # ----------------------------------------------------
        # UNIFIED MODEL DETECTION
        # ----------------------------------------------------

        detection_results = detector.predict(input_data)

        if len(detection_results) != len(input_data):
            raise HTTPException(
                status_code=500,
                detail="Input and prediction record counts differ.",
            )

        output_records = []

        for record in detection_results.to_dict(orient="records"):

            # Validate numeric model outputs before serialization.
            confidence = float(record["Model_Confidence"])
            anomaly_score = float(record["Anomaly_Score"])

            if not np.isfinite(confidence):
                raise ValueError("Model returned non-finite confidence.")

            if not np.isfinite(anomaly_score):
                raise ValueError("Model returned non-finite anomaly score.")

            risk = calculate_risk(record)
            mitre = map_mitre(record["Predicted_Class"])

            output_records.append({
                "Record_ID": int(record["Record_ID"]),
                "Predicted_Class": str(record["Predicted_Class"]),
                "Model_Confidence": confidence,
                "Anomaly_Score": anomaly_score,
                "Is_Anomalous": bool(record["Is_Anomalous"]),
                "Unified_Assessment": str(
                    record["Unified_Assessment"]
                ),
                "Investigation_Priority": str(
                    record["Investigation_Priority"]
                ),
                **risk,
                "Risk_Explanation": generate_risk_explanation(record),
                "Recommendation": generate_recommendation(
                    risk["Severity"]
                ),
                "MITRE_ATT&CK": mitre,
            })

        # ----------------------------------------------------
        # SUMMARY
        # ----------------------------------------------------

        severity_counts = {}

        for record in output_records:
            severity = record["Severity"]
            severity_counts[severity] = (
                severity_counts.get(severity, 0) + 1
            )

        prediction_counts = {}

        for record in output_records:
            label = record["Predicted_Class"]
            prediction_counts[label] = (
                prediction_counts.get(label, 0) + 1
            )

        anomalous_count = sum(
            record["Is_Anomalous"] for record in output_records
        )

        return JSONResponse(content={
            "status": "success",
            "project": "ThreatLens AI",
            "filename": filename,
            "total_records": len(output_records),
            "summary": {
                "predicted_class_distribution": prediction_counts,
                "severity_distribution": severity_counts,
                "anomalous_records": int(anomalous_count),
                "average_model_confidence": round(
                    float(
                        np.mean([
                            record["Model_Confidence"]
                            for record in output_records
                        ])
                    ),
                    6,
                ),
                "average_risk_score": round(
                    float(
                        np.mean([
                            record["Risk_Score"]
                            for record in output_records
                        ])
                    ),
                    2,
                ),
            },
            "limitations": [
                "Model confidence is not the probability that an attack occurred.",
                "Risk score is a heuristic prioritization score, not a calibrated probability.",
                "Anomaly threshold is provisional and requires independent validation.",
                "MITRE ATT&CK mappings are candidate hypotheses, not confirmed attribution.",
                "Human analyst review is required before taking security actions.",
            ],
            "results": output_records,
        })

    except HTTPException:
        raise

    except Exception as exc:
        print(f"Prediction error: {exc}")

        raise HTTPException(
            status_code=500,
            detail="Internal prediction error. Check the API server logs.",
        )

    finally:
        await file.close()
