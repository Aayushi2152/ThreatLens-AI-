# ThreatLens AI

### Explainable AI-Powered Network Intrusion Detection & Threat Investigation Platform

ThreatLens AI is a machine-learning-powered network intrusion detection and threat investigation platform. It combines supervised attack classification, unsupervised anomaly detection, explainable AI, risk prioritization, and MITRE ATT&CK candidate mapping in a unified dashboard.

The platform allows security analysts to upload network-flow CSV files and investigate suspicious network activity through an interactive web interface.

## Live Demo

**Try ThreatLens AI:**[Open Live Dashboard](https://threatlens-a9k6op8z7-aayushi2152.vercel.app/)

**Backend API:** [ThreatLens AI API](https://threatlens-ai-api-xgg0.onrender.com/)

**API Documentation:** [Explore FastAPI Swagger Docs](https://threatlens-ai-api-xgg0.onrender.com/docs)

**Backend Health:** [Check API Status](https://threatlens-ai-api-xgg0.onrender.com/health)

The application is deployed using Vercel (frontend) and Render (backend). The free backend instance may take 50 seconds or more to wake up after inactivity.

## Key Features

- **Multiclass intrusion detection:** XGBoost classifies network traffic into 15 categories.
- **Anomaly detection:** Isolation Forest identifies unusual network behavior.
- **Unified threat assessment:** Combines classification and anomaly signals.
- **Explainable AI:** SHAP analysis identifies influential network features.
- **Risk prioritization:** Assigns heuristic risk scores and severity levels.
- **MITRE ATT&CK mapping:** Suggests candidate techniques based on predicted attack classes.
- **Interactive SOC dashboard:** Displays detection summaries, severity distributions, and investigation details.
- **API integration:** FastAPI provides prediction and model-information endpoints.
- **Input validation:** Enforces CSV schema, file-size, and row-count limits.

## Architecture

```text
          Network Flow CSV
                  |
                  v
        FastAPI Upload Endpoint
                  |
                  v
        Input Validation
        (78 Network Features)
                  |
                  v
       Training-Fitted Preprocessor
                  |
          +-------+-------+
          |               |
          v               v
       XGBoost       Isolation Forest
       Classifier     Anomaly Detector
          |               |
          +-------+-------+
                  |
                  v
          Unified Assessment
                  |
          +-------+--------+
          |       |        |
          v       v        v
        Risk    MITRE    Investigation
       Scoring  Mapping    Details
          |       |        |
          +-------+--------+
                  |
                  v
             FastAPI
                  |
                  v
          Next.js Dashboard
```

## Technology Stack

| Layer             | Technologies                         |
| ----------------- | ------------------------------------ |
| Programming       | Python, TypeScript                   |
| Machine Learning  | XGBoost, Scikit-learn                |
| Explainability    | SHAP                                 |
| Data Processing   | Pandas, NumPy                        |
| Backend           | FastAPI, Uvicorn                     |
| Frontend          | Next.js, React                       |
| UI                | Tailwind CSS, Lucide React, Recharts |
| Model Persistence | Joblib / Pickle                      |
| Dataset           | CIC-IDS2017                          |

## Machine Learning Models

### 1. XGBoost — Multiclass Classification

Trained using a group-aware train/test split to reduce the risk of duplicate network flows appearing across both sets.

- 78 network-flow features
- 15 traffic classes
- 200 boosting trees
- Maximum tree depth: 8
- Learning rate: 0.1
- Histogram-based tree construction

### 2. Isolation Forest — Anomaly Detection

Trained using benign training records to identify network flows that deviate from normal traffic patterns.

The anomaly detector provides a complementary signal rather than independently proving malicious activity.

### 3. Unified Threat Assessment

Combines:

- Predicted attack category
- Model confidence
- Anomaly score
- Anomaly flag
- Investigation priority

### 4. Explainable AI

SHAP is used to investigate feature contributions to model predictions and understand which network-flow characteristics influence classification.

SHAP explanations indicate model behavior; they do not establish causation.

### 5. Risk Scoring

A heuristic scoring engine combines classification, anomaly detection, model agreement, and investigation priority.

Severity categories:

- Critical
- High
- Medium
- Low

Risk scores are prioritization indicators, not calibrated probabilities of compromise.

### 6. MITRE ATT&CK Candidate Mapping

Maps supported predicted attack categories to potential MITRE ATT&CK techniques.

Examples:

- DDoS → T1498: Network Denial of Service
- PortScan → T1046: Network Service Discovery
- Brute Force → T1110: Brute Force
- SQL Injection → T1190: Exploit Public-Facing Application

Mappings are hypotheses requiring additional evidence, not confirmed attacker attribution.

---

## Evaluation Results

Evaluation was performed on the group-aware CIC-IDS2017 test split.

### XGBoost Multiclass Classification

| Metric            |   Result |
| ----------------- | -------: |
| Accuracy          | 99.9183% |
| Macro Precision   | 93.8335% |
| Macro Recall      | 89.2170% |
| Macro F1-score    | 91.1052% |
| Weighted F1-score | 99.9160% |

### Binary Attack Detection

| Metric           |   Result |
| ---------------- | -------: |
| Accuracy         | 99.9461% |
| Attack Precision | 99.8380% |
| Attack Recall    | 99.8850% |
| Attack F1-score  | 99.8615% |

**Important evaluation considerations:**

- The dataset contains substantial class imbalance.
- Rare classes have very small test support.
- XSS recall is approximately 33.85%, indicating an important weakness.
- Bot recall is approximately 78.34%.
- Results are based on CIC-IDS2017, not independent real-world network traffic.
- The reported binary metrics should not be interpreted as proof of production detection performance.

See `reports/evaluation/` for detailed classification reports, confusion matrices, and evaluation summaries.

## Dataset

**CIC-IDS2017**

The project uses eight CIC-IDS2017 source CSV files.

Dataset preparation included:

- Label normalization
- Duplicate analysis
- Conflicting-label investigation
- Removal of ambiguous conflicting records
- Group-aware train/test splitting
- Training-only imputation
- Feature validation and transformation

| Dataset Property                          |     Value |
| ----------------------------------------- | --------: |
| Original records                          | 2,830,743 |
| Features                                  |        78 |
| Classes                                   |        15 |
| Modeling records after conflict exclusion | 2,823,723 |
| Training records                          | 2,255,536 |
| Testing records                           |   568,187 |
| Overlapping feature groups                |         0 |

The CIC-IDS2017 dataset is not included in this repository. Obtain it from the official Canadian Institute for Cybersecurity dataset source and follow its applicable terms.

## Project Structure

ThreatLens-AI/
|
+-- api/
| +-- main.py
|
+-- artifacts/
| +-- xgboost_grouped.pkl
| +-- isolation_forest.pkl
| +-- xgboost_grouped_label_encoder.pkl
| +-- xgboost_grouped_feature_columns.pkl
| +-- isolation_forest_feature_columns.pkl
| +-- grouped_preprocessor.pkl
|
+-- docs/
| +-- screenshots/
| +-- dashboard.png
| +-- attack-detection-1.png
| +-- attack-detection-2.png
| +-- benign-detection-1.png
| +-- benign-detection-2.png
| +-- benign-detection-3.png
|
+-- frontend/
| +-- src/
| | +-- app/
| | +-- page.tsx
| | +-- layout.tsx
| | +-- globals.css
| +-- package.json
| +-- package-lock.json
|
+-- reports/
| +-- evaluation/
| +-- model_comparison.md
| +-- generalization_analysis.md
|
+-- src/
| +-- analyst/
| +-- evaluation/
| +-- explainability/
| +-- models/
| +-- preprocessing/
|
+-- .gitignore
+-- requirements.txt
+-- README.md

````

## Installation and Local Setup

### Prerequisites

- Python 3.10 or newer, with compatible package versions
- Node.js and npm
- Git

### 1. Clone the Repository

```bash
git clone https://github.com/Aayushi2152/ThreatLens-AI-.git
cd ThreatLens-AI-
````

### 2. Set Up Python

From the project root:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1

pip install -r requirements.txt
```

### 3. Start the FastAPI Backend

```powershell
python -m uvicorn api.main:app --reload
```

Backend:

`http://127.0.0.1:8000`

API documentation:

`http://127.0.0.1:8000/docs`

Health check:

`http://127.0.0.1:8000/health`

### 4. Configure the Frontend

Open another terminal:

```powershell
cd frontend
npm install
```

Create `frontend/.env.local`:

```env
NEXT_PUBLIC_API_URL=http://127.0.0.1:8000
```

### 5. Start the Next.js Frontend

```powershell
npm run dev
```

Open:

`http://localhost:3000`

### 6. Production Build Check

```powershell
npm run build
```

The frontend production build has been tested successfully.

---

## API Endpoints

| Endpoint      | Method | Purpose                   |
| ------------- | ------ | ------------------------- |
| `/`           | GET    | API information           |
| `/health`     | GET    | Health and model status   |
| `/model-info` | GET    | Model metadata            |
| `/predict`    | POST   | Network-flow CSV analysis |

The prediction endpoint validates the uploaded CSV before passing the data through the detection pipeline.

Current upload limits:

- Maximum file size: 25 MB
- Maximum rows: 10,000
- Required features: 78

## Screenshots

### 1. Main SOC Dashboard

![ThreatLens AI Dashboard](docs/screenshots/dashboard.png)

### 2. Attack Detection — Sample 1

![Attack Detection Sample 1](docs/screenshots/attack-detection-1.png)

### 3. Attack Detection — Sample 2

![Attack Detection Sample 2](docs/screenshots/attack-detection-2.png)

### 4. Benign Traffic Detection — Sample 1

![Benign Traffic Sample 1](docs/screenshots/benign-detection-1.png)

### 5. Benign Traffic Detection — Sample 2

![Benign Traffic Sample 2](docs/screenshots/benign-detection-2.png)

### 6. Benign Traffic Detection — Sample 3

![Benign Traffic Sample 3](docs/screenshots/benign-detection-3.png)

## Limitations and Responsible Use

- Designed as a network-flow analysis and investigation aid, not a replacement for a complete SOC.
- CIC-IDS2017 evaluation does not guarantee real-world generalization.
- Anomaly detection does not independently establish malicious intent.
- Risk scores are heuristic and are not calibrated probabilities.
- MITRE ATT&CK mappings are candidate associations requiring further evidence.
- The system does not automatically block traffic or take defensive actions.
- SHAP explanations describe model behavior, not causal relationships.
- The Isolation Forest threshold is provisional and requires independent validation before production use.

## Future Improvements

- Independent validation on additional network intrusion datasets.
- Better detection of rare attack classes, especially XSS and Bot.
- Validation-based anomaly threshold calibration.
- Per-record SHAP explanations through the API.
- Persistent investigation history and analyst feedback.
- Authentication, authorization, and audit logging.
- Production deployment and monitoring.
- Improved upload security and operational observability.

## Author

**Aayushi**

GitHub: [Aayushi2152](https://github.com/Aayushi2152)

---

_ThreatLens AI — Turning network traffic into explainable security intelligence._
