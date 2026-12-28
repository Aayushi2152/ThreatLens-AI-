
"use client";

import { useMemo, useState } from "react";
import {
  Activity,
  AlertTriangle,
  BrainCircuit,
  CheckCircle2,
  Database,
  ExternalLink,
  FileUp,
  LayoutDashboard,
  Loader2,
  Network,
  Shield,
  ShieldAlert,
  ShieldCheck,
  Upload,
  Eye,
} from "lucide-react";

type Detection = Record<string, unknown>;

type ApiResponse = {
  status?: string;
  message?: string;
  summary?: Record<string, unknown>;
  results?: Detection[];
  detail?: string | Record<string, unknown>;
};

const API_URL =
  process.env.NEXT_PUBLIC_API_URL || "http://127.0.0.1:8000";

function field(row: Detection, ...names: string[]): unknown {
  for (const name of names) {
    if (row[name] !== undefined && row[name] !== null) {
      return row[name];
    }
  }
  return undefined;
}

function textValue(value: unknown, fallback = "—"): string {
  if (value === undefined || value === null || value === "") {
    return fallback;
  }
  return String(value);
}

function numberValue(value: unknown): number {
  const number = Number(value);
  return Number.isFinite(number) ? number : 0;
}

function formatNumber(value: number): string {
  return new Intl.NumberFormat("en-IN").format(value);
}

function severityClass(value: string): string {
  const normalized = value.toUpperCase();
  if (normalized === "CRITICAL") return "CRITICAL";
  if (normalized === "HIGH") return "HIGH";
  if (normalized === "MEDIUM") return "MEDIUM";
  return "LOW";
}

function getMitreObject(row: Detection): Detection {
  const value = field(
    row,
    "MITRE_ATT&CK",
    "MITRE_ATTACK",
    "mitre",
  );

  if (
    value &&
    typeof value === "object" &&
    !Array.isArray(value)
  ) {
    return value as Detection;
  }

  return {};
}

function getStringArray(value: unknown): string[] {
  if (!Array.isArray(value)) return [];

  return value.map((item) => String(item));
}

function getMitreStatus(mitre: Detection): string {
  return textValue(
    field(mitre, "Mapping_Status", "mapping_status"),
    "NOT_APPLICABLE",
  );
}

function getMitreTechniques(mitre: Detection): string[] {
  return getStringArray(
    field(mitre, "Technique_IDs", "technique_ids"),
  );
}

export default function Home() {
  const [file, setFile] = useState<File | null>(null);
  const [data, setData] = useState<ApiResponse | null>(null);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState("");
  const [success, setSuccess] = useState("");
  const [selectedRecordIndex, setSelectedRecordIndex] =
    useState<number | null>(null);

  const results = useMemo(
    () => (Array.isArray(data?.results) ? data.results : []),
    [data],
  );

  const selectedRecord =
    selectedRecordIndex !== null
      ? results[selectedRecordIndex]
      : undefined;

  const selectedMitre = selectedRecord
    ? getMitreObject(selectedRecord)
    : null;

  const metrics = useMemo(() => {
    let attacks = 0;
    let anomalies = 0;
    let critical = 0;

    const classes: Record<string, number> = {};
    const severities: Record<string, number> = {};

    for (const row of results) {
      const predicted = textValue(
        field(row, "Predicted_Class", "predicted_class"),
        "UNKNOWN",
      );

      const severity = textValue(
        field(row, "Severity", "severity", "Risk_Severity"),
        "LOW",
      ).toUpperCase();

      const anomalous = field(
        row,
        "Is_Anomalous",
        "is_anomalous",
      );

      if (predicted !== "BENIGN") attacks++;

      if (
        anomalous === true ||
        anomalous === 1 ||
        anomalous === "true"
      ) {
        anomalies++;
      }

      if (severity === "CRITICAL") critical++;

      classes[predicted] = (classes[predicted] || 0) + 1;
      severities[severity] = (severities[severity] || 0) + 1;
    }

    return { attacks, anomalies, critical, classes, severities };
  }, [results]);

  const total = results.length;

  const attackPercentage =
    total > 0 ? (metrics.attacks / total) * 100 : 0;

  const sortedClasses = Object.entries(metrics.classes)
    .sort((a, b) => b[1] - a[1])
    .slice(0, 6);

  async function handleUpload() {
    if (!file) {
      setError("Please select a CSV file first.");
      return;
    }

    if (!file.name.toLowerCase().endsWith(".csv")) {
      setError("Only CSV files are supported.");
      return;
    }

    if (file.size > 25 * 1024 * 1024) {
      setError("File exceeds the 25 MB upload limit.");
      return;
    }

    setLoading(true);
    setError("");
    setSuccess("");
    setData(null);
    setSelectedRecordIndex(null);

    try {
      const formData = new FormData();
      formData.append("file", file);

      const response = await fetch(`${API_URL}/predict`, {
        method: "POST",
        body: formData,
      });

      const responseData = (await response.json()) as ApiResponse;

      if (!response.ok) {
        const detail =
          typeof responseData.detail === "string"
            ? responseData.detail
            : JSON.stringify(responseData.detail ?? responseData);

        throw new Error(detail || `API error: ${response.status}`);
      }

      setData(responseData);

      if (
        Array.isArray(responseData.results) &&
        responseData.results.length > 0
      ) {
        setSelectedRecordIndex(0);
      }

      setSuccess("Analysis completed successfully.");
    } catch (err) {
      setError(
        err instanceof Error
          ? err.message
          : "Unable to connect to the ThreatLens AI backend.",
      );
    } finally {
      setLoading(false);
    }
  }

  return (
    <div className="dashboard">
      <aside className="sidebar">
        <div className="brand">
          <div className="brand-icon">
            <Shield size={22} />
          </div>
          <div>
            <div className="brand-name">ThreatLens AI</div>
            <div className="brand-subtitle">THREAT INTELLIGENCE</div>
          </div>
        </div>

        <div className="nav-label">WORKSPACE</div>

        <div className="nav-item active">
          <LayoutDashboard size={17} />
          <span>Overview</span>
        </div>

        <div className="nav-item">
          <Network size={17} />
          <span>Network Detection</span>
        </div>

        <div className="nav-item">
          <ShieldAlert size={17} />
          <span>Investigations</span>
        </div>

        <div className="nav-item">
          <BrainCircuit size={17} />
          <span>AI Analytics</span>
        </div>

        <div className="nav-item">
          <Database size={17} />
          <span>Data Sources</span>
        </div>

        <div className="sidebar-bottom">
          <div className="nav-item">
            <Activity size={17} />
            <span>System Status</span>
          </div>
          <div className="muted" style={{ padding: "12px", fontSize: 10 }}>
            THREATLENS AI · v1.0
          </div>
        </div>
      </aside>

      <main className="main-content">
        <header className="topbar">
          <div>
            <div className="eyebrow">SECURITY OPERATIONS CENTER</div>
            <h1 className="page-title">Threat Intelligence Overview</h1>
            <p className="muted">
              AI-powered network intrusion detection and investigation.
            </p>
          </div>

          <div className="status-pill">
            <span className="status-dot" />
            Batch analysis dashboard
          </div>
        </header>

        <section>
          <h2 className="section-heading">Detection Overview</h2>
          <p className="section-description">
            Metrics below update after you submit a CSV for analysis.
          </p>

          <div className="metrics-grid">
            <MetricCard
              icon={<Database size={18} />}
              label="Records Analyzed"
              value={formatNumber(total)}
              note="Current uploaded dataset"
            />

            <MetricCard
              icon={<ShieldAlert size={18} />}
              label="Predicted Attacks"
              value={formatNumber(metrics.attacks)}
              note={`${attackPercentage.toFixed(2)}% of analyzed records`}
              color="#fb7185"
            />

            <MetricCard
              icon={<Activity size={18} />}
              label="Anomalies Detected"
              value={formatNumber(metrics.anomalies)}
              note="Isolation Forest findings"
              color="#fbbf24"
            />

            <MetricCard
              icon={<AlertTriangle size={18} />}
              label="Critical Priority"
              value={formatNumber(metrics.critical)}
              note="Heuristic risk severity"
              color="#fb7185"
            />
          </div>
        </section>

        <section className="panel">
          <h2 className="section-heading">Network Traffic Analysis</h2>
          <p className="section-description">
            Upload a CIC-IDS2017-compatible CSV containing the 78 required
            network flow features.
          </p>

          <div className="upload-panel">
            <div className="upload-icon">
              <FileUp size={24} />
            </div>

            <h3 style={{ fontSize: 15, margin: "0 0 8px" }}>
              Upload network traffic dataset
            </h3>

            <p className="muted" style={{ marginBottom: 17 }}>
              CSV format · Maximum 25 MB · Maximum 10,000 records
            </p>

            <input
              type="file"
              accept=".csv,text/csv"
              onChange={(event) => {
                setFile(event.target.files?.[0] ?? null);
                setError("");
                setSuccess("");
              }}
              style={{
                display: "block",
                margin: "0 auto",
                maxWidth: "100%",
                color: "#aabbd0",
                fontSize: 11,
              }}
            />

            {file && (
              <div className="file-name">
                {file.name} · {(file.size / 1024 / 1024).toFixed(2)} MB
              </div>
            )}

            <button
              className="primary-button"
              style={{ marginTop: 12 }}
              onClick={handleUpload}
              disabled={loading || !file}
            >
              {loading ? (
                <>
                  <Loader2
                    size={14}
                    style={{
                      display: "inline",
                      marginRight: 7,
                      verticalAlign: "middle",
                    }}
                  />
                  Analyzing traffic...
                </>
              ) : (
                <>
                  <Upload
                    size={14}
                    style={{
                      display: "inline",
                      marginRight: 7,
                      verticalAlign: "middle",
                    }}
                  />
                  Analyze Network Traffic
                </>
              )}
            </button>

            {error && <div className="error-message">{error}</div>}

            {success && (
              <div className="success-message">
                <CheckCircle2
                  size={14}
                  style={{
                    display: "inline",
                    marginRight: 6,
                    verticalAlign: "middle",
                  }}
                />
                {success}
              </div>
            )}
          </div>
        </section>

        <div className="content-grid">
          <section className="panel">
            <h2 className="section-heading">
              Predicted Attack Distribution
            </h2>
            <p className="section-description">
              Classification results from the current upload.
            </p>

            {sortedClasses.length === 0 ? (
              <div className="empty-state">
                Upload a dataset to view attack class distribution.
              </div>
            ) : (
              sortedClasses.map(([name, count]) => (
                <div className="bar-row" key={name}>
                  <span style={{ overflow: "hidden", textOverflow: "ellipsis" }}>
                    {name}
                  </span>
                  <div className="bar-track">
                    <div
                      className="bar-fill"
                      style={{
                        width: `${(count / total) * 100}%`,
                      }}
                    />
                  </div>
                  <span style={{ textAlign: "right" }}>
                    {formatNumber(count)}
                  </span>
                </div>
              ))
            )}
          </section>

          <section className="panel">
            <h2 className="section-heading">
              Risk Severity Distribution
            </h2>
            <p className="section-description">
              Heuristic investigation-priority scores.
            </p>

            {total === 0 ? (
              <div className="empty-state">
                Risk distribution will appear after analysis.
              </div>
            ) : (
              ["CRITICAL", "HIGH", "MEDIUM", "LOW"].map((severity) => {
                const count = metrics.severities[severity] || 0;
                const percentage = (count / total) * 100;

                return (
                  <div key={severity} style={{ margin: "17px 0" }}>
                    <div
                      style={{
                        display: "flex",
                        justifyContent: "space-between",
                        marginBottom: 8,
                        fontSize: 11,
                      }}
                    >
                      <span className={`severity ${severity}`}>
                        {severity}
                      </span>
                      <span className="muted">
                        {formatNumber(count)} · {percentage.toFixed(1)}%
                      </span>
                    </div>

                    <div className="bar-track" style={{ height: 8 }}>
                      <div
                        className="bar-fill"
                        style={{
                          width: `${percentage}%`,
                          background:
                            severity === "CRITICAL"
                              ? "#fb7185"
                              : severity === "HIGH"
                                ? "#fb923c"
                                : severity === "MEDIUM"
                                  ? "#facc15"
                                  : "#34d399",
                        }}
                      />
                    </div>
                  </div>
                );
              })
            )}
          </section>
        </div>

        <section className="panel" style={{ marginTop: 18 }}>
          <h2 className="section-heading">
            Threat Investigation Records
          </h2>
          <p className="section-description">
            Select a record to inspect its MITRE ATT&CK candidate mappings.
          </p>

          {results.length === 0 ? (
            <div className="empty-state">
              <ShieldCheck
                size={28}
                style={{ margin: "0 auto 12px", color: "#38bdf8" }}
              />
              No analysis records yet. Upload a CSV to begin investigation.
            </div>
          ) : (
            <div className="table-wrap">
              <table>
                <thead>
                  <tr>
                    <th>Record ID</th>
                    <th>Predicted Class</th>
                    <th>Confidence</th>
                    <th>Anomaly</th>
                    <th>Risk Score</th>
                    <th>Severity</th>
                    <th>MITRE Status</th>
                    <th>Techniques</th>
                    <th>Details</th>
                  </tr>
                </thead>

                <tbody>
                  {results.slice(0, 100).map((row, index) => {
                    const predicted = textValue(
                      field(row, "Predicted_Class", "predicted_class"),
                      "UNKNOWN",
                    );

                    const severity = textValue(
                      field(row, "Severity", "severity", "Risk_Severity"),
                      "LOW",
                    ).toUpperCase();

                    const confidence = numberValue(
                      field(row, "Model_Confidence", "model_confidence"),
                    );

                    const anomaly = field(
                      row,
                      "Is_Anomalous",
                      "is_anomalous",
                    );

                    const risk = numberValue(
                      field(row, "Risk_Score", "risk_score"),
                    );

                    const mitre = getMitreObject(row);
                    const mitreStatus = getMitreStatus(mitre);
                    const techniques = getMitreTechniques(mitre);

                    return (
                      <tr
                        key={index}
                        style={{
                          background:
                            selectedRecordIndex === index
                              ? "rgba(56, 189, 248, 0.07)"
                              : undefined,
                        }}
                      >
                        <td>
                          {textValue(
                            field(row, "Record_ID", "record_id"),
                            String(index + 1),
                          )}
                        </td>
                        <td>{predicted}</td>
                        <td>{(confidence * 100).toFixed(2)}%</td>
                        <td>
                          {anomaly === true ||
                          anomaly === 1 ||
                          anomaly === "true"
                            ? "Yes"
                            : "No"}
                        </td>
                        <td>{risk.toFixed(0)}/100</td>
                        <td>
                          <span
                            className={`severity ${severityClass(severity)}`}
                          >
                            {severity}
                          </span>
                        </td>
                        <td>
                          <span
                            className="muted"
                            style={{ fontSize: 10 }}
                          >
                            {mitreStatus}
                          </span>
                        </td>
                        <td>
                          {techniques.length > 0
                            ? techniques.join(", ")
                            : "—"}
                        </td>
                        <td>
                          <button
                            type="button"
                            className="secondary-button"
                            onClick={() => setSelectedRecordIndex(index)}
                            style={{
                              display: "inline-flex",
                              alignItems: "center",
                              gap: 5,
                              whiteSpace: "nowrap",
                            }}
                          >
                            <Eye size={13} />
                            View details
                          </button>
                        </td>
                      </tr>
                    );
                  })}
                </tbody>
              </table>

              {results.length > 100 && (
                <p className="muted" style={{ marginTop: 14 }}>
                  Showing the first 100 of {formatNumber(results.length)} records.
                </p>
              )}
            </div>
          )}
        </section>

        {selectedRecord && selectedMitre && (
          <section className="panel" style={{ marginTop: 18 }}>
            <div
              style={{
                display: "flex",
                justifyContent: "space-between",
                alignItems: "flex-start",
                flexWrap: "wrap",
                gap: 12,
              }}
            >
              <div>
                <div className="eyebrow">RECORD INVESTIGATION</div>
                <h2 className="section-heading" style={{ marginTop: 6 }}>
                  Record #{textValue(
                    field(selectedRecord, "Record_ID", "record_id"),
                    String((selectedRecordIndex ?? 0) + 1),
                  )}
                </h2>
                <p className="section-description">
                  {textValue(
                    field(selectedRecord, "Predicted_Class", "predicted_class"),
                    "UNKNOWN",
                  )}{" "}
                  · MITRE ATT&CK candidate analysis
                </p>
              </div>

              <span className="status-pill">
                {getMitreStatus(selectedMitre)}
              </span>
            </div>

            <div
              className="content-grid"
              style={{ marginTop: 18 }}
            >
              <div>
                <div className="eyebrow">MAPPING SUMMARY</div>
                <div style={{ marginTop: 12, lineHeight: 2 }}>
                  <DetailRow
                    label="Mapping status"
                    value={getMitreStatus(selectedMitre)}
                  />
                  <DetailRow
                    label="Candidate count"
                    value={textValue(
                      field(selectedMitre, "Candidate_Count"),
                      String(
                        getMitreTechniques(selectedMitre).length,
                      ),
                    )}
                  />
                  <DetailRow
                    label="Predicted class"
                    value={textValue(
                      field(
                        selectedRecord,
                        "Predicted_Class",
                        "predicted_class",
                      ),
                      "UNKNOWN",
                    )}
                  />
                  <DetailRow
                    label="Risk score"
                    value={`${numberValue(
                      field(selectedRecord, "Risk_Score", "risk_score"),
                    ).toFixed(0)}/100`}
                  />
                  <DetailRow
                    label="Severity"
                    value={textValue(
                      field(selectedRecord, "Severity", "severity"),
                      "LOW",
                    )}
                  />
                </div>
              </div>

              <div>
                <div className="eyebrow">ANALYST INTERPRETATION</div>
                <p
                  className="muted"
                  style={{ marginTop: 12, lineHeight: 1.9 }}
                >
                  These mappings are generated from the predicted traffic
                  classification. They are candidate investigation
                  hypotheses and do not establish confirmed attacker
                  behavior or attribution.
                </p>
              </div>
            </div>

            <div className="eyebrow" style={{ marginTop: 25 }}>
              MITRE ATT&CK TECHNIQUES
            </div>

            {getMitreTechniques(selectedMitre).length === 0 ? (
              <div className="empty-state" style={{ marginTop: 12 }}>
                No technique mapping is currently available for this
                classification. Additional evidence or analyst review
                may be required.
              </div>
            ) : (
              <div
                style={{
                  display: "grid",
                  gridTemplateColumns: "repeat(auto-fit, minmax(240px, 1fr))",
                  gap: 12,
                  marginTop: 14,
                }}
              >
                {getMitreTechniques(selectedMitre).map((techniqueId, index) => {
                  const names = getStringArray(
                    field(selectedMitre, "Technique_Names"),
                  );
                  const tactics = getStringArray(
                    field(selectedMitre, "Tactics"),
                  );
                  const confidences = getStringArray(
                    field(selectedMitre, "Mapping_Confidence"),
                  );
                  const reasons = getStringArray(
                    field(selectedMitre, "Mapping_Reason"),
                  );
                  const evidence = getStringArray(
                    field(
                      selectedMitre,
                      "Additional_Evidence_Required",
                    ),
                  );
                  const urls = getStringArray(
                    field(selectedMitre, "Technique_URLs"),
                  );

                  const url =
                    urls[index] ||
                    `https://attack.mitre.org/techniques/${encodeURIComponent(techniqueId)}/`;

                  return (
                    <div
                      key={`${techniqueId}-${index}`}
                      style={{
                        border: "1px solid #253247",
                        borderRadius: 10,
                        padding: 15,
                        background: "rgba(15, 23, 42, 0.45)",
                      }}
                    >
                      <div
                        style={{
                          display: "flex",
                          justifyContent: "space-between",
                          alignItems: "center",
                          gap: 8,
                        }}
                      >
                        <span
                          style={{
                            fontSize: 12,
                            fontWeight: 800,
                            color: "#38bdf8",
                          }}
                        >
                          {techniqueId}
                        </span>

                        <a
                          href={url}
                          target="_blank"
                          rel="noopener noreferrer"
                          aria-label={`Open ${techniqueId} in MITRE ATT&CK`}
                          style={{
                            color: "#38bdf8",
                            display: "inline-flex",
                            alignItems: "center",
                            gap: 5,
                            fontSize: 10,
                            textDecoration: "none",
                          }}
                        >
                          MITRE <ExternalLink size={12} />
                        </a>
                      </div>

                      <h3
                        style={{
                          fontSize: 14,
                          marginTop: 12,
                          lineHeight: 1.5,
                        }}
                      >
                        {textValue(names[index], "Technique name unavailable")}
                      </h3>

                      <div style={{ marginTop: 13, lineHeight: 1.9 }}>
                        <DetailRow
                          label="Tactic"
                          value={textValue(tactics[index])}
                        />
                        <DetailRow
                          label="Mapping confidence"
                          value={textValue(confidences[index])}
                        />
                      </div>

                      <div style={{ marginTop: 14 }}>
                        <div className="eyebrow">MAPPING REASON</div>
                        <p
                          className="muted"
                          style={{ marginTop: 7, lineHeight: 1.8 }}
                        >
                          {textValue(
                            reasons[index],
                            "No mapping explanation provided.",
                          )}
                        </p>
                      </div>

                      <div style={{ marginTop: 14 }}>
                        <div className="eyebrow">
                          ADDITIONAL EVIDENCE REQUIRED
                        </div>
                        <p
                          className="muted"
                          style={{ marginTop: 7, lineHeight: 1.8 }}
                        >
                          {textValue(
                            evidence[index],
                            "No additional evidence details provided.",
                          )}
                        </p>
                      </div>
                    </div>
                  );
                })}
              </div>
            )}

            <p
              className="muted"
              style={{
                fontSize: 10,
                lineHeight: 1.8,
                marginTop: 18,
              }}
            >
              MITRE ATT&CK mappings are candidate hypotheses based on
              available detection context. Validate the required evidence
              before treating a technique as observed behavior.
            </p>
          </section>
        )}

        <div className="content-grid" style={{ marginTop: 18 }}>
          <section className="panel">
            <div style={{ display: "flex", gap: 10, alignItems: "center" }}>
              <BrainCircuit size={20} color="#38bdf8" />
              <h2 className="section-heading">AI Detection Engine</h2>
            </div>

            <div style={{ marginTop: 20 }}>
              <EngineRow
                name="XGBoost"
                description="15-class supervised intrusion classification"
              />
              <EngineRow
                name="Isolation Forest"
                description="Unsupervised anomaly detection"
              />
              <EngineRow
                name="SHAP"
                description="Model explainability and feature attribution"
              />
            </div>
          </section>

          <section className="panel">
            <div style={{ display: "flex", gap: 10, alignItems: "center" }}>
              <ShieldAlert size={20} color="#fbbf24" />
              <h2 className="section-heading">Threat Intelligence</h2>
            </div>

            <p className="muted" style={{ lineHeight: 1.9, marginTop: 16 }}>
              Candidate MITRE ATT&CK technique mappings are generated from
              detection context. Each mapping includes a technique reference,
              tactic, confidence level, reasoning, and additional evidence
              requirements where available.
            </p>

            <div className="status-pill" style={{ marginTop: 8 }}>
              <CheckCircle2 size={13} color="#34d399" />
              Candidate mapping engine integrated
            </div>
          </section>
        </div>

        <footer className="footer-note">
          <strong>Important interpretation notes:</strong> Model confidence
          does not represent the probability that an attack occurred. Anomaly
          detection does not independently establish malicious activity.
          Risk scores are heuristic prioritization indicators, not calibrated
          probabilities. MITRE mappings are candidates requiring analyst
          validation. This dashboard currently performs batch CSV analysis,
          not live network monitoring.
        </footer>
      </main>
    </div>
  );
}

function DetailRow({
  label,
  value,
}: {
  label: string;
  value: string;
}) {
  return (
    <div
      style={{
        display: "flex",
        justifyContent: "space-between",
        gap: 12,
        fontSize: 11,
        borderBottom: "1px solid rgba(71, 85, 105, 0.25)",
        padding: "5px 0",
      }}
    >
      <span className="muted">{label}</span>
      <span style={{ textAlign: "right", overflowWrap: "anywhere" }}>
        {value}
      </span>
    </div>
  );
}

function MetricCard({
  icon,
  label,
  value,
  note,
  color = "#38bdf8",
}: {
  icon: React.ReactNode;
  label: string;
  value: string;
  note: string;
  color?: string;
}) {
  return (
    <div className="metric-card">
      <div className="metric-top">
        <span>{label}</span>
        <span style={{ color }}>{icon}</span>
      </div>
      <div className="metric-value">{value}</div>
      <div className="metric-note">{note}</div>
    </div>
  );
}

function EngineRow({
  name,
  description,
}: {
  name: string;
  description: string;
}) {
  return (
    <div
      style={{
        padding: "13px 0",
        borderBottom: "1px solid #253247",
      }}
    >
      <div
        style={{
          display: "flex",
          justifyContent: "space-between",
          gap: 10,
        }}
      >
        <span style={{ fontSize: 12, fontWeight: 700 }}>{name}</span>
        <span style={{ color: "#34d399", fontSize: 10 }}>Integrated</span>
      </div>
      <p className="muted" style={{ margin: "6px 0 0" }}>
        {description}
      </p>
    </div>
  );
}
