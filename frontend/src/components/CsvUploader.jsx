import { useRef, useState } from "react";
import {
  AlertTriangle,
  CheckCircle2,
  Download,
  FileSpreadsheet,
  UploadCloud,
  XCircle,
} from "lucide-react";
import { api, formatInr } from "../api/client";
import { RiskRing, SectionError, formatFullInr } from "./UiPrimitives";

function formatBytes(bytes) {
  if (!bytes) return "0 B";
  if (bytes < 1024) return `${bytes} B`;
  if (bytes < 1024 * 1024) return `${(bytes / 1024).toFixed(1)} KB`;
  return `${(bytes / (1024 * 1024)).toFixed(2)} MB`;
}

export default function CsvUploader({ onUploadSuccess, addToast }) {
  const inputRef = useRef(null);
  const [file, setFile] = useState(null);
  const [dragOver, setDragOver] = useState(false);
  const [uploading, setUploading] = useState(false);
  const [error, setError] = useState("");
  const [uploadResult, setUploadResult] = useState(null);

  function selectFile(candidate) {
    if (!candidate) return;
    const isCsv =
      candidate.name.toLowerCase().endsWith(".csv") ||
      candidate.type === "text/csv" ||
      candidate.type === "application/vnd.ms-excel";

    if (!isCsv) {
      setFile(null);
      const msg = `Unsupported file "${candidate.name}". Please select a .csv file.`;
      setError(msg);
      addToast(msg, "rose");
      return;
    }
    setError("");
    setFile(candidate);
  }

  async function handleUpload(e) {
    e.preventDefault();
    if (!file) return;
    setUploading(true);
    setError("");
    try {
      const res = await api.uploadCsv(file);
      setUploadResult(res);
      addToast(
        `Uploaded ${res.inserted_rows} rows (${res.flagged_alerts_created} flagged alerts).`,
        "mint"
      );
      if (onUploadSuccess) onUploadSuccess();
    } catch (err) {
      setError(err.message);
      addToast(`Upload rejected: ${err.message}`, "rose");
    } finally {
      setUploading(false);
    }
  }

  function downloadSampleCsv() {
    const csv = [
      "transaction_id,transaction_timestamp,sender_id,receiver_id,amount,transaction_type,payment_status,device_type,merchant_category,is_new_device,is_new_receiver,transaction_velocity",
      "TXN_TPL_001,2026-12-08 11:20:00,USR_0012,MER_0045,850.00,P2M,SUCCESS,Android,Groceries,0,0,1",
      "TXN_TPL_002,2026-12-08 02:14:00,USR_0012,EXT_9921,34500.00,P2P,SUCCESS,Web,Peer Transfer,1,1,4",
      "TXN_TPL_003,2026-12-08 14:05:00,USR_0088,MER_0012,1250.00,P2M,FAILED,iOS,Food & Dining,0,0,0",
      "TXN_TPL_004,2026-12-08 18:45:00,USR_0104,MER_0031,420.00,P2M,PENDING,Android,Utilities & Bills,0,0,1",
    ].join("\n");
    const blob = new Blob([csv], { type: "text/csv;charset=utf-8;" });
    const url = URL.createObjectURL(blob);
    const a = document.createElement("a");
    a.href = url;
    a.download = "paysense_sample_upi.csv";
    a.click();
    URL.revokeObjectURL(url);
    addToast("Downloaded sample CSV template.", "mint");
  }

  const qr = uploadResult?.quality_report;
  const cs = uploadResult?.counting_summary;

  // Build severity-coded quality issues list
  const issues = [];
  if (qr) {
    (qr.pii_violations || []).forEach((msg) =>
      issues.push({ severity: "rose", label: "PII guardrail", detail: msg })
    );
    if ((qr.missing_required_columns || []).length > 0) {
      issues.push({
        severity: "rose",
        label: "Missing columns",
        detail: qr.missing_required_columns.join(", "),
      });
    }
    if (qr.invalid_rows > 0) {
      issues.push({
        severity: "amber",
        label: "Invalid rows filtered",
        detail: `${qr.invalid_rows} row(s) had invalid amounts, timestamps, statuses, or types.`,
      });
    }
    if (qr.duplicate_transaction_ids > 0) {
      issues.push({
        severity: "amber",
        label: "Duplicates removed",
        detail: `${qr.duplicate_transaction_ids} duplicate transaction_id row(s) detected.`,
      });
    }
    (qr.warnings || []).forEach((w) => {
      issues.push({ severity: "amber", label: "Quality warning", detail: w });
    });
    if (issues.length === 0) {
      issues.push({
        severity: "mint",
        label: "All checks passed",
        detail: "Zero PII violations, zero missing required columns, and clean schema normalization.",
      });
    }
  }

  return (
    <div className="tab-panel">
      <div className="card">
        <div className="card-header">
          <div>
            <h3 className="section-title">Batch CSV Upload & Data Quality Audit</h3>
            <div style={{ fontSize: 12.5, color: "var(--text-2)" }}>
              Analyzes uploaded CSV batches. Never accesses live PhonePe/Google Pay/bank accounts.
            </div>
          </div>

          <button type="button" className="btn btn-sm btn-secondary" onClick={downloadSampleCsv}>
            <Download size={14} /> Download sample CSV
          </button>
        </div>

        {error && (
          <div style={{ marginBottom: 14 }}>
            <SectionError title="Upload validation error" message={error} />
          </div>
        )}

        <form onSubmit={handleUpload}>
          <div
            className={`dropzone ${dragOver ? "dragover" : ""}`}
            onClick={() => inputRef.current?.click()}
            onDragOver={(e) => {
              e.preventDefault();
              setDragOver(true);
            }}
            onDragLeave={() => setDragOver(false)}
            onDrop={(e) => {
              e.preventDefault();
              setDragOver(false);
              selectFile(e.dataTransfer.files?.[0]);
            }}
            role="button"
            tabIndex={0}
            aria-label="Drop CSV file here or click to browse"
            onKeyDown={(e) => {
              if (e.key === "Enter" || e.key === " ") {
                e.preventDefault();
                inputRef.current?.click();
              }
            }}
          >
            <input
              ref={inputRef}
              type="file"
              accept=".csv,text/csv"
              style={{ display: "none" }}
              onChange={(e) => selectFile(e.target.files?.[0])}
            />
            <UploadCloud size={30} color={dragOver ? "#2EE6A8" : "#38BDF8"} />
            <div style={{ fontWeight: 600, marginTop: 10 }}>
              {file ? "Selected file ready for validation" : "Drag and drop a .csv file, or click to browse"}
            </div>
            <div style={{ fontSize: 12.5, color: "var(--text-2)", marginTop: 4 }}>
              Accepts anonymized UPI CSVs (PaySense, Indian Banking, or PaySim schema). PII
              guardrails block raw PINs, OTPs, and personal UPI handles.
            </div>

            {file && (
              <div
                className="chip chip-mint mono"
                style={{ marginTop: 14 }}
                onClick={(e) => e.stopPropagation()}
              >
                <FileSpreadsheet size={14} /> {file.name} ({formatBytes(file.size)})
              </div>
            )}
          </div>

          <div style={{ marginTop: 16, display: "flex", alignItems: "center", gap: 10 }}>
            <button type="submit" className="btn btn-primary" disabled={!file || uploading}>
              <UploadCloud size={15} />
              {uploading ? "Validating, storing & scoring..." : "Upload & Run Quality Audit"}
            </button>
            {file && !uploading && (
              <button
                type="button"
                className="btn btn-ghost"
                onClick={() => {
                  setFile(null);
                  setError("");
                }}
              >
                Clear file
              </button>
            )}
          </div>
        </form>
      </div>

      {uploadResult && qr && cs && (
        <div className="grid-2">
          <div className="card">
            <div className="card-header">
              <h3 className="section-title">Data Quality Scorecard</h3>
              <span className={`badge ${qr.passed ? "badge-mint" : "badge-rose"}`}>
                {qr.passed ? "Passed" : "Failed"}
              </span>
            </div>

            <div style={{ display: "flex", alignItems: "center", gap: 20, flexWrap: "wrap" }}>
              <RiskRing
                score={qr.quality_score}
                label="Quality"
                invertSemantic
              />

              <div className="kpi-grid" style={{ flex: 1, minWidth: 220 }}>
                <div className="card-raised">
                  <div className="caption">Inserted</div>
                  <div className="mono tabular" style={{ fontSize: 22, fontWeight: 700, color: "var(--mint)" }}>
                    {uploadResult.inserted_rows}
                  </div>
                </div>
                <div className="card-raised">
                  <div className="caption">Skipped Dups</div>
                  <div className="mono tabular" style={{ fontSize: 22, fontWeight: 700 }}>
                    {uploadResult.skipped_duplicates}
                  </div>
                </div>
                <div className="card-raised">
                  <div className="caption">Flagged Alerts</div>
                  <div className="mono tabular" style={{ fontSize: 22, fontWeight: 700, color: "var(--rose)" }}>
                    {uploadResult.flagged_alerts_created}
                  </div>
                </div>
              </div>
            </div>

            <div style={{ marginTop: 16, display: "flex", flexDirection: "column", gap: 8 }}>
              <div className="caption">Validation & PII Audit Log</div>
              {issues.map((item, idx) => (
                <div
                  key={idx}
                  style={{
                    display: "flex",
                    alignItems: "flex-start",
                    gap: 10,
                    padding: "10px 12px",
                    borderRadius: 10,
                    background: `var(--${item.severity}-dim)`,
                    border: `1px solid rgba(148,163,184,0.18)`,
                    fontSize: 12.5,
                  }}
                >
                  {item.severity === "rose" ? (
                    <XCircle size={16} color="#FF5470" style={{ flexShrink: 0, marginTop: 1 }} />
                  ) : item.severity === "amber" ? (
                    <AlertTriangle size={16} color="#FFB224" style={{ flexShrink: 0, marginTop: 1 }} />
                  ) : (
                    <CheckCircle2 size={16} color="#2EE6A8" style={{ flexShrink: 0, marginTop: 1 }} />
                  )}
                  <div>
                    <strong>{item.label}:</strong>{" "}
                    <span style={{ color: "var(--text-2)" }}>{item.detail}</span>
                  </div>
                </div>
              ))}
            </div>
          </div>

          <div className="card">
            <div className="card-header">
              <h3 className="section-title">Uploaded Batch Counting Summary</h3>
              <span className={`badge ${cs.reconciled ? "badge-mint" : "badge-amber"}`}>
                {cs.reconciled ? "Reconciled" : "Mismatch"}
              </span>
            </div>

            <div className="kpi-grid">
              <div className="card-raised">
                <div className="caption">Valid Rows</div>
                <div className="mono tabular" style={{ fontSize: 22, fontWeight: 700 }}>
                  {cs.total_transactions.toLocaleString("en-IN")}
                </div>
              </div>
              <div className="card-raised">
                <div className="caption">Settled Value</div>
                <div
                  className="mono tabular"
                  style={{ fontSize: 22, fontWeight: 700, color: "var(--mint)" }}
                  title={formatFullInr(cs.total_settled_amount)}
                >
                  {formatInr(cs.total_settled_amount)}
                </div>
              </div>
              <div className="card-raised">
                <div className="caption">Success Rate</div>
                <div className="mono tabular" style={{ fontSize: 22, fontWeight: 700 }}>
                  {Number(cs.success_rate_pct || 0).toFixed(1)}%
                </div>
              </div>
              <div className="card-raised">
                <div className="caption">P2P / P2M</div>
                <div className="mono tabular" style={{ fontSize: 18, fontWeight: 700 }}>
                  {cs.p2p_count} / {cs.p2m_count}
                </div>
              </div>
            </div>

            <div
              className="mono"
              style={{
                marginTop: 16,
                padding: 12,
                borderRadius: 10,
                background: "var(--surface-2)",
                fontSize: 12,
                color: "var(--text-2)",
              }}
            >
              SUCCESS: {cs.successful_payments} · FAILED: {cs.failed_payments} · PENDING:{" "}
              {cs.pending_payments} · REVERSED: {cs.reversed_payments}
            </div>
          </div>
        </div>
      )}
    </div>
  );
}
