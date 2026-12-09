import { useState } from "react";
import { UploadCloud } from "lucide-react";
import { api, formatInr } from "../api/client";

export default function CsvUploader({ onUploadComplete }) {
  const [file, setFile] = useState(null);
  const [uploading, setUploading] = useState(false);
  const [error, setError] = useState("");
  const [uploadResult, setUploadResult] = useState(null);

  async function handleUpload(e) {
    e.preventDefault();
    if (!file) return;
    setUploading(true);
    setError("");
    try {
      const res = await api.uploadCsv(file);
      setUploadResult(res);
      if (onUploadComplete) onUploadComplete();
    } catch (err) {
      setError(err.message);
    } finally {
      setUploading(false);
    }
  }

  function downloadSampleCsv() {
    const csv = [
      "transaction_id,transaction_timestamp,sender_id,receiver_id,amount,transaction_type,payment_status,device_type,merchant_category,is_new_device,is_new_receiver,transaction_velocity",
      "TXN_DEMO_01,2026-12-08 11:20:00,USR_0012,MER_0045,850.00,P2M,SUCCESS,Android,Groceries,0,0,1",
      "TXN_DEMO_02,2026-12-08 02:14:00,USR_0012,EXT_9921,34500.00,P2P,SUCCESS,Web,Peer Transfer,1,1,4",
      "TXN_DEMO_03,2026-12-08 14:05:00,USR_0088,MER_0012,1250.00,P2M,FAILED,iOS,Food & Dining,0,0,0",
    ].join("\n");
    const blob = new Blob([csv], { type: "text/csv;charset=utf-8;" });
    const url = URL.createObjectURL(blob);
    const a = document.createElement("a");
    a.href = url;
    a.download = "paysense_sample_upi.csv";
    a.click();
    URL.revokeObjectURL(url);
  }

  return (
    <div>
      {error && <div className="error-box">{error}</div>}

      <div className="card" style={{ marginBottom: 18 }}>
        <h3 className="section-title">
          <span>Batch UPI CSV Ingestion & Data Quality Checks</span>
          <button className="btn btn-sm btn-secondary" onClick={downloadSampleCsv}>
            Download Sample CSV
          </button>
        </h3>

        <form onSubmit={handleUpload}>
          <div className="dropzone">
            <UploadCloud size={28} color="#38bdf8" />
            <p style={{ margin: "10px 0 14px", color: "var(--muted)", fontSize: "0.9rem" }}>
              Upload anonymized UPI transactions CSV (supports PaySense UPI, Indian Banking, or
              PaySim schemas). PII guardrails reject raw UPI PINs, OTPs, or unmasked UPI handles.
            </p>
            <input
              type="file"
              accept=".csv"
              onChange={(e) => setFile(e.target.files?.[0] || null)}
            />
          </div>

          <button type="submit" className="btn btn-primary" disabled={!file || uploading}>
            {uploading ? "Validating & Scoring Batch..." : "Upload, Validate & Score Transactions"}
          </button>
        </form>
      </div>

      {uploadResult && (
        <div className="grid-2">
          <div className="card">
            <h3 className="section-title">Data Quality Scorecard</h3>
            <div className="kpi-grid">
              <div className="card" style={{ background: "var(--surface-alt)" }}>
                <div className="kpi-label">Quality Score</div>
                <div className="kpi-value" style={{ color: "var(--emerald)" }}>
                  {uploadResult.quality_report.quality_score}/100
                </div>
              </div>
              <div className="card" style={{ background: "var(--surface-alt)" }}>
                <div className="kpi-label">Inserted / Skipped</div>
                <div className="kpi-value">
                  {uploadResult.inserted_rows} / {uploadResult.skipped_duplicates}
                </div>
              </div>
              <div className="card" style={{ background: "var(--surface-alt)" }}>
                <div className="kpi-label">Alerts Generated</div>
                <div className="kpi-value" style={{ color: "var(--rose)" }}>
                  {uploadResult.flagged_alerts_created}
                </div>
              </div>
            </div>
            <p style={{ fontSize: "0.84rem", color: "var(--muted)" }}>
              Valid rows: {uploadResult.quality_report.valid_rows} · Invalid rows:{" "}
              {uploadResult.quality_report.invalid_rows} · Duplicates:{" "}
              {uploadResult.quality_report.duplicate_transaction_ids}
            </p>
          </div>

          <div className="card">
            <h3 className="section-title">Batch Counting Reconciliation</h3>
            <p style={{ fontSize: "0.88rem" }}>
              Total: <strong>{uploadResult.counting_summary.total_transactions}</strong> · Settled:{" "}
              <strong>{formatInr(uploadResult.counting_summary.total_settled_amount)}</strong>
            </p>
            <p style={{ fontSize: "0.84rem", color: "var(--muted)" }}>
              SUCCESS: {uploadResult.counting_summary.successful_payments} · FAILED:{" "}
              {uploadResult.counting_summary.failed_payments} · PENDING:{" "}
              {uploadResult.counting_summary.pending_payments} · REVERSED:{" "}
              {uploadResult.counting_summary.reversed_payments}
            </p>
          </div>
        </div>
      )}
    </div>
  );
}
