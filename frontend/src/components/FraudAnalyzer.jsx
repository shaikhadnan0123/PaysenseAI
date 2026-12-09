import { useState } from "react";
import { AlertTriangle, CheckCircle2, ShieldAlert, ShieldCheck, Sparkles } from "lucide-react";
import { api, formatInr } from "../api/client";
import {
  EmptyState,
  RiskRing,
  SectionError,
  SkeletonBlock,
  formatFraudProb,
  formatFullInr,
  formatPct,
} from "./UiPrimitives";

const CATEGORIES = [
  "Peer Transfer",
  "Groceries",
  "Food & Dining",
  "Utilities & Bills",
  "Travel & Transit",
  "Electronics",
  "E-Commerce",
  "Healthcare",
  "Entertainment",
  "Education",
];

const DEFAULT_FORM = {
  amount: 1250,
  transaction_type: "P2M",
  device_type: "Android",
  merchant_category: "Groceries",
  is_new_device: 0,
  is_new_receiver: 0,
  transactions_last_5min: 1,
  hour_of_day: 14,
  sender_avg_amount: 1400,
};

const HIGH_RISK_EXAMPLE = {
  amount: 28500,
  transaction_type: "P2P",
  device_type: "Web",
  merchant_category: "Peer Transfer",
  is_new_device: 1,
  is_new_receiver: 1,
  transactions_last_5min: 6,
  hour_of_day: 2,
  sender_avg_amount: 1100,
};

function getRiskBadgeClass(level) {
  if (level === "HIGH") return "badge-rose";
  if (level === "MEDIUM") return "badge-amber";
  return "badge-mint";
}

function getReviewBadgeClass(status) {
  if (status === "CONFIRMED_FRAUD") return "badge-rose";
  if (status === "FALSE_POSITIVE") return "badge-mint";
  return "badge-amber";
}

export default function FraudAnalyzer({
  alertsState,
  riskFilter,
  onFilterChange,
  onRefreshAlerts,
  onOptimisticReview,
  addToast,
}) {
  const [form, setForm] = useState(DEFAULT_FORM);
  const [result, setResult] = useState(null);
  const [scoring, setScoring] = useState(false);
  const [scoreError, setScoreError] = useState("");
  const [pendingAlertId, setPendingAlertId] = useState(null);

  async function handlePredict(e) {
    e.preventDefault();
    setScoring(true);
    setScoreError("");
    try {
      const payload = {
        ...form,
        amount: Number(form.amount),
        is_new_device: Number(form.is_new_device),
        is_new_receiver: Number(form.is_new_receiver),
        transactions_last_5min: Number(form.transactions_last_5min),
        hour_of_day: Number(form.hour_of_day),
        sender_avg_amount: Number(form.sender_avg_amount),
      };
      const res = await api.predictFraud(payload);
      setResult(res);
      addToast(`Risk score (model estimate): ${res.risk_score}/100 (${res.risk_level})`, "mint");
      if (res.risk_level !== "LOW") {
        onRefreshAlerts();
      }
    } catch (err) {
      setScoreError(err.message);
      addToast(`Scoring failed: ${err.message}`, "rose");
    } finally {
      setScoring(false);
    }
  }

  async function handleReview(alertId, status) {
    setPendingAlertId(alertId);
    const revert = onOptimisticReview(alertId, status);
    try {
      await api.updateAlertReview(alertId, status);
      addToast(
        status === "CONFIRMED_FRAUD"
          ? "Alert marked as fraud-labelled."
          : "Alert marked as false positive.",
        "mint"
      );
    } catch (err) {
      revert();
      addToast(`Review update failed: ${err.message}`, "rose");
    } finally {
      setPendingAlertId(null);
    }
  }

  const alerts = alertsState.data || [];

  return (
    <div className="tab-panel">
      {/* Scoring Form + Risk Ring Output */}
      <div className="grid-asymmetric">
        <div className="card">
          <div className="card-header">
            <div>
              <h3 className="section-title">Score a Transaction</h3>
              <div style={{ fontSize: 12.5, color: "var(--text-2)" }}>
                Evaluate a synthetic or candidate UPI transaction payload with calibrated scoring
              </div>
            </div>
            <div style={{ display: "flex", gap: 6, flexWrap: "wrap" }}>
              <button
                type="button"
                className="btn btn-sm btn-secondary"
                onClick={() => setForm(HIGH_RISK_EXAMPLE)}
              >
                <AlertTriangle size={13} color="#FFB224" /> Load high-risk example
              </button>
              <button
                type="button"
                className="btn btn-sm btn-ghost"
                onClick={() => setForm(DEFAULT_FORM)}
              >
                Reset
              </button>
            </div>
          </div>

          {scoreError && (
            <div style={{ marginBottom: 14 }}>
              <SectionError title="Scoring error" message={scoreError} />
            </div>
          )}

          <form onSubmit={handlePredict}>
            <div className="form-grid">
              <label className="field">
                Amount (INR)
                <input
                  className="input mono"
                  type="number"
                  min="1"
                  max="500000"
                  required
                  value={form.amount}
                  onChange={(e) => setForm({ ...form, amount: e.target.value })}
                />
              </label>

              <label className="field">
                Sender Avg Amount (INR)
                <input
                  className="input mono"
                  type="number"
                  min="1"
                  required
                  value={form.sender_avg_amount}
                  onChange={(e) => setForm({ ...form, sender_avg_amount: e.target.value })}
                />
              </label>

              <label className="field">
                Transaction Type
                <select
                  className="select"
                  value={form.transaction_type}
                  onChange={(e) => setForm({ ...form, transaction_type: e.target.value })}
                >
                  <option value="P2P">P2P (Peer)</option>
                  <option value="P2M">P2M (Merchant)</option>
                </select>
              </label>

              <label className="field">
                Device Type
                <select
                  className="select"
                  value={form.device_type}
                  onChange={(e) => setForm({ ...form, device_type: e.target.value })}
                >
                  <option value="Android">Android</option>
                  <option value="iOS">iOS</option>
                  <option value="Web">Web</option>
                </select>
              </label>

              <label className="field">
                Merchant Category
                <select
                  className="select"
                  value={form.merchant_category}
                  onChange={(e) => setForm({ ...form, merchant_category: e.target.value })}
                >
                  {CATEGORIES.map((c) => (
                    <option key={c} value={c}>
                      {c}
                    </option>
                  ))}
                </select>
              </label>

              <label className="field">
                Txns in Last 5 Min
                <input
                  className="input mono"
                  type="number"
                  min="0"
                  max="500"
                  value={form.transactions_last_5min}
                  onChange={(e) => setForm({ ...form, transactions_last_5min: e.target.value })}
                />
              </label>

              <label className="field">
                Hour of Day (0–23)
                <input
                  className="input mono"
                  type="number"
                  min="0"
                  max="23"
                  value={form.hour_of_day}
                  onChange={(e) => setForm({ ...form, hour_of_day: e.target.value })}
                />
              </label>

              <label className="field">
                New Device
                <select
                  className="select"
                  value={form.is_new_device}
                  onChange={(e) => setForm({ ...form, is_new_device: e.target.value })}
                >
                  <option value={0}>0 · Known Device</option>
                  <option value={1}>1 · New Device</option>
                </select>
              </label>

              <label className="field">
                New Receiver
                <select
                  className="select"
                  value={form.is_new_receiver}
                  onChange={(e) => setForm({ ...form, is_new_receiver: e.target.value })}
                >
                  <option value={0}>0 · Known Payee</option>
                  <option value={1}>1 · New Payee</option>
                </select>
              </label>
            </div>

            <div style={{ marginTop: 16 }}>
              <button type="submit" className="btn btn-primary" disabled={scoring}>
                <ShieldAlert size={15} />
                {scoring ? "Computing risk estimate..." : "Compute Risk Score"}
              </button>
            </div>
          </form>
        </div>

        {/* Result Panel */}
        <div className="card">
          <div className="card-header">
            <div>
              <h3 className="section-title">Risk Score (Model Estimate)</h3>
              <div style={{ fontSize: 12.5, color: "var(--text-2)" }}>
                Blended calibrated probability and rule-based behavioral indicators
              </div>
            </div>
            {result?.model_name && (
              <span className="badge badge-violet mono">
                <Sparkles size={12} /> {result.model_name}
              </span>
            )}
          </div>

          {!result ? (
            <EmptyState
              icon={ShieldAlert}
              title="Ready to score"
              description="Submit a transaction or load the high-risk example to inspect its 0–100 risk score and indicators."
            />
          ) : (
            <div style={{ display: "flex", flexDirection: "column", gap: 16 }}>
              <div
                style={{
                  display: "flex",
                  alignItems: "center",
                  gap: 20,
                  flexWrap: "wrap",
                }}
              >
                <RiskRing
                  score={result.risk_score}
                  level={result.risk_level}
                  label="Risk Estimate"
                />

                <div style={{ display: "flex", flexDirection: "column", gap: 8, flex: 1, minWidth: 190 }}>
                  <div style={{ display: "flex", alignItems: "center", gap: 8, flexWrap: "wrap" }}>
                    <span className={`badge ${getRiskBadgeClass(result.risk_level)}`}>
                      {result.risk_level} RISK
                    </span>
                    <span className="badge badge-muted mono">{result.recommendation}</span>
                  </div>

                  <div className="card-raised" style={{ padding: 12 }}>
                    <div className="caption">Calibrated Fraud Probability</div>
                    <div className="mono tabular" style={{ fontSize: 22, fontWeight: 700, marginTop: 2 }}>
                      {formatFraudProb(result.fraud_probability)}
                    </div>
                  </div>
                </div>
              </div>

              <div>
                <div className="caption" style={{ marginBottom: 8 }}>
                  Triggered Risk Indicators
                </div>
                <div style={{ display: "flex", flexWrap: "wrap", gap: 6 }}>
                  {(result.risk_indicators || []).map((ind, idx) => (
                    <span key={idx} className="chip" style={{ fontSize: 12 }}>
                      {ind}
                    </span>
                  ))}
                </div>
              </div>

              <div
                style={{
                  padding: 12,
                  borderRadius: 10,
                  background: "var(--surface-2)",
                  border: "1px solid var(--border)",
                  fontSize: 12,
                  color: "var(--text-2)",
                }}
              >
                {result.advisory_note}
              </div>
            </div>
          )}
        </div>
      </div>

      {/* Fraud Alerts Queue */}
      <div className="card">
        <div className="card-header">
          <div>
            <h3 className="section-title">Flagged Transaction Queue (Model Estimate)</h3>
            <div style={{ fontSize: 12.5, color: "var(--text-2)" }}>
              Triage flagged records as fraud-labelled or false positive for audit history
            </div>
          </div>

          <div className="segmented" role="tablist" aria-label="Filter alerts by risk level">
            {[
              { value: "", label: "All" },
              { value: "HIGH", label: "High" },
              { value: "MEDIUM", label: "Medium" },
              { value: "LOW", label: "Low" },
            ].map((opt) => (
              <button
                key={opt.label}
                type="button"
                role="tab"
                aria-selected={riskFilter === opt.value}
                className={`segmented-btn ${riskFilter === opt.value ? "active" : ""}`}
                onClick={() => onFilterChange(opt.value)}
              >
                {opt.label}
              </button>
            ))}
          </div>
        </div>

        {alertsState.loading && alerts.length === 0 ? (
          <SkeletonBlock height={240} />
        ) : alertsState.error ? (
          <SectionError
            title="Unable to load flagged alerts"
            message={alertsState.error}
            onRetry={onRefreshAlerts}
          />
        ) : alerts.length === 0 ? (
          <EmptyState
            icon={ShieldCheck}
            title="No alerts match this filter"
            description="Adjust the risk level filter or score a high-risk transaction above."
          />
        ) : (
          <div className="table-scroll">
            <table className="data-table">
              <thead>
                <tr>
                  <th scope="col">Transaction</th>
                  <th scope="col">Risk Estimate</th>
                  <th scope="col">Amount</th>
                  <th scope="col">Type</th>
                  <th scope="col">Prob</th>
                  <th scope="col">Indicators</th>
                  <th scope="col">Review Status</th>
                  <th scope="col">Actions</th>
                </tr>
              </thead>
              <tbody>
                {alerts.map((alert) => {
                  const indicatorsText = (alert.risk_indicators || []).join(" · ") || "—";
                  const isBusy = pendingAlertId === alert.id;
                  return (
                    <tr key={alert.id}>
                      <td className="mono">{alert.transaction_id}</td>
                      <td>
                        <span className={`badge ${getRiskBadgeClass(alert.risk_level)}`}>
                          {alert.risk_score}/100 · {alert.risk_level}
                        </span>
                      </td>
                      <td className="mono tabular" title={formatFullInr(alert.amount)}>
                        {formatInr(alert.amount)}
                      </td>
                      <td>
                        <span className="badge badge-sky">{alert.transaction_type}</span>
                      </td>
                      <td className="mono tabular">
                        {formatFraudProb(alert.fraud_probability)}
                      </td>
                      <td>
                        <div
                          className="truncate-cell"
                          title={indicatorsText}
                          style={{ color: "var(--text-2)" }}
                        >
                          {indicatorsText}
                        </div>
                      </td>
                      <td>
                        <span className={`badge ${getReviewBadgeClass(alert.review_status)}`}>
                          {alert.review_status === "CONFIRMED_FRAUD"
                            ? "Fraud-labelled"
                            : alert.review_status === "FALSE_POSITIVE"
                            ? "False positive"
                            : "Open review"}
                        </span>
                      </td>
                      <td>
                        <div style={{ display: "flex", gap: 6 }}>
                          <button
                            type="button"
                            className="btn btn-sm btn-secondary"
                            disabled={isBusy || alert.review_status === "CONFIRMED_FRAUD"}
                            onClick={() => handleReview(alert.id, "CONFIRMED_FRAUD")}
                          >
                            Confirm fraud
                          </button>
                          <button
                            type="button"
                            className="btn btn-sm btn-ghost"
                            disabled={isBusy || alert.review_status === "FALSE_POSITIVE"}
                            onClick={() => handleReview(alert.id, "FALSE_POSITIVE")}
                          >
                            <CheckCircle2 size={13} /> False positive
                          </button>
                        </div>
                      </td>
                    </tr>
                  );
                })}
              </tbody>
            </table>
          </div>
        )}
      </div>
    </div>
  );
}
