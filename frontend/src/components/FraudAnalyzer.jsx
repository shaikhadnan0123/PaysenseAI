import { useState } from "react";
import { ShieldAlert, ShieldCheck } from "lucide-react";
import { api, formatInr } from "../api/client";
import PlotlyChart from "./PlotlyChart";

const CATEGORIES = [
  "Peer Transfer",
  "Groceries",
  "Food & Dining",
  "Utilities & Bills",
  "Travel & Transit",
  "Electronics",
  "E-Commerce",
  "Healthcare",
];

export default function FraudAnalyzer({ alerts, onRefresh }) {
  const [form, setForm] = useState({
    amount: 25000,
    transaction_type: "P2P",
    device_type: "Android",
    merchant_category: "Peer Transfer",
    is_new_device: 1,
    is_new_receiver: 1,
    transactions_last_5min: 5,
    hour_of_day: 2,
    sender_avg_amount: 1400,
  });
  const [result, setResult] = useState(null);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState("");
  const [filterLevel, setFilterLevel] = useState("");

  async function handlePredict(e) {
    e.preventDefault();
    setLoading(true);
    setError("");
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
      if (onRefresh) onRefresh();
    } catch (err) {
      setError(err.message);
    } finally {
      setLoading(false);
    }
  }

  async function handleReview(id, status) {
    try {
      await api.updateAlertReview(id, status);
      if (onRefresh) onRefresh();
    } catch (err) {
      setError(err.message);
    }
  }

  const filteredAlerts = (alerts || []).filter(
    (a) => !filterLevel || a.risk_level === filterLevel
  );

  return (
    <div>
      {error && <div className="error-box">{error}</div>}

      <div className="grid-2">
        <div className="card">
          <h3 className="section-title">Real-Time Transaction Risk Scorer (Models A & C)</h3>
          <form onSubmit={handlePredict}>
            <div className="form-grid">
              <label className="field">
                Amount (INR)
                <input
                  type="number"
                  min="1"
                  max="500000"
                  value={form.amount}
                  onChange={(e) => setForm({ ...form, amount: e.target.value })}
                />
              </label>

              <label className="field">
                Sender Avg Amount (INR)
                <input
                  type="number"
                  min="1"
                  value={form.sender_avg_amount}
                  onChange={(e) => setForm({ ...form, sender_avg_amount: e.target.value })}
                />
              </label>

              <label className="field">
                Transaction Type
                <select
                  value={form.transaction_type}
                  onChange={(e) => setForm({ ...form, transaction_type: e.target.value })}
                >
                  <option value="P2P">P2P</option>
                  <option value="P2M">P2M</option>
                </select>
              </label>

              <label className="field">
                Device Type
                <select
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
                  type="number"
                  min="0"
                  max="100"
                  value={form.transactions_last_5min}
                  onChange={(e) => setForm({ ...form, transactions_last_5min: e.target.value })}
                />
              </label>

              <label className="field">
                New Device
                <select
                  value={form.is_new_device}
                  onChange={(e) => setForm({ ...form, is_new_device: e.target.value })}
                >
                  <option value={0}>No (Known)</option>
                  <option value={1}>Yes (New Device)</option>
                </select>
              </label>

              <label className="field">
                New Receiver
                <select
                  value={form.is_new_receiver}
                  onChange={(e) => setForm({ ...form, is_new_receiver: e.target.value })}
                >
                  <option value={0}>No (Known Payee)</option>
                  <option value={1}>Yes (New Payee)</option>
                </select>
              </label>

              <label className="field">
                Hour of Day (0–23)
                <input
                  type="number"
                  min="0"
                  max="23"
                  value={form.hour_of_day}
                  onChange={(e) => setForm({ ...form, hour_of_day: e.target.value })}
                />
              </label>
            </div>

            <div style={{ marginTop: 14, display: "flex", gap: 10 }}>
              <button type="submit" className="btn btn-primary" disabled={loading}>
                <ShieldAlert size={16} />
                {loading ? "Scoring..." : "Evaluate Risk Score"}
              </button>
              <button
                type="button"
                className="btn btn-secondary"
                onClick={() =>
                  setForm({
                    amount: 450,
                    transaction_type: "P2M",
                    device_type: "Android",
                    merchant_category: "Groceries",
                    is_new_device: 0,
                    is_new_receiver: 0,
                    transactions_last_5min: 0,
                    hour_of_day: 14,
                    sender_avg_amount: 600,
                  })
                }
              >
                Load Normal Preset
              </button>
            </div>
          </form>
        </div>

        <div className="card">
          <h3 className="section-title">Risk Scoring Output</h3>
          {!result ? (
            <div style={{ color: "var(--muted)", paddingTop: 24 }}>
              Submit a transaction on the left to inspect its calibrated fraud probability, 0–100
              risk gauge, and explainable risk indicators.
            </div>
          ) : (
            <div>
              <PlotlyChart
                style={{ width: "100%", height: 210 }}
                data={[
                  {
                    type: "indicator",
                    mode: "gauge+number",
                    value: result.risk_score,
                    title: { text: `Risk Score (${result.risk_level})` },
                    gauge: {
                      axis: { range: [0, 100] },
                      bar: {
                        color:
                          result.risk_level === "HIGH"
                            ? "#f43f5e"
                            : result.risk_level === "MEDIUM"
                            ? "#f59e0b"
                            : "#10b981",
                      },
                      steps: [
                        { range: [0, 35], color: "rgba(16,185,129,0.18)" },
                        { range: [35, 70], color: "rgba(245,158,11,0.18)" },
                        { range: [70, 100], color: "rgba(244,63,94,0.18)" },
                      ],
                    },
                  },
                ]}
                layout={{ margin: { t: 40, r: 24, b: 10, l: 24 } }}
              />

              <div style={{ display: "flex", flexWrap: "wrap", gap: 10, marginBottom: 10 }}>
                <span className={`badge badge-${result.risk_level.toLowerCase()}`}>
                  {result.risk_level} · {result.recommendation}
                </span>
                <span className="pill">
                  Calibrated Fraud Prob: {(result.fraud_probability * 100).toFixed(1)}%
                </span>
                <span className="pill">Model: {result.model_name}</span>
              </div>

              <div style={{ fontSize: "0.86rem", marginBottom: 8 }}>
                <strong>Risk Indicators:</strong>
                <ul style={{ margin: "6px 0 0", paddingLeft: 18 }}>
                  {result.risk_indicators.map((ind, idx) => (
                    <li key={idx}>{ind}</li>
                  ))}
                </ul>
              </div>
              <div style={{ fontSize: "0.78rem", color: "var(--muted)" }}>{result.advisory_note}</div>
            </div>
          )}
        </div>
      </div>

      <div className="card">
        <div className="section-title">
          <span>Flagged Transactions Review Queue</span>
          <div style={{ display: "flex", gap: 8 }}>
            {["", "HIGH", "MEDIUM"].map((lvl) => (
              <button
                key={lvl || "ALL"}
                className={`btn btn-sm ${filterLevel === lvl ? "btn-primary" : "btn-secondary"}`}
                onClick={() => setFilterLevel(lvl)}
              >
                {lvl || "All"}
              </button>
            ))}
          </div>
        </div>

        <div className="table-scroll">
          <table className="data-table">
            <thead>
              <tr>
                <th>Txn ID</th>
                <th>Type</th>
                <th>Amount</th>
                <th>Prob</th>
                <th>Risk Score</th>
                <th>Indicators</th>
                <th>Status</th>
                <th>Analyst Action</th>
              </tr>
            </thead>
            <tbody>
              {filteredAlerts.map((a) => (
                <tr key={a.id}>
                  <td>
                    <code>{a.transaction_id}</code>
                  </td>
                  <td>{a.transaction_type}</td>
                  <td>{formatInr(a.amount)}</td>
                  <td>{(a.fraud_probability * 100).toFixed(1)}%</td>
                  <td>
                    <span className={`badge badge-${a.risk_level.toLowerCase()}`}>
                      {a.risk_score}/100 ({a.risk_level})
                    </span>
                  </td>
                  <td style={{ maxWidth: 280, fontSize: "0.78rem", color: "var(--muted)" }}>
                    {(a.risk_indicators || []).slice(0, 2).join(" · ")}
                  </td>
                  <td>{a.review_status}</td>
                  <td>
                    <div style={{ display: "flex", gap: 6 }}>
                      <button
                        className="btn btn-sm btn-secondary"
                        onClick={() => handleReview(a.id, "CONFIRMED_FRAUD")}
                      >
                        Confirm
                      </button>
                      <button
                        className="btn btn-sm btn-secondary"
                        onClick={() => handleReview(a.id, "FALSE_POSITIVE")}
                      >
                        <ShieldCheck size={13} /> Clear
                      </button>
                    </div>
                  </td>
                </tr>
              ))}
              {filteredAlerts.length === 0 && (
                <tr>
                  <td colSpan={8} style={{ textAlign: "center", color: "var(--muted)" }}>
                    No flagged alerts match the current filter.
                  </td>
                </tr>
              )}
            </tbody>
          </table>
        </div>
      </div>
    </div>
  );
}
