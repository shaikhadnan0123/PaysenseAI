const API_BASE = import.meta.env.VITE_API_BASE_URL || "http://127.0.0.1:8000";

async function request(path, options = {}) {
  const res = await fetch(`${API_BASE}${path}`, options);
  if (!res.ok) {
    let detail = `Request failed (${res.status})`;
    try {
      const err = await res.json();
      detail = err.detail || JSON.stringify(err);
    } catch {
      // ignore json parse failure
    }
    throw new Error(detail);
  }
  return res.json();
}

export const api = {
  getHealth: () => request("/health"),
  getCounts: () => request("/transactions/count"),
  getSummary: () => request("/transactions/summary"),
  uploadCsv: (file) => {
    const form = new FormData();
    form.append("file", file);
    return request("/transactions/upload", { method: "POST", body: form });
  },
  predictFraud: (payload) =>
    request("/fraud/predict", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(payload),
    }),
  getFraudAlerts: (limit = 50, riskLevel = "") =>
    request(`/fraud/alerts?limit=${limit}${riskLevel ? `&risk_level=${riskLevel}` : ""}`),
  updateAlertReview: (alertId, reviewStatus) =>
    request(`/fraud/alerts/${alertId}/review`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ review_status: reviewStatus }),
    }),
  getVolumeForecast: (horizon = 7) => request(`/forecast/volume?horizon=${horizon}`),
  getAmountForecast: (horizon = 7) => request(`/forecast/amount?horizon=${horizon}`),
  getDriftReport: () => request("/monitoring/drift"),
  getMlflowOverview: () => request("/mlflow/experiments"),
};

export function formatInr(value) {
  const num = Number(value || 0);
  if (num >= 1e7) return `₹${(num / 1e7).toFixed(2)} Cr`;
  if (num >= 1e5) return `₹${(num / 1e5).toFixed(2)} L`;
  return `₹${num.toLocaleString("en-IN", { maximumFractionDigits: 0 })}`;
}
