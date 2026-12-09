export default function MlopsMonitor({ mlflowData, driftReport, health }) {
  const registered = mlflowData?.registered_models || [];
  const fraudRuns = mlflowData?.fraud_runs || [];
  const forecastRuns = mlflowData?.forecast_runs || [];
  const driftFeatures = driftReport?.features || [];

  return (
    <div>
      <div className="kpi-grid">
        <div className="card">
          <div className="kpi-label">Drift Monitoring Status</div>
          <div
            className="kpi-value"
            style={{
              color:
                driftReport?.overall_status === "HEALTHY"
                  ? "var(--emerald)"
                  : driftReport?.overall_status === "WARNING"
                  ? "var(--amber)"
                  : "var(--rose)",
            }}
          >
            {driftReport?.overall_status || "UNKNOWN"}
          </div>
          <div className="kpi-sub">
            Reference: {driftReport?.n_reference || 0} · Current: {driftReport?.n_current || 0}
          </div>
        </div>

        <div className="card">
          <div className="kpi-label">API Avg / P95 Latency</div>
          <div className="kpi-value">
            {health?.latency_metrics?.avg_latency_ms ?? 0} ms
          </div>
          <div className="kpi-sub">
            P95: {health?.latency_metrics?.p95_latency_ms ?? 0} ms · Error rate:{" "}
            {health?.latency_metrics?.error_rate_pct ?? 0}%
          </div>
        </div>

        <div className="card">
          <div className="kpi-label">MLflow Tracking Store</div>
          <div className="kpi-value" style={{ fontSize: "1rem", wordBreak: "break-all" }}>
            {mlflowData?.tracking_uri || health?.mlflow_tracking_uri || "-"}
          </div>
          <div className="kpi-sub">Registered models: {registered.length}</div>
        </div>
      </div>

      <div className="card" style={{ marginBottom: 16 }}>
        <h3 className="section-title">MLflow Model Registry (Champion Aliases)</h3>
        <div className="table-scroll">
          <table className="data-table">
            <thead>
              <tr>
                <th>Registered Model</th>
                <th>Latest Version</th>
                <th>Aliases</th>
                <th>Status</th>
                <th>Run ID</th>
              </tr>
            </thead>
            <tbody>
              {registered.map((rm) => (
                <tr key={rm.name}>
                  <td>
                    <code>{rm.name}</code>
                  </td>
                  <td>{rm.latest_version ? `v${rm.latest_version}` : "-"}</td>
                  <td>{Object.keys(rm.aliases || {}).join(", ") || "-"}</td>
                  <td>{rm.status}</td>
                  <td>
                    <code>{rm.run_id ? rm.run_id.slice(0, 12) : "-"}</code>
                  </td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      </div>

      <div className="grid-2">
        <div className="card">
          <h3 className="section-title">MLflow Fraud Detection Experiment Runs</h3>
          <div className="table-scroll">
            <table className="data-table">
              <thead>
                <tr>
                  <th>Run Name</th>
                  <th>PR-AUC</th>
                  <th>F1</th>
                  <th>Precision</th>
                  <th>Recall</th>
                  <th>FPR</th>
                </tr>
              </thead>
              <tbody>
                {fraudRuns.map((r) => (
                  <tr key={r.run_id}>
                    <td>
                      <strong>{r.run_name}</strong>
                    </td>
                    <td>{r.metrics.test_pr_auc ?? "-"}</td>
                    <td>{r.metrics.test_f1 ?? "-"}</td>
                    <td>{r.metrics.test_precision ?? "-"}</td>
                    <td>{r.metrics.test_recall ?? "-"}</td>
                    <td>{r.metrics.test_fpr ?? "-"}</td>
                  </tr>
                ))}
                {fraudRuns.length === 0 && (
                  <tr>
                    <td colSpan={6} style={{ color: "var(--muted)" }}>
                      No MLflow fraud runs recorded yet.
                    </td>
                  </tr>
                )}
              </tbody>
            </table>
          </div>
        </div>

        <div className="card">
          <h3 className="section-title">MLflow Forecasting Experiment Runs</h3>
          <div className="table-scroll">
            <table className="data-table">
              <thead>
                <tr>
                  <th>Run Name</th>
                  <th>Target</th>
                  <th>MAE</th>
                  <th>RMSE</th>
                  <th>MAPE (%)</th>
                </tr>
              </thead>
              <tbody>
                {forecastRuns.map((r) => (
                  <tr key={r.run_id}>
                    <td>
                      <strong>{r.run_name}</strong>
                    </td>
                    <td>{r.params.target || "-"}</td>
                    <td>{r.metrics.test_mae ?? "-"}</td>
                    <td>{r.metrics.test_rmse ?? "-"}</td>
                    <td>{r.metrics.test_mape ?? "-"}</td>
                  </tr>
                ))}
                {forecastRuns.length === 0 && (
                  <tr>
                    <td colSpan={5} style={{ color: "var(--muted)" }}>
                      No MLflow forecast runs recorded yet.
                    </td>
                  </tr>
                )}
              </tbody>
            </table>
          </div>
        </div>
      </div>

      <div className="card">
        <h3 className="section-title">Feature Drift Monitor (Population Stability Index & KS Test)</h3>
        <div className="table-scroll">
          <table className="data-table">
            <thead>
              <tr>
                <th>Feature</th>
                <th>PSI</th>
                <th>KS Stat</th>
                <th>Ref Mean</th>
                <th>Current Mean</th>
                <th>Status</th>
              </tr>
            </thead>
            <tbody>
              {driftFeatures.map((f) => (
                <tr key={f.feature}>
                  <td>
                    <code>{f.feature}</code>
                  </td>
                  <td>{f.psi}</td>
                  <td>{f.ks_statistic}</td>
                  <td>{f.reference_mean}</td>
                  <td>{f.current_mean}</td>
                  <td>
                    <span
                      className={`badge ${
                        f.status === "HEALTHY"
                          ? "badge-low"
                          : f.status === "WARNING"
                          ? "badge-medium"
                          : "badge-high"
                      }`}
                    >
                      {f.status}
                    </span>
                  </td>
                </tr>
              ))}
              {driftFeatures.length === 0 && (
                <tr>
                  <td colSpan={6} style={{ color: "var(--muted)" }}>
                    Not enough current transactions yet to compute drift.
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
