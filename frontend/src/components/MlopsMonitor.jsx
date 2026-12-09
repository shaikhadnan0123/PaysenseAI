import { Activity, AlertTriangle, Check, CheckCircle2, Copy, Database, Layers } from "lucide-react";
import { useState } from "react";
import { EmptyState, SectionError, SkeletonBlock, formatPct } from "./UiPrimitives";

function driftBadge(status) {
  if (status === "HEALTHY") return { cls: "badge-mint", label: "Stable" };
  if (status === "WARNING") return { cls: "badge-amber", label: "Warning" };
  return { cls: "badge-rose", label: "Drift" };
}

export default function MlopsMonitor({
  mlflowState,
  driftState,
  healthState,
  onRetryMlflow,
  onRetryDrift,
  onRetryHealth,
  addToast,
}) {
  const [copied, setCopied] = useState(false);

  const mlflow = mlflowState.data;
  const drift = driftState.data;
  const health = healthState.data;

  const registered = mlflow?.registered_models || [];
  const fraudRuns = mlflow?.fraud_runs || [];
  const forecastRuns = mlflow?.forecast_runs || [];
  const driftFeatures = drift?.features || [];

  const trackingUri = mlflow?.tracking_uri || health?.mlflow_tracking_uri || "";

  const bestFraudPrAuc =
    fraudRuns.length > 0
      ? Math.max(...fraudRuns.map((r) => Number(r.metrics?.test_pr_auc ?? -1)))
      : -1;

  // Best forecast run per target (lowest RMSE)
  const bestForecastByTarget = {};
  forecastRuns.forEach((r) => {
    const t = r.params?.target || "unknown";
    const rmse = Number(r.metrics?.test_rmse ?? Infinity);
    if (bestForecastByTarget[t] === undefined || rmse < bestForecastByTarget[t]) {
      bestForecastByTarget[t] = rmse;
    }
  });

  async function handleCopyUri() {
    if (!trackingUri) return;
    try {
      await navigator.clipboard.writeText(trackingUri);
      setCopied(true);
      addToast("Copied MLflow tracking URI to clipboard.", "mint");
      setTimeout(() => setCopied(false), 1800);
    } catch {
      addToast("Clipboard access unavailable.", "amber");
    }
  }

  return (
    <div className="tab-panel">
      {/* Top Status & Telemetry Row */}
      <div className="kpi-grid">
        <div className="card kpi-card">
          <div className="kpi-top">
            <span className="caption">Drift Status</span>
            <span
              className={`kpi-icon-box ${
                drift?.overall_status === "HEALTHY"
                  ? "mint"
                  : drift?.overall_status === "WARNING"
                  ? "amber"
                  : "rose"
              }`}
            >
              <Activity size={16} />
            </span>
          </div>
          {driftState.loading && !drift ? (
            <div className="skeleton" style={{ height: 32, width: "60%" }} />
          ) : (
            <div
              className="kpi-number"
              style={{
                fontSize: 22,
                color:
                  drift?.overall_status === "HEALTHY"
                    ? "var(--mint)"
                    : drift?.overall_status === "WARNING"
                    ? "var(--amber)"
                    : "var(--rose)",
              }}
            >
              {drift?.overall_status || "UNAVAILABLE"}
            </div>
          )}
          <div className="kpi-sub tabular">
            Ref {drift?.n_reference || 0} · Current {drift?.n_current || 0}
          </div>
        </div>

        <div className="card kpi-card">
          <div className="kpi-top">
            <span className="caption">API Latency (Avg / P95)</span>
            <span className="kpi-icon-box sky">
              <Activity size={16} />
            </span>
          </div>
          {healthState.loading && !health ? (
            <div className="skeleton" style={{ height: 32, width: "65%" }} />
          ) : (
            <div className="kpi-number mono" style={{ fontSize: 22 }}>
              {health?.latency_metrics?.avg_latency_ms ?? 0} ms
            </div>
          )}
          <div className="kpi-sub mono tabular">
            P95: {health?.latency_metrics?.p95_latency_ms ?? 0} ms · Err:{" "}
            {formatPct(health?.latency_metrics?.error_rate_pct ?? 0)}
          </div>
        </div>

        <div className="card kpi-card kpi-span-2">
          <div className="kpi-top">
            <span className="caption">MLflow Tracking URI</span>
            <button
              type="button"
              className="btn btn-sm btn-secondary"
              onClick={handleCopyUri}
              disabled={!trackingUri}
              aria-label="Copy MLflow tracking URI"
            >
              {copied ? <Check size={13} color="#2EE6A8" /> : <Copy size={13} />}
              {copied ? "Copied" : "Copy URI"}
            </button>
          </div>
          <div
            className="mono"
            style={{
              fontSize: 13,
              padding: "8px 10px",
              borderRadius: 8,
              background: "var(--surface-2)",
              border: "1px solid var(--border)",
              overflowX: "auto",
              whiteSpace: "nowrap",
            }}
          >
            {trackingUri || "Unavailable"}
          </div>
          <div className="kpi-sub">
            Total requests recorded: {health?.latency_metrics?.total_requests ?? 0}
          </div>
        </div>
      </div>

      {/* Registered Champion Models */}
      <div className="card">
        <div className="card-header">
          <div>
            <h3 className="section-title">MLflow Model Registry (Champion Aliases)</h3>
            <div style={{ fontSize: 12.5, color: "var(--text-2)" }}>
              Production champion artifacts registered across fraud and forecasting pipelines
            </div>
          </div>
        </div>

        {mlflowState.loading && !mlflow ? (
          <SkeletonBlock height={110} />
        ) : mlflowState.error ? (
          <SectionError
            title="Unable to fetch MLflow registry"
            message={mlflowState.error}
            onRetry={onRetryMlflow}
          />
        ) : registered.length === 0 ? (
          <EmptyState
            icon={Layers}
            title="No registered models found"
            description="Run scripts/run_pipeline.py to train and register champion models."
          />
        ) : (
          <div className="kpi-grid">
            {registered.map((rm) => {
              const hasChampion = Boolean(rm.aliases?.champion);
              return (
                <div key={rm.name} className="card-raised" style={{ display: "flex", flexDirection: "column", gap: 10 }}>
                  <div style={{ display: "flex", alignItems: "center", justifyContent: "space-between", gap: 8 }}>
                    <span className={`badge ${rm.status === "READY" ? "badge-mint" : "badge-amber"}`}>
                      {rm.status}
                    </span>
                    {hasChampion && <span className="badge badge-violet">alias: champion</span>}
                  </div>
                  <div className="mono" style={{ fontSize: 13, fontWeight: 600, wordBreak: "break-word" }}>
                    {rm.name}
                  </div>
                  <div className="mono" style={{ fontSize: 12, color: "var(--text-2)" }}>
                    Version: {rm.latest_version ? `v${rm.latest_version}` : "—"} · Run:{" "}
                    {rm.run_id ? rm.run_id.slice(0, 10) : "—"}
                  </div>
                </div>
              );
            })}
          </div>
        )}
      </div>

      {/* MLflow Experiment Tables */}
      <div className="grid-2">
        <div className="card">
          <div className="card-header">
            <h3 className="section-title">Fraud Detection Runs</h3>
            <span className="chip mono">{mlflow?.fraud_experiment || "PaySense-UPI-Fraud-Detection"}</span>
          </div>

          {mlflowState.loading && !mlflow ? (
            <SkeletonBlock height={220} />
          ) : mlflowState.error ? (
            <SectionError message={mlflowState.error} onRetry={onRetryMlflow} />
          ) : fraudRuns.length === 0 ? (
            <EmptyState
              icon={Database}
              title="No MLflow fraud runs yet"
              description="Execute the training pipeline to log classifier runs."
            />
          ) : (
            <div className="table-scroll">
              <table className="data-table">
                <thead>
                  <tr>
                    <th scope="col">Run</th>
                    <th scope="col">PR-AUC</th>
                    <th scope="col">F1</th>
                    <th scope="col">Precision</th>
                    <th scope="col">Recall</th>
                    <th scope="col">FPR</th>
                  </tr>
                </thead>
                <tbody>
                  {fraudRuns.map((r) => {
                    const isBest =
                      bestFraudPrAuc > 0 && Number(r.metrics?.test_pr_auc) === bestFraudPrAuc;
                    return (
                      <tr key={r.run_id} className={isBest ? "row-best" : ""}>
                        <td>
                          <div style={{ display: "flex", alignItems: "center", gap: 6 }}>
                            <span className="mono" style={{ fontWeight: 600 }}>
                              {r.run_name}
                            </span>
                            {isBest && <span className="badge badge-mint">Best</span>}
                          </div>
                        </td>
                        <td className="mono tabular">{r.metrics?.test_pr_auc ?? "—"}</td>
                        <td className="mono tabular">{r.metrics?.test_f1 ?? "—"}</td>
                        <td className="mono tabular">{r.metrics?.test_precision ?? "—"}</td>
                        <td className="mono tabular">{r.metrics?.test_recall ?? "—"}</td>
                        <td className="mono tabular">{r.metrics?.test_fpr ?? "—"}</td>
                      </tr>
                    );
                  })}
                </tbody>
              </table>
            </div>
          )}
        </div>

        <div className="card">
          <div className="card-header">
            <h3 className="section-title">Payment Forecasting Runs</h3>
            <span className="chip mono">{mlflow?.forecast_experiment || "PaySense-UPI-Payment-Forecasting"}</span>
          </div>

          {mlflowState.loading && !mlflow ? (
            <SkeletonBlock height={220} />
          ) : mlflowState.error ? (
            <SectionError message={mlflowState.error} onRetry={onRetryMlflow} />
          ) : forecastRuns.length === 0 ? (
            <EmptyState
              icon={Database}
              title="No MLflow forecast runs yet"
              description="Execute the training pipeline to log forecasting runs."
            />
          ) : (
            <div className="table-scroll">
              <table className="data-table">
                <thead>
                  <tr>
                    <th scope="col">Run</th>
                    <th scope="col">Target</th>
                    <th scope="col">MAE</th>
                    <th scope="col">RMSE</th>
                    <th scope="col">MAPE</th>
                  </tr>
                </thead>
                <tbody>
                  {forecastRuns.map((r) => {
                    const t = r.params?.target || "unknown";
                    const isBest =
                      bestForecastByTarget[t] !== undefined &&
                      Number(r.metrics?.test_rmse) === bestForecastByTarget[t];
                    return (
                      <tr key={r.run_id} className={isBest ? "row-best" : ""}>
                        <td>
                          <span className="mono" style={{ fontWeight: 600 }}>
                            {r.run_name}
                          </span>
                        </td>
                        <td>
                          <span className="badge badge-sky mono">{t}</span>
                        </td>
                        <td className="mono tabular">{r.metrics?.test_mae ?? "—"}</td>
                        <td className="mono tabular">{r.metrics?.test_rmse ?? "—"}</td>
                        <td className="mono tabular">
                          {r.metrics?.test_mape !== undefined ? formatPct(r.metrics.test_mape) : "—"}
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

      {/* Feature Drift Monitor */}
      <div className="card">
        <div className="card-header">
          <div>
            <h3 className="section-title">Feature Drift Monitor (PSI & KS Test)</h3>
            <div style={{ fontSize: 12.5, color: "var(--text-2)" }}>
              Population Stability Index thresholds: &lt;0.10 Stable · 0.10–0.24 Warning · ≥0.25 Drift
            </div>
          </div>

          {drift && (
            <span
              className={`badge ${
                drift.overall_status === "HEALTHY"
                  ? "badge-mint"
                  : drift.overall_status === "WARNING"
                  ? "badge-amber"
                  : "badge-rose"
              }`}
            >
              {drift.overall_status === "HEALTHY" ? (
                <CheckCircle2 size={13} />
              ) : (
                <AlertTriangle size={13} />
              )}
              {drift.overall_status}
            </span>
          )}
        </div>

        {driftState.loading && !drift ? (
          <SkeletonBlock height={200} />
        ) : driftState.error ? (
          <SectionError
            title="Unable to compute drift report"
            message={driftState.error}
            onRetry={onRetryDrift}
          />
        ) : driftFeatures.length === 0 ? (
          <EmptyState
            icon={Activity}
            title="Insufficient records for drift comparison"
            description={drift?.message || "Ingest at least 10 transactions to compare against training reference."}
            actionLabel="Refresh health"
            onAction={onRetryHealth}
          />
        ) : (
          <div className="table-scroll">
            <table className="data-table">
              <thead>
                <tr>
                  <th scope="col">Feature</th>
                  <th scope="col">PSI</th>
                  <th scope="col">KS Statistic</th>
                  <th scope="col">Reference Mean</th>
                  <th scope="col">Current Mean</th>
                  <th scope="col">Status</th>
                </tr>
              </thead>
              <tbody>
                {driftFeatures.map((f) => {
                  const badge = driftBadge(f.status);
                  return (
                    <tr key={f.feature}>
                      <td className="mono">{f.feature}</td>
                      <td className="mono tabular">{Number(f.psi).toFixed(4)}</td>
                      <td className="mono tabular">{Number(f.ks_statistic).toFixed(4)}</td>
                      <td className="mono tabular">{f.reference_mean}</td>
                      <td className="mono tabular">{f.current_mean}</td>
                      <td>
                        <span className={`badge ${badge.cls}`}>{badge.label}</span>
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
