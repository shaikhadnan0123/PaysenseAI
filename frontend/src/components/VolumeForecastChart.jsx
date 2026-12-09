import { Sparkles, TrendingUp } from "lucide-react";
import { formatInr } from "../api/client";
import PlotlyChart from "./PlotlyChart";
import {
  EmptyState,
  SectionError,
  SkeletonBlock,
  formatDisplayDate,
  formatFullInr,
  formatPct,
} from "./UiPrimitives";

function buildForecastTraces(fcData, unitPrefix = "", unitSuffix = "") {
  const history = fcData?.history || [];
  const preds = fcData?.predictions || [];
  if (history.length === 0 && preds.length === 0) return { traces: [], dividerX: null };

  const lastHist = history[history.length - 1];
  const forecastX = lastHist ? [lastHist.date, ...preds.map((p) => p.date)] : preds.map((p) => p.date);
  const forecastY = lastHist
    ? [lastHist.actual, ...preds.map((p) => p.predicted_value)]
    : preds.map((p) => p.predicted_value);

  const rmse = Number(fcData?.champion_metrics?.rmse || 0);
  const traces = [];

  if (rmse > 0 && preds.length > 0) {
    const bandWidth = 1.28 * rmse;
    const upper = lastHist
      ? [lastHist.actual, ...preds.map((p) => p.predicted_value + bandWidth)]
      : preds.map((p) => p.predicted_value + bandWidth);
    const lower = lastHist
      ? [lastHist.actual, ...preds.map((p) => Math.max(0, p.predicted_value - bandWidth))]
      : preds.map((p) => Math.max(0, p.predicted_value - bandWidth));

    traces.push({
      x: forecastX,
      y: upper,
      type: "scatter",
      mode: "lines",
      line: { width: 0 },
      showlegend: false,
      hoverinfo: "skip",
    });
    traces.push({
      x: forecastX,
      y: lower,
      type: "scatter",
      mode: "lines",
      line: { width: 0 },
      fill: "tonexty",
      fillcolor: "rgba(124, 108, 255, 0.14)",
      name: "±1.28 RMSE band",
      hoverinfo: "skip",
    });
  }

  traces.push({
    x: history.map((d) => d.date),
    y: history.map((d) => d.actual),
    customdata: history.map((d) => formatDisplayDate(d.date)),
    type: "scatter",
    mode: "lines+markers",
    name: "Historical",
    line: { color: "#38BDF8", width: 2.2 },
    marker: { size: 4, color: "#38BDF8" },
    hovertemplate: `%{customdata}<br>Actual: ${unitPrefix}%{y:,.0f}${unitSuffix}<extra></extra>`,
  });

  traces.push({
    x: forecastX,
    y: forecastY,
    customdata: forecastX.map((d) => formatDisplayDate(d)),
    type: "scatter",
    mode: "lines+markers",
    name: "Forecast",
    line: { color: "#7C6CFF", width: 2.6, dash: "dash" },
    marker: { size: 5, color: "#7C6CFF" },
    hovertemplate: `%{customdata}<br>Forecast: ${unitPrefix}%{y:,.0f}${unitSuffix}<extra></extra>`,
  });

  return { traces, dividerX: lastHist ? lastHist.date : null };
}

function ModelComparisonTable({ rows, championName, formatMetric = (v) => v }) {
  if (!rows || rows.length === 0) return null;
  const bestRmse = Math.min(...rows.map((r) => Number(r.rmse ?? Infinity)));

  return (
    <div className="table-scroll">
      <table className="data-table">
        <thead>
          <tr>
            <th scope="col">Model</th>
            <th scope="col">MAE</th>
            <th scope="col">RMSE</th>
            <th scope="col">MAPE</th>
          </tr>
        </thead>
        <tbody>
          {rows.map((row) => {
            const isBest =
              row.model_name === championName || Number(row.rmse) === bestRmse;
            return (
              <tr key={row.model_name} className={isBest ? "row-best" : ""}>
                <td>
                  <div style={{ display: "flex", alignItems: "center", gap: 8 }}>
                    <span className="mono" style={{ fontWeight: 600 }}>
                      {row.model_name}
                    </span>
                    {isBest && <span className="badge badge-mint">Best</span>}
                  </div>
                </td>
                <td className="mono tabular">{formatMetric(row.mae)}</td>
                <td className="mono tabular">{formatMetric(row.rmse)}</td>
                <td className="mono tabular">{formatPct(row.mape)}</td>
              </tr>
            );
          })}
        </tbody>
      </table>
    </div>
  );
}

export default function VolumeForecastChart({
  horizon,
  onHorizonChange,
  volumeState,
  amountState,
  onRetryVolume,
  onRetryAmount,
}) {
  const vol = volumeState.data;
  const amt = amountState.data;

  const volBuilt = buildForecastTraces(vol, "", " txns");
  const amtBuilt = buildForecastTraces(amt, "₹", "");

  const tomorrowVol = vol?.predictions?.[0];
  const tomorrowAmt = amt?.predictions?.[0];

  return (
    <div className="tab-panel">
      {/* Control & Horizon Header Card */}
      <div className="card">
        <div
          style={{
            display: "flex",
            alignItems: "center",
            justifyContent: "space-between",
            gap: 16,
            flexWrap: "wrap",
          }}
        >
          <div>
            <div className="caption" style={{ color: "#D4CEFF" }}>
              Model B · Chronological Time-Series Forecasting
            </div>
            <div style={{ fontSize: 13.5, color: "var(--text-2)", marginTop: 4 }}>
              Compares 7-day Moving Average, Seasonal Holt-Winters, XGBoost, and LightGBM on
              chronological holdout windows.
            </div>
          </div>

          <div
            className="segmented"
            role="tablist"
            aria-label="Forecast horizon"
          >
            {[7, 14, 30].map((h) => (
              <button
                key={h}
                type="button"
                role="tab"
                aria-selected={horizon === h}
                className={`segmented-btn ${horizon === h ? "active" : ""}`}
                onClick={() => onHorizonChange(h)}
              >
                {h} Days
              </button>
            ))}
          </div>
        </div>

        <div className="kpi-grid" style={{ marginTop: 16 }}>
          <div className="card-raised">
            <div className="caption">Next Day Txn Volume</div>
            <div className="kpi-number" style={{ fontSize: 24, marginTop: 6, color: "var(--sky)" }}>
              {tomorrowVol ? `${Math.round(tomorrowVol.predicted_value).toLocaleString("en-IN")}` : "—"}
            </div>
            <div className="kpi-sub">{tomorrowVol ? formatDisplayDate(tomorrowVol.date) : "Pending model"}</div>
          </div>

          <div className="card-raised">
            <div className="caption">Next Day Settled Value</div>
            <div
              className="kpi-number"
              style={{ fontSize: 24, marginTop: 6, color: "var(--mint)" }}
              title={tomorrowAmt ? formatFullInr(tomorrowAmt.predicted_value) : ""}
            >
              {tomorrowAmt ? formatInr(tomorrowAmt.predicted_value) : "—"}
            </div>
            <div className="kpi-sub">{tomorrowAmt ? formatDisplayDate(tomorrowAmt.date) : "Pending model"}</div>
          </div>

          <div className="card-raised">
            <div className="caption">{horizon}-Day Total Txns</div>
            <div className="kpi-number" style={{ fontSize: 24, marginTop: 6 }}>
              {vol ? Math.round(vol.total_predicted || 0).toLocaleString("en-IN") : "—"}
            </div>
            <div className="kpi-sub mono" style={{ fontSize: 11.5 }}>
              {vol?.model_name || "No model"}
            </div>
          </div>

          <div className="card-raised">
            <div className="caption">{horizon}-Day Total Amount</div>
            <div
              className="kpi-number"
              style={{ fontSize: 24, marginTop: 6 }}
              title={amt ? formatFullInr(amt.total_predicted) : ""}
            >
              {amt ? formatInr(amt.total_predicted) : "—"}
            </div>
            <div className="kpi-sub mono" style={{ fontSize: 11.5 }}>
              {amt?.model_name || "No model"}
            </div>
          </div>
        </div>
      </div>

      {/* Forecast Charts */}
      <div className="grid-2">
        <div className="card">
          <div className="card-header">
            <div>
              <h3 className="section-title">Daily Transaction Volume Forecast</h3>
              <div style={{ fontSize: 12.5, color: "var(--text-2)" }}>
                Successful transaction count per day
              </div>
            </div>
            {vol?.model_name && (
              <span className="badge badge-violet mono">
                <Sparkles size={12} /> {vol.model_name}
              </span>
            )}
          </div>

          {volumeState.loading && !vol ? (
            <SkeletonBlock height={320} />
          ) : volumeState.error ? (
            <SectionError
              title="Volume forecast unavailable"
              message={volumeState.error}
              onRetry={onRetryVolume}
            />
          ) : !vol || (vol.predictions || []).length === 0 ? (
            <EmptyState
              icon={TrendingUp}
              title="No volume forecast yet"
              description="Train the forecasting pipeline to generate volume predictions."
            />
          ) : (
            <PlotlyChart
              data={volBuilt.traces}
              layout={{
                xaxis: { title: { text: "DATE" } },
                yaxis: { title: { text: "TRANSACTIONS / DAY" } },
                legend: {
                  orientation: "h",
                  y: 1.12,
                  font: { color: "#A7B3CF", size: 11 },
                },
                shapes: volBuilt.dividerX
                  ? [
                      {
                        type: "line",
                        x0: volBuilt.dividerX,
                        x1: volBuilt.dividerX,
                        y0: 0,
                        y1: 1,
                        yref: "paper",
                        line: { color: "rgba(148,163,184,0.45)", width: 1.2, dash: "dot" },
                      },
                    ]
                  : [],
                annotations: volBuilt.dividerX
                  ? [
                      {
                        x: volBuilt.dividerX,
                        y: 1,
                        yref: "paper",
                        text: "today",
                        showarrow: false,
                        yshift: 10,
                        font: { size: 11, color: "#A7B3CF", family: "JetBrains Mono, monospace" },
                      },
                    ]
                  : [],
              }}
            />
          )}
        </div>

        <div className="card">
          <div className="card-header">
            <div>
              <h3 className="section-title">Daily Settled Amount Forecast (INR)</h3>
              <div style={{ fontSize: 12.5, color: "var(--text-2)" }}>
                Expected settled UPI payment value per day
              </div>
            </div>
            {amt?.model_name && (
              <span className="badge badge-violet mono">
                <Sparkles size={12} /> {amt.model_name}
              </span>
            )}
          </div>

          {amountState.loading && !amt ? (
            <SkeletonBlock height={320} />
          ) : amountState.error ? (
            <SectionError
              title="Amount forecast unavailable"
              message={amountState.error}
              onRetry={onRetryAmount}
            />
          ) : !amt || (amt.predictions || []).length === 0 ? (
            <EmptyState
              icon={TrendingUp}
              title="No amount forecast yet"
              description="Train the forecasting pipeline to generate INR value predictions."
            />
          ) : (
            <PlotlyChart
              data={amtBuilt.traces}
              layout={{
                xaxis: { title: { text: "DATE" } },
                yaxis: { title: { text: "SETTLED AMOUNT (INR)" } },
                legend: {
                  orientation: "h",
                  y: 1.12,
                  font: { color: "#A7B3CF", size: 11 },
                },
                shapes: amtBuilt.dividerX
                  ? [
                      {
                        type: "line",
                        x0: amtBuilt.dividerX,
                        x1: amtBuilt.dividerX,
                        y0: 0,
                        y1: 1,
                        yref: "paper",
                        line: { color: "rgba(148,163,184,0.45)", width: 1.2, dash: "dot" },
                      },
                    ]
                  : [],
                annotations: amtBuilt.dividerX
                  ? [
                      {
                        x: amtBuilt.dividerX,
                        y: 1,
                        yref: "paper",
                        text: "today",
                        showarrow: false,
                        yshift: 10,
                        font: { size: 11, color: "#A7B3CF", family: "JetBrains Mono, monospace" },
                      },
                    ]
                  : [],
              }}
            />
          )}
        </div>
      </div>

      {/* Model Comparison Tables */}
      <div className="grid-2">
        <div className="card">
          <div className="card-header">
            <h3 className="section-title">Volume Model Comparison (Holdout)</h3>
          </div>
          {volumeState.loading && !vol ? (
            <SkeletonBlock height={190} />
          ) : volumeState.error ? (
            <SectionError message={volumeState.error} onRetry={onRetryVolume} />
          ) : (
            <ModelComparisonTable
              rows={vol?.model_comparison}
              championName={vol?.model_name}
              formatMetric={(v) => Number(v || 0).toFixed(2)}
            />
          )}
        </div>

        <div className="card">
          <div className="card-header">
            <h3 className="section-title">Amount Model Comparison (Holdout)</h3>
          </div>
          {amountState.loading && !amt ? (
            <SkeletonBlock height={190} />
          ) : amountState.error ? (
            <SectionError message={amountState.error} onRetry={onRetryAmount} />
          ) : (
            <ModelComparisonTable
              rows={amt?.model_comparison}
              championName={amt?.model_name}
              formatMetric={(v) => formatInr(v)}
            />
          )}
        </div>
      </div>
    </div>
  );
}
