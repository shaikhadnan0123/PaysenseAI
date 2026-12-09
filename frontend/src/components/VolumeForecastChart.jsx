import { formatInr } from "../api/client";
import PlotlyChart from "./PlotlyChart";

export default function VolumeForecastChart({
  horizon,
  onHorizonChange,
  volumeForecast,
  amountForecast,
}) {
  const volHistory = volumeForecast?.history || [];
  const volPreds = volumeForecast?.predictions || [];
  const amtHistory = amountForecast?.history || [];
  const amtPreds = amountForecast?.predictions || [];

  const next7Vol = volPreds.slice(0, 7).reduce((acc, p) => acc + p.predicted_value, 0);
  const next7Amt = amtPreds.slice(0, 7).reduce((acc, p) => acc + p.predicted_value, 0);

  return (
    <div>
      <div className="card" style={{ marginBottom: 16 }}>
        <div className="section-title">
          <span>Model B — UPI Payment Volume & Amount Forecasting</span>
          <div style={{ display: "flex", alignItems: "center", gap: 8 }}>
            <span style={{ fontSize: "0.82rem", color: "var(--muted)" }}>Forecast Horizon:</span>
            {[7, 14, 30].map((h) => (
              <button
                key={h}
                className={`btn btn-sm ${horizon === h ? "btn-primary" : "btn-secondary"}`}
                onClick={() => onHorizonChange(h)}
              >
                {h} Days
              </button>
            ))}
          </div>
        </div>

        <div className="kpi-grid" style={{ marginBottom: 0 }}>
          <div className="card" style={{ background: "var(--surface-alt)" }}>
            <div className="kpi-label">Champion Volume Model</div>
            <div className="kpi-value" style={{ fontSize: "1.2rem", color: "var(--accent)" }}>
              {volumeForecast?.model_name || "N/A"}
            </div>
            <div className="kpi-sub">
              Next 7-day volume: {Math.round(next7Vol).toLocaleString("en-IN")} txns
            </div>
          </div>

          <div className="card" style={{ background: "var(--surface-alt)" }}>
            <div className="kpi-label">Champion Amount Model</div>
            <div className="kpi-value" style={{ fontSize: "1.2rem", color: "var(--emerald)" }}>
              {amountForecast?.model_name || "N/A"}
            </div>
            <div className="kpi-sub">Next 7-day amount: {formatInr(next7Amt)}</div>
          </div>

          <div className="card" style={{ background: "var(--surface-alt)" }}>
            <div className="kpi-label">Tomorrow Expected Txns</div>
            <div className="kpi-value" style={{ fontSize: "1.3rem" }}>
              {Math.round(volPreds[0]?.predicted_value || 0).toLocaleString("en-IN")}
            </div>
            <div className="kpi-sub">{volPreds[0]?.date || "-"}</div>
          </div>

          <div className="card" style={{ background: "var(--surface-alt)" }}>
            <div className="kpi-label">Tomorrow Expected Value</div>
            <div className="kpi-value" style={{ fontSize: "1.3rem" }}>
              {formatInr(amtPreds[0]?.predicted_value || 0)}
            </div>
            <div className="kpi-sub">{amtPreds[0]?.date || "-"}</div>
          </div>
        </div>
      </div>

      <div className="grid-2">
        <div className="card">
          <h3 className="section-title">Daily Transaction Count Forecast</h3>
          <PlotlyChart
            data={[
              {
                x: volHistory.map((d) => d.date),
                y: volHistory.map((d) => d.actual),
                type: "scatter",
                mode: "lines+markers",
                name: "Historical Txns",
                line: { color: "#94a3b8", width: 2 },
                marker: { size: 4 },
              },
              {
                x: volPreds.map((d) => d.date),
                y: volPreds.map((d) => d.predicted_value),
                type: "scatter",
                mode: "lines+markers",
                name: "Forecasted Txns",
                line: { color: "#38bdf8", width: 3, dash: "dot" },
                marker: { size: 6 },
              },
            ]}
            layout={{
              yaxis: { title: "Transactions / Day" },
              legend: { orientation: "h", y: 1.12 },
            }}
          />
        </div>

        <div className="card">
          <h3 className="section-title">Daily Settled Amount Forecast (INR)</h3>
          <PlotlyChart
            data={[
              {
                x: amtHistory.map((d) => d.date),
                y: amtHistory.map((d) => d.actual),
                type: "scatter",
                mode: "lines+markers",
                name: "Historical Amount",
                line: { color: "#94a3b8", width: 2 },
                marker: { size: 4 },
              },
              {
                x: amtPreds.map((d) => d.date),
                y: amtPreds.map((d) => d.predicted_value),
                type: "scatter",
                mode: "lines+markers",
                name: "Forecasted Amount",
                line: { color: "#10b981", width: 3, dash: "dot" },
                marker: { size: 6 },
              },
            ]}
            layout={{
              yaxis: { title: "Amount (₹)" },
              legend: { orientation: "h", y: 1.12 },
            }}
          />
        </div>
      </div>

      <div className="grid-2">
        <div className="card">
          <h3 className="section-title">Volume Model Comparison (Chronological Holdout)</h3>
          <div className="table-scroll">
            <table className="data-table">
              <thead>
                <tr>
                  <th>Model</th>
                  <th>MAE</th>
                  <th>RMSE</th>
                  <th>MAPE (%)</th>
                </tr>
              </thead>
              <tbody>
                {(volumeForecast?.model_comparison || []).map((m) => (
                  <tr key={m.model_name}>
                    <td>
                      <strong>{m.model_name}</strong>
                    </td>
                    <td>{m.mae}</td>
                    <td>{m.rmse}</td>
                    <td>{m.mape}%</td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        </div>

        <div className="card">
          <h3 className="section-title">Amount Model Comparison (Chronological Holdout)</h3>
          <div className="table-scroll">
            <table className="data-table">
              <thead>
                <tr>
                  <th>Model</th>
                  <th>MAE (₹)</th>
                  <th>RMSE (₹)</th>
                  <th>MAPE (%)</th>
                </tr>
              </thead>
              <tbody>
                {(amountForecast?.model_comparison || []).map((m) => (
                  <tr key={m.model_name}>
                    <td>
                      <strong>{m.model_name}</strong>
                    </td>
                    <td>{formatInr(m.mae)}</td>
                    <td>{formatInr(m.rmse)}</td>
                    <td>{m.mape}%</td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        </div>
      </div>
    </div>
  );
}
