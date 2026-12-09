import { formatInr } from "../api/client";
import PlotlyChart from "./PlotlyChart";

export default function OverviewCards({ counts, summary, volumeForecast, amountForecast, alerts }) {
  if (!counts) {
    return <div className="card">Loading transaction analytics...</div>;
  }

  const nextDayVol = volumeForecast?.predictions?.[0]?.predicted_value ?? 0;
  const nextDayAmt = amountForecast?.predictions?.[0]?.predicted_value ?? 0;
  const openAlerts = (alerts || []).filter((a) => a.review_status === "OPEN").length;

  const daily = summary?.daily || [];
  const categories = (counts.category_breakdown || []).slice(0, 8);
  const statuses = counts.status_breakdown || {};

  return (
    <div>
      <div className="kpi-grid">
        <div className="card">
          <div className="kpi-label">Total UPI Transactions</div>
          <div className="kpi-value">{counts.total_transactions.toLocaleString("en-IN")}</div>
          <div className="kpi-sub">
            P2P: {counts.p2p_count.toLocaleString("en-IN")} · P2M: {counts.p2m_count.toLocaleString("en-IN")}
          </div>
        </div>

        <div className="card">
          <div className="kpi-label">Settled Payment Volume</div>
          <div className="kpi-value" style={{ color: "var(--emerald)" }}>
            {formatInr(counts.total_settled_amount)}
          </div>
          <div className="kpi-sub">Avg ticket: {formatInr(counts.average_successful_amount)}</div>
        </div>

        <div className="card">
          <div className="kpi-label">Successful Payments</div>
          <div className="kpi-value">{counts.successful_payments.toLocaleString("en-IN")}</div>
          <div className="kpi-sub">
            Success rate: {counts.success_rate_pct}% · Failed: {counts.failed_payments}
          </div>
        </div>

        <div className="card">
          <div className="kpi-label">Flagged Risk Alerts</div>
          <div className="kpi-value" style={{ color: "var(--rose)" }}>
            {openAlerts}
          </div>
          <div className="kpi-sub">{(alerts || []).length} total flagged records in queue</div>
        </div>

        <div className="card">
          <div className="kpi-label">Tomorrow Forecast</div>
          <div className="kpi-value" style={{ color: "var(--accent)" }}>
            {Math.round(nextDayVol).toLocaleString("en-IN")} txns
          </div>
          <div className="kpi-sub">Est. volume: {formatInr(nextDayAmt)}</div>
        </div>
      </div>

      <div
        className="reconcile-banner"
        style={
          counts.reconciled
            ? undefined
            : {
                background: "rgba(245, 158, 11, 0.1)",
                borderColor: "rgba(245, 158, 11, 0.35)",
              }
        }
      >
        <div>
          <strong>Source Reconciliation:</strong>{" "}
          {counts.reconciled ? "Exact match verified" : "Mismatch / duplicate check triggered"} —{" "}
          <code>
            {counts.successful_payments} SUCCESS + {counts.failed_payments} FAILED +{" "}
            {counts.pending_payments} PENDING + {counts.reversed_payments} REVERSED ={" "}
            {counts.total_transactions}
          </code>
        </div>
        <div>
          Reversed Volume: <strong>{formatInr(counts.reversed_amount)}</strong>
        </div>
      </div>

      <div className="grid-2">
        <div className="card">
          <h3 className="section-title">Daily Transaction Count & Settled Amount</h3>
          <PlotlyChart
            data={[
              {
                x: daily.map((d) => d.date),
                y: daily.map((d) => d.successful_count),
                type: "scatter",
                mode: "lines",
                name: "Successful Txns",
                line: { color: "#38bdf8", width: 2.5 },
              },
              {
                x: daily.map((d) => d.date),
                y: daily.map((d) => d.settled_amount),
                type: "bar",
                name: "Settled Amount (₹)",
                yaxis: "y2",
                opacity: 0.35,
                marker: { color: "#10b981" },
              },
            ]}
            layout={{
              yaxis: { title: "Txns / Day", gridcolor: "rgba(148,163,184,0.12)" },
              yaxis2: { title: "Amount (₹)", overlaying: "y", side: "right", showgrid: false },
              legend: { orientation: "h", y: 1.15 },
            }}
          />
        </div>

        <div className="card">
          <h3 className="section-title">Payment Status & Merchant Category Mix</h3>
          <div style={{ display: "grid", gridTemplateColumns: "1fr 1fr", gap: 8 }}>
            <PlotlyChart
              style={{ width: "100%", height: 300 }}
              data={[
                {
                  values: [
                    statuses.SUCCESS || 0,
                    statuses.FAILED || 0,
                    statuses.PENDING || 0,
                    statuses.REVERSED || 0,
                  ],
                  labels: ["SUCCESS", "FAILED", "PENDING", "REVERSED"],
                  type: "pie",
                  hole: 0.55,
                  marker: { colors: ["#10b981", "#f43f5e", "#f59e0b", "#818cf8"] },
                  textinfo: "percent",
                },
              ]}
              layout={{
                margin: { t: 18, r: 8, b: 18, l: 8 },
                showlegend: true,
                legend: { orientation: "h", y: -0.1 },
              }}
            />
            <PlotlyChart
              style={{ width: "100%", height: 300 }}
              data={[
                {
                  y: categories.map((c) => c.category).reverse(),
                  x: categories.map((c) => c.total_amount).reverse(),
                  type: "bar",
                  orientation: "h",
                  marker: { color: "#38bdf8" },
                },
              ]}
              layout={{
                margin: { t: 18, r: 16, b: 36, l: 110 },
                xaxis: { title: "Volume (₹)", gridcolor: "rgba(148,163,184,0.12)" },
              }}
            />
          </div>
        </div>
      </div>
    </div>
  );
}
