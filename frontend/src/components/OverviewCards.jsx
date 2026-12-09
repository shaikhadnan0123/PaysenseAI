import {
  Activity,
  AlertCircle,
  ArrowRight,
  CheckCircle2,
  Clock,
  IndianRupee,
  Receipt,
  Sparkles,
  TrendingUp,
} from "lucide-react";
import { formatInr } from "../api/client";
import PlotlyChart from "./PlotlyChart";
import {
  AnimatedNumber,
  EmptyState,
  SectionError,
  SkeletonBlock,
  SkeletonCards,
  formatDisplayDate,
  formatFullInr,
  formatPct,
} from "./UiPrimitives";

export default function OverviewCards({
  countsState,
  summaryState,
  volumeForecastState,
  amountForecastState,
  onNavigateTab,
  onRetryCounts,
  onRetrySummary,
  onRetryForecasts,
}) {
  const counts = countsState.data;
  const summary = summaryState.data;
  const volFc = volumeForecastState.data;
  const amtFc = amountForecastState.data;

  const daily = summary?.daily || [];
  const categories = (counts?.category_breakdown || []).slice(0, 8);
  const statuses = counts?.status_breakdown || {};

  const next7Vol = (volFc?.predictions || [])
    .slice(0, 7)
    .reduce((sum, item) => sum + Number(item.predicted_value || 0), 0);
  const next7Amt = (amtFc?.predictions || [])
    .slice(0, 7)
    .reduce((sum, item) => sum + Number(item.predicted_value || 0), 0);

  return (
    <div className="tab-panel">
      {/* KPI Row */}
      {countsState.loading && !counts ? (
        <SkeletonCards count={6} />
      ) : countsState.error && !counts ? (
        <SectionError
          title="Unable to load payment counts"
          message={countsState.error}
          onRetry={onRetryCounts}
        />
      ) : !counts || counts.total_transactions === 0 ? (
        <EmptyState
          icon={Receipt}
          title="No transactions ingested yet"
          description="Upload a synthetic or anonymized UPI CSV batch to compute counts, settled volume, and reconciliation."
          actionLabel="Upload CSV batch"
          onAction={() => onNavigateTab("upload")}
        />
      ) : (
        <>
          <div className="kpi-grid">
            <div className="card kpi-card">
              <div className="kpi-top">
                <span className="caption">Total Transactions</span>
                <span className="kpi-icon-box sky">
                  <Activity size={16} />
                </span>
              </div>
              <div className="kpi-number">
                <AnimatedNumber value={counts.total_transactions} />
              </div>
              <div className="kpi-sub tabular">
                P2P {counts.p2p_count.toLocaleString("en-IN")} · P2M{" "}
                {counts.p2m_count.toLocaleString("en-IN")}
              </div>
            </div>

            <div className="card kpi-card">
              <div className="kpi-top">
                <span className="caption">Success Rate</span>
                <span className="kpi-icon-box mint">
                  <CheckCircle2 size={16} />
                </span>
              </div>
              <div className="kpi-number" style={{ color: "var(--mint)" }}>
                <AnimatedNumber value={counts.success_rate_pct} formatter={formatPct} />
              </div>
              <div className="kpi-sub tabular">
                {counts.successful_payments.toLocaleString("en-IN")} settled payments
              </div>
            </div>

            <div className="card kpi-card">
              <div className="kpi-top">
                <span className="caption">Settled Volume</span>
                <span className="kpi-icon-box mint">
                  <IndianRupee size={16} />
                </span>
              </div>
              <div className="kpi-number" title={formatFullInr(counts.total_settled_amount)}>
                <AnimatedNumber value={counts.total_settled_amount} formatter={formatInr} />
              </div>
              <div className="kpi-sub tabular" title={formatFullInr(counts.total_attempted_amount)}>
                Attempted: {formatInr(counts.total_attempted_amount)}
              </div>
            </div>

            <div className="card kpi-card">
              <div className="kpi-top">
                <span className="caption">Avg Successful Ticket</span>
                <span className="kpi-icon-box sky">
                  <Receipt size={16} />
                </span>
              </div>
              <div className="kpi-number" title={formatFullInr(counts.average_successful_amount)}>
                <AnimatedNumber value={counts.average_successful_amount} formatter={formatInr} />
              </div>
              <div className="kpi-sub">Mean settled payment value</div>
            </div>

            <div className="card kpi-card">
              <div className="kpi-top">
                <span className="caption">Failed</span>
                <span className="kpi-icon-box rose">
                  <AlertCircle size={16} />
                </span>
              </div>
              <div className="kpi-number" style={{ color: "var(--rose)" }}>
                <AnimatedNumber value={counts.failed_payments} />
              </div>
              <div className="kpi-sub tabular">
                {formatPct(
                  counts.total_transactions
                    ? (counts.failed_payments / counts.total_transactions) * 100
                    : 0
                )}{" "}
                failure rate
              </div>
            </div>

            <div className="card kpi-card">
              <div className="kpi-top">
                <span className="caption">Pending / Reversed</span>
                <span className="kpi-icon-box amber">
                  <Clock size={16} />
                </span>
              </div>
              <div className="kpi-number" style={{ color: "var(--amber)" }}>
                <AnimatedNumber value={counts.pending_payments + counts.reversed_payments} />
              </div>
              <div className="kpi-sub tabular" title={formatFullInr(counts.reversed_amount)}>
                {counts.pending_payments} pending · {counts.reversed_payments} rev (
                {formatInr(counts.reversed_amount)})
              </div>
            </div>
          </div>

          {/* Reconciliation Banner */}
          <div
            className={`reconcile-banner ${
              counts.reconciled && counts.sql_reconciled !== false ? "" : "warn"
            }`}
            role="status"
          >
            <div className="reconcile-left">
              {counts.reconciled && counts.sql_reconciled !== false ? (
                <CheckCircle2 size={18} color="#2EE6A8" />
              ) : (
                <AlertCircle size={18} color="#FFB224" />
              )}
              <div>
                <strong>
                  {counts.reconciled && counts.sql_reconciled !== false
                    ? "Reconciled: source records = counted records (Pandas + SQL agree)"
                    : "Reconciliation warning: source and counted totals differ or contain duplicates"}
                </strong>
                <div className="mono" style={{ fontSize: 12, color: "var(--text-2)", marginTop: 2 }}>
                  {counts.successful_payments} SUCCESS + {counts.failed_payments} FAILED +{" "}
                  {counts.pending_payments} PENDING + {counts.reversed_payments} REVERSED ={" "}
                  {counts.total_transactions}
                </div>
              </div>
            </div>
            <span
              className={`badge ${
                counts.reconciled && counts.sql_reconciled !== false ? "badge-mint" : "badge-amber"
              }`}
            >
              {counts.reconciled && counts.sql_reconciled !== false
                ? "Verified match"
                : "Needs audit"}
            </span>
          </div>
        </>
      )}

      {/* Mini Forecast Strip */}
      <div className="forecast-strip">
        <div style={{ display: "flex", alignItems: "center", gap: 12 }}>
          <span className="kpi-icon-box violet">
            <Sparkles size={17} />
          </span>
          <div>
            <div className="caption" style={{ color: "#D4CEFF" }}>
              Next 7 Days Forecast (Model Estimate)
            </div>
            <div style={{ fontSize: 13, color: "var(--text-2)" }}>
              Projected successful UPI volume and settled INR value from trained time-series champions
            </div>
          </div>
        </div>

        {volumeForecastState.loading || amountForecastState.loading ? (
          <div className="skeleton" style={{ width: 220, height: 34 }} />
        ) : volumeForecastState.error || amountForecastState.error ? (
          <button type="button" className="btn btn-sm btn-secondary" onClick={onRetryForecasts}>
            Retry forecast
          </button>
        ) : (
          <div className="forecast-strip-metrics">
            <div>
              <div className="caption">7d Volume</div>
              <div className="mono tabular" style={{ fontSize: 18, fontWeight: 700, color: "var(--sky)" }}>
                {Math.round(next7Vol).toLocaleString("en-IN")} txns
              </div>
            </div>
            <div>
              <div className="caption">7d Amount</div>
              <div
                className="mono tabular"
                style={{ fontSize: 18, fontWeight: 700, color: "var(--mint)" }}
                title={formatFullInr(next7Amt)}
              >
                {formatInr(next7Amt)}
              </div>
            </div>
            <button
              type="button"
              className="btn btn-sm btn-violet"
              onClick={() => onNavigateTab("forecast")}
            >
              <TrendingUp size={14} /> Explore forecast <ArrowRight size={13} />
            </button>
          </div>
        )}
      </div>

      {/* Charts Grid */}
      <div className="grid-2">
        <div className="card">
          <div className="card-header">
            <div>
              <h3 className="section-title">Payment Status Breakdown</h3>
              <div style={{ fontSize: 12.5, color: "var(--text-2)" }}>
                Distribution across settled, failed, pending, and reversed records
              </div>
            </div>
          </div>
          {countsState.loading && !counts ? (
            <SkeletonBlock height={300} />
          ) : countsState.error && !counts ? (
            <SectionError message={countsState.error} onRetry={onRetryCounts} />
          ) : !counts || counts.total_transactions === 0 ? (
            <EmptyState title="No status data" description="Upload transactions to inspect status share." />
          ) : (
            <PlotlyChart
              unifiedHover={false}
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
                  hole: 0.62,
                  marker: {
                    colors: ["#2EE6A8", "#FF5470", "#FFB224", "#7C6CFF"],
                    line: { color: "#0D1424", width: 2 },
                  },
                  textinfo: "percent",
                  textfont: { color: "#EEF2FF", size: 12 },
                  hovertemplate: "%{label}: %{value:,} (%{percent})<extra></extra>",
                },
              ]}
              layout={{
                margin: { t: 16, r: 16, b: 36, l: 16 },
                showlegend: true,
                legend: {
                  orientation: "h",
                  y: -0.08,
                  x: 0.5,
                  xanchor: "center",
                  font: { color: "#A7B3CF", size: 11 },
                },
              }}
            />
          )}
        </div>

        <div className="card">
          <div className="card-header">
            <div>
              <h3 className="section-title">Top Merchant Categories by Volume</h3>
              <div style={{ fontSize: 12.5, color: "var(--text-2)" }}>
                Attempted INR spend across P2P and P2M categories
              </div>
            </div>
          </div>
          {countsState.loading && !counts ? (
            <SkeletonBlock height={300} />
          ) : countsState.error && !counts ? (
            <SectionError message={countsState.error} onRetry={onRetryCounts} />
          ) : categories.length === 0 ? (
            <EmptyState title="No category breakdown" description="No category data available." />
          ) : (
            <PlotlyChart
              unifiedHover={false}
              data={[
                {
                  y: categories.map((c) => c.category).reverse(),
                  x: categories.map((c) => c.total_amount).reverse(),
                  type: "bar",
                  orientation: "h",
                  marker: {
                    color: "rgba(56, 189, 248, 0.85)",
                    line: { color: "#38BDF8", width: 1 },
                  },
                  hovertemplate: "%{y}: ₹%{x:,.0f}<extra></extra>",
                },
              ]}
              layout={{
                margin: { t: 16, r: 20, b: 40, l: 120 },
                xaxis: { title: { text: "VOLUME (INR)" } },
                yaxis: { title: { text: "" } },
              }}
            />
          )}
        </div>
      </div>

      {/* Daily Settled Volume Area Chart */}
      <div className="card">
        <div className="card-header">
          <div>
            <h3 className="section-title">Daily Settled Volume Trend</h3>
            <div style={{ fontSize: 12.5, color: "var(--text-2)" }}>
              Daily settled INR volume across synthetic UPI activity
            </div>
          </div>
          {daily.length > 0 && (
            <span className="chip mono">
              {formatDisplayDate(daily[0].date)} — {formatDisplayDate(daily[daily.length - 1].date)}
            </span>
          )}
        </div>

        {summaryState.loading && !summary ? (
          <SkeletonBlock height={300} />
        ) : summaryState.error && !summary ? (
          <SectionError
            title="Unable to load daily summary"
            message={summaryState.error}
            onRetry={onRetrySummary}
          />
        ) : daily.length === 0 ? (
          <EmptyState
            title="No daily summary available"
            description="Upload a CSV batch to populate the settled volume time series."
          />
        ) : (
          <PlotlyChart
            data={[
              {
                x: daily.map((d) => d.date),
                y: daily.map((d) => d.settled_amount),
                customdata: daily.map((d) => [formatDisplayDate(d.date), d.successful_count]),
                type: "scatter",
                mode: "lines",
                name: "Settled Volume (₹)",
                line: { color: "#2EE6A8", width: 2.4 },
                fill: "tozeroy",
                fillcolor: "rgba(46, 230, 168, 0.14)",
                hovertemplate:
                  "<b>%{customdata[0]}</b><br>Settled: ₹%{y:,.0f}<br>Successful txns: %{customdata[1]:,}<extra></extra>",
              },
            ]}
            layout={{
              margin: { t: 16, r: 18, b: 42, l: 64 },
              xaxis: { title: { text: "DATE" } },
              yaxis: { title: { text: "SETTLED AMOUNT (INR)" } },
            }}
          />
        )}
      </div>
    </div>
  );
}
