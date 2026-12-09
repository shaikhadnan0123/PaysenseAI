import { useCallback, useEffect, useState } from "react";
import {
  Activity,
  AlertTriangle,
  BarChart3,
  RefreshCw,
  ShieldAlert,
  TrendingUp,
  Upload,
} from "lucide-react";
import { api } from "./api/client";
import OverviewCards from "./components/OverviewCards";
import VolumeForecastChart from "./components/VolumeForecastChart";
import FraudAnalyzer from "./components/FraudAnalyzer";
import CsvUploader from "./components/CsvUploader";
import MlopsMonitor from "./components/MlopsMonitor";
import { ToastContainer } from "./components/UiPrimitives";

const TABS = [
  {
    id: "overview",
    label: "Overview & Counting",
    title: "Overview & Payment Counting",
    description:
      "Deterministic payment status counts, Pandas/SQL reconciliation, and settled INR volume trends.",
    icon: BarChart3,
  },
  {
    id: "forecast",
    label: "Payment Forecasting",
    title: "Payment Volume & Amount Forecasting",
    description:
      "Chronological multi-day projections comparing Moving Average, Seasonal Holt-Winters, XGBoost, and LightGBM.",
    icon: TrendingUp,
  },
  {
    id: "fraud",
    label: "Fraud Risk & Alerts",
    title: "Fraud Risk Scoring & Alert Review",
    description:
      "Calibrated 0–100 transaction risk estimates with behavioral indicators and analyst triage.",
    icon: ShieldAlert,
  },
  {
    id: "upload",
    label: "Upload & Quality",
    title: "CSV Ingestion & Data Quality",
    description:
      "Validate uploaded CSV batches against schema rules and PII guardrails before persistence.",
    icon: Upload,
  },
  {
    id: "mlops",
    label: "MLflow & Drift",
    title: "MLflow Experiments & Drift Monitor",
    description:
      "Registered champion models, experiment metrics, PSI/KS feature drift, and API latency telemetry.",
    icon: Activity,
  },
];

const VALID_TAB_IDS = new Set(TABS.map((t) => t.id));

function readTabFromHash() {
  if (typeof window === "undefined") return "overview";
  const hash = window.location.hash.replace(/^#/, "").trim();
  return VALID_TAB_IDS.has(hash) ? hash : "overview";
}

function initialSlice(loading = true) {
  return { data: null, loading, error: "" };
}

export default function App() {
  const [activeTab, setActiveTab] = useState(readTabFromHash);
  const [horizon, setHorizon] = useState(7);
  const [riskFilter, setRiskFilter] = useState("");
  const [lastRefreshed, setLastRefreshed] = useState(null);
  const [toasts, setToasts] = useState([]);

  const [healthState, setHealthState] = useState(initialSlice);
  const [countsState, setCountsState] = useState(initialSlice);
  const [summaryState, setSummaryState] = useState(initialSlice);
  const [volumeForecastState, setVolumeForecastState] = useState(initialSlice);
  const [amountForecastState, setAmountForecastState] = useState(initialSlice);
  const [alertsState, setAlertsState] = useState(initialSlice);
  const [mlflowState, setMlflowState] = useState(initialSlice);
  const [driftState, setDriftState] = useState(initialSlice);

  const addToast = useCallback((message, tone = "mint") => {
    const id = `${Date.now()}_${Math.random().toString(36).slice(2, 7)}`;
    setToasts((prev) => [...prev, { id, message, tone }]);
    setTimeout(() => {
      setToasts((prev) => prev.filter((item) => item.id !== id));
    }, 3600);
  }, []);

  const dismissToast = useCallback((id) => {
    setToasts((prev) => prev.filter((item) => item.id !== id));
  }, []);

  const fetchSlice = useCallback(async (setter, fn) => {
    setter((prev) => ({ ...prev, loading: true, error: "" }));
    try {
      const data = await fn();
      setter({ data, loading: false, error: "" });
      return data;
    } catch (err) {
      setter((prev) => ({
        ...prev,
        loading: false,
        error: err?.message || "Request failed",
      }));
      return null;
    }
  }, []);

  const refreshHealth = useCallback(() => fetchSlice(setHealthState, api.getHealth), [fetchSlice]);
  const refreshCounts = useCallback(() => fetchSlice(setCountsState, api.getCounts), [fetchSlice]);
  const refreshSummary = useCallback(() => fetchSlice(setSummaryState, api.getSummary), [fetchSlice]);
  const refreshVolumeForecast = useCallback(
    (h = horizon) => fetchSlice(setVolumeForecastState, () => api.getVolumeForecast(h)),
    [fetchSlice, horizon]
  );
  const refreshAmountForecast = useCallback(
    (h = horizon) => fetchSlice(setAmountForecastState, () => api.getAmountForecast(h)),
    [fetchSlice, horizon]
  );
  const refreshAlerts = useCallback(
    (level = riskFilter) => fetchSlice(setAlertsState, () => api.getFraudAlerts(50, level)),
    [fetchSlice, riskFilter]
  );
  const refreshMlflow = useCallback(
    () => fetchSlice(setMlflowState, api.getMlflowOverview),
    [fetchSlice]
  );
  const refreshDrift = useCallback(
    () => fetchSlice(setDriftState, api.getDriftReport),
    [fetchSlice]
  );

  const refreshAll = useCallback(
    async (showToast = false) => {
      await Promise.allSettled([
        refreshHealth(),
        refreshCounts(),
        refreshSummary(),
        refreshVolumeForecast(horizon),
        refreshAmountForecast(horizon),
        refreshAlerts(riskFilter),
        refreshMlflow(),
        refreshDrift(),
      ]);
      setLastRefreshed(new Date());
      if (showToast) addToast("Dashboard refreshed.", "mint");
    },
    [
      refreshHealth,
      refreshCounts,
      refreshSummary,
      refreshVolumeForecast,
      refreshAmountForecast,
      refreshAlerts,
      refreshMlflow,
      refreshDrift,
      horizon,
      riskFilter,
      addToast,
    ]
  );

  useEffect(() => {
    refreshAll(false);
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, []);

  // Sync active tab with URL hash
  useEffect(() => {
    const onHashChange = () => setActiveTab(readTabFromHash());
    window.addEventListener("hashchange", onHashChange);
    return () => window.removeEventListener("hashchange", onHashChange);
  }, []);

  function navigateTab(tabId) {
    if (!VALID_TAB_IDS.has(tabId)) return;
    setActiveTab(tabId);
    if (window.location.hash !== `#${tabId}`) {
      window.location.hash = `#${tabId}`;
    }
  }

  function handleHorizonChange(nextHorizon) {
    setHorizon(nextHorizon);
    refreshVolumeForecast(nextHorizon);
    refreshAmountForecast(nextHorizon);
  }

  function handleFilterChange(nextRiskLevel) {
    setRiskFilter(nextRiskLevel);
    refreshAlerts(nextRiskLevel);
  }

  function handleOptimisticReview(alertId, nextStatus) {
    const previous = alertsState.data;
    setAlertsState((prev) => ({
      ...prev,
      data: (prev.data || []).map((item) =>
        item.id === alertId ? { ...item, review_status: nextStatus } : item
      ),
    }));
    return () => setAlertsState((prev) => ({ ...prev, data: previous }));
  }

  const activeMeta = TABS.find((t) => t.id === activeTab) || TABS[0];
  const health = healthState.data;
  const backendOffline = Boolean(healthState.error) && !healthState.loading;
  const anyRefreshing =
    healthState.loading ||
    countsState.loading ||
    summaryState.loading ||
    volumeForecastState.loading ||
    amountForecastState.loading;

  return (
    <>
      {backendOffline && (
        <div className="offline-banner" role="alert">
          <div className="offline-banner-left">
            <AlertTriangle size={15} color="#FF5470" />
            <span>Backend offline — start FastAPI on :8000</span>
          </div>
          <button type="button" className="btn btn-sm btn-secondary" onClick={() => refreshAll(true)}>
            <RefreshCw size={12} /> Reconnect
          </button>
        </div>
      )}

      <div className="layout-shell">
        <aside className="sidebar" aria-label="Primary navigation">
          <div>
            <div className="sidebar-top-row">
              <div className="brand-lockup">
                <div className="brand-mark" aria-hidden="true">
                  ₹
                </div>
                <div>
                  <h1 className="brand-title">PaySense AI</h1>
                  <p className="brand-sub">UPI Analytics & ML Platform</p>
                </div>
              </div>
            </div>

            <nav className="nav-list" role="tablist" aria-label="Dashboard sections">
              {TABS.map((tab) => {
                const Icon = tab.icon;
                const isActive = activeTab === tab.id;
                return (
                  <button
                    key={tab.id}
                    type="button"
                    role="tab"
                    aria-selected={isActive}
                    className={`nav-item ${isActive ? "active" : ""}`}
                    onClick={() => navigateTab(tab.id)}
                  >
                    <Icon size={17} />
                    <span>{tab.label}</span>
                  </button>
                );
              })}
            </nav>
          </div>

          <div className="sidebar-footer">
            <div className="status-row">
              <span>FastAPI Backend</span>
              <span className="status-dot-wrap">
                <span className={`dot ${health?.status === "ok" ? "mint" : "rose"}`} />
                <span>{health?.status === "ok" ? "Online" : "Offline"}</span>
              </span>
            </div>
            <div className="status-row">
              <span>Fraud Model</span>
              <span className="status-dot-wrap">
                <span className={`dot ${health?.fraud_model_loaded ? "mint" : "amber"}`} />
                <span>{health?.fraud_model_loaded ? "Ready" : "Pending"}</span>
              </span>
            </div>
            <div className="status-row">
              <span>Forecast Model</span>
              <span className="status-dot-wrap">
                <span className={`dot ${health?.forecast_model_loaded ? "mint" : "amber"}`} />
                <span>{health?.forecast_model_loaded ? "Ready" : "Pending"}</span>
              </span>
            </div>
            <p className="scope-note">
              Analyzes uploaded CSV batches. Never accesses live PhonePe/Google Pay/bank accounts.
            </p>
          </div>
        </aside>

        <main className="main-area">
          <header className="page-header">
            <div>
              <h2 className="page-title">{activeMeta.title}</h2>
              <p className="page-desc">{activeMeta.description}</p>
            </div>

            <div className="header-actions">
              <span className="chip chip-demo">Synthetic demo data</span>
              {lastRefreshed && (
                <span className="chip mono" title="Last refreshed time">
                  {lastRefreshed.toLocaleTimeString([], {
                    hour: "2-digit",
                    minute: "2-digit",
                    second: "2-digit",
                  })}
                </span>
              )}
              <button
                type="button"
                className="btn btn-sm btn-secondary"
                onClick={() => refreshAll(true)}
                disabled={anyRefreshing}
                aria-label="Refresh dashboard data"
              >
                <RefreshCw size={13} /> Refresh
              </button>
            </div>
          </header>

          {activeTab === "overview" && (
            <OverviewCards
              countsState={countsState}
              summaryState={summaryState}
              volumeForecastState={volumeForecastState}
              amountForecastState={amountForecastState}
              onNavigateTab={navigateTab}
              onRetryCounts={refreshCounts}
              onRetrySummary={refreshSummary}
              onRetryForecasts={() => {
                refreshVolumeForecast(horizon);
                refreshAmountForecast(horizon);
              }}
            />
          )}

          {activeTab === "forecast" && (
            <VolumeForecastChart
              horizon={horizon}
              onHorizonChange={handleHorizonChange}
              volumeState={volumeForecastState}
              amountState={amountForecastState}
              onRetryVolume={() => refreshVolumeForecast(horizon)}
              onRetryAmount={() => refreshAmountForecast(horizon)}
            />
          )}

          {activeTab === "fraud" && (
            <FraudAnalyzer
              alertsState={alertsState}
              riskFilter={riskFilter}
              onFilterChange={handleFilterChange}
              onRefreshAlerts={() => refreshAlerts(riskFilter)}
              onOptimisticReview={handleOptimisticReview}
              addToast={addToast}
            />
          )}

          {activeTab === "upload" && (
            <CsvUploader
              onUploadSuccess={() => {
                refreshCounts();
                refreshSummary();
                refreshAlerts(riskFilter);
                refreshDrift();
              }}
              addToast={addToast}
            />
          )}

          {activeTab === "mlops" && (
            <MlopsMonitor
              mlflowState={mlflowState}
              driftState={driftState}
              healthState={healthState}
              onRetryMlflow={refreshMlflow}
              onRetryDrift={refreshDrift}
              onRetryHealth={refreshHealth}
              addToast={addToast}
            />
          )}

          <footer className="app-footer">
            <span>
              PaySense AI — synthetic demo data · FastAPI + React + MLflow · Built by Shaikh Adnan
            </span>
            <a
              href="https://github.com/shaikhadnan0123/PaysenseAI"
              target="_blank"
              rel="noreferrer"
            >
              github.com/shaikhadnan0123/PaysenseAI
            </a>
          </footer>
        </main>
      </div>

      <ToastContainer toasts={toasts} onDismiss={dismissToast} />
    </>
  );
}
