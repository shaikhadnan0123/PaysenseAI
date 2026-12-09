import { useCallback, useEffect, useState } from "react";
import { Activity, BarChart3, RefreshCw, ShieldAlert, TrendingUp, Upload } from "lucide-react";
import { api } from "./api/client";
import OverviewCards from "./components/OverviewCards";
import VolumeForecastChart from "./components/VolumeForecastChart";
import FraudAnalyzer from "./components/FraudAnalyzer";
import CsvUploader from "./components/CsvUploader";
import MlopsMonitor from "./components/MlopsMonitor";

const TABS = [
  { id: "overview", label: "Overview & Counting", icon: BarChart3 },
  { id: "forecast", label: "Payment Forecasting", icon: TrendingUp },
  { id: "fraud", label: "Fraud Risk & Alerts", icon: ShieldAlert },
  { id: "upload", label: "Upload & Quality", icon: Upload },
  { id: "mlops", label: "MLflow & Drift Monitor", icon: Activity },
];

export default function App() {
  const [activeTab, setActiveTab] = useState("overview");
  const [horizon, setHorizon] = useState(7);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState("");

  const [health, setHealth] = useState(null);
  const [counts, setCounts] = useState(null);
  const [summary, setSummary] = useState(null);
  const [volumeForecast, setVolumeForecast] = useState(null);
  const [amountForecast, setAmountForecast] = useState(null);
  const [alerts, setAlerts] = useState([]);
  const [mlflowData, setMlflowData] = useState(null);
  const [driftReport, setDriftReport] = useState(null);

  const loadAll = useCallback(async (selectedHorizon = horizon) => {
    setLoading(true);
    setError("");
    try {
      const [h, c, s, vf, af, al, ml, dr] = await Promise.all([
        api.getHealth(),
        api.getCounts(),
        api.getSummary(),
        api.getVolumeForecast(selectedHorizon),
        api.getAmountForecast(selectedHorizon),
        api.getFraudAlerts(50),
        api.getMlflowOverview(),
        api.getDriftReport(),
      ]);
      setHealth(h);
      setCounts(c);
      setSummary(s);
      setVolumeForecast(vf);
      setAmountForecast(af);
      setAlerts(al);
      setMlflowData(ml);
      setDriftReport(dr);
    } catch (err) {
      setError(err.message || "Unable to connect to PaySense AI FastAPI backend.");
    } finally {
      setLoading(false);
    }
  }, [horizon]);

  useEffect(() => {
    loadAll(horizon);
  }, [horizon, loadAll]);

  return (
    <div className="app-shell">
      <header className="topbar">
        <div className="brand">
          <div className="brand-badge">₹</div>
          <div>
            <h1>PaySense AI</h1>
            <p>UPI Payment Counting, Forecasting, Fraud Risk Scoring & MLflow Platform</p>
          </div>
        </div>

        <div className="status-pills">
          <span className={`pill ${health?.status === "ok" ? "ok" : "bad"}`}>
            API: {health?.status === "ok" ? "Online" : "Offline"}
          </span>
          <span className={`pill ${health?.fraud_model_loaded ? "ok" : "warn"}`}>
            Fraud Model: {health?.fraud_model_loaded ? "Loaded" : "Pending"}
          </span>
          <span className={`pill ${health?.forecast_model_loaded ? "ok" : "warn"}`}>
            Forecast Model: {health?.forecast_model_loaded ? "Loaded" : "Pending"}
          </span>
          <button className="btn btn-sm btn-secondary" onClick={() => loadAll(horizon)} disabled={loading}>
            <RefreshCw size={14} /> Refresh
          </button>
        </div>
      </header>

      <nav className="tabs">
        {TABS.map((t) => {
          const Icon = t.icon;
          return (
            <button
              key={t.id}
              className={`tab-btn ${activeTab === t.id ? "active" : ""}`}
              onClick={() => setActiveTab(t.id)}
            >
              <Icon size={16} />
              {t.label}
            </button>
          );
        })}
      </nav>

      {error && <div className="error-box">{error}</div>}

      {activeTab === "overview" && (
        <OverviewCards
          counts={counts}
          summary={summary}
          volumeForecast={volumeForecast}
          amountForecast={amountForecast}
          alerts={alerts}
        />
      )}

      {activeTab === "forecast" && (
        <VolumeForecastChart
          horizon={horizon}
          onHorizonChange={setHorizon}
          volumeForecast={volumeForecast}
          amountForecast={amountForecast}
        />
      )}

      {activeTab === "fraud" && <FraudAnalyzer alerts={alerts} onRefresh={() => loadAll(horizon)} />}

      {activeTab === "upload" && <CsvUploader onUploadComplete={() => loadAll(horizon)} />}

      {activeTab === "mlops" && (
        <MlopsMonitor mlflowData={mlflowData} driftReport={driftReport} health={health} />
      )}
    </div>
  );
}
