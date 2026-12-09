# PaySense AI — UPI Payment Detection, Counting, Prediction & Fraud Intelligence

PaySense AI is an end-to-end Machine Learning Engineering platform built for **UPI transaction analytics**, combining deterministic payment reconciliation, chronological time-series payment forecasting, imbalanced fraud detection, calibrated transaction risk scoring, **MLflow experiment tracking & model registry**, FastAPI serving, PostgreSQL/SQLite persistence, and a React + Plotly dashboard.

> **Important Scope & Privacy Note**: PaySense AI analyzes uploaded CSV batches and permitted transaction feeds. It never scrapes live PhonePe/Google Pay/bank accounts, and PII guardrails reject raw UPI PINs, OTPs, passwords, or unmasked UPI handles (`@okaxis`, `@ybl`, etc.).

---

## System Architecture

```mermaid
flowchart LR
    Ingest["Data Ingestion\n(CSV Upload · Synthetic Generator · Adapters)"]
    Validate["Validation & PII Guardrails\n(Pydantic · Data Quality Score)"]
    Features["Point-in-Time Feature Engineering\n(Velocity · Sender Baseline · Calendar Lags)"]
    Count["Model B1: Payment Counting\n(Pandas + SQL Reconciliation)"]
    Forecast["Model B2: Payment Forecasting\n(MA7 · Holt-Winters · XGBoost · LightGBM)"]
    Fraud["Models A & C: Fraud & Risk Scoring\n(LogReg · RF · XGBoost · IsoForest + Platt)"]
    MLflow["MLflow Tracking & Model Registry\n(Experiments · Plots · Champion Alias)"]
    API["FastAPI Serving + SQLAlchemy\n(PostgreSQL / SQLite)"]
    UI["React + Vite + Plotly Dashboard\n(Analytics · Forecast · Alerts · Drift)"]

    Ingest --> Validate --> Features
    Validate --> Count --> API
    Features --> Forecast --> MLflow
    Features --> Fraud --> MLflow
    MLflow --> API --> UI
```

---

## Key Modules Implemented

1. **Data Ingestion, Adapters & PII Validation (`src/data/`)**
   - Synthetic UPI generator (`synthetic_generator.py`) modeling realistic Indian UPI day-of-week & payday seasonality, P2P/P2M mixes, device changes, and multi-mode fraud rings.
   - Ingestion adapters (`ingestion.py`) supporting PaySense UPI CSV, Kaggle Indian Banking 2019–2024, and PaySim (benchmarking only).
   - Data quality scorecard & PII guardrail checks (`validation.py`).

2. **Leakage-Free Feature Engineering (`src/features/feature_engineering.py`)**
   - Strictly causal point-in-time behavioral features (`txns_last_5min`, `txns_last_1h`, `amount_last_1h`, `sender_avg_amount`, `amount_diff_ratio`, `new_beneficiaries_24h`).
   - Causal time-series lag, rolling mean/std, payday-window, weekend, and Indian fixed holiday indicators.

3. **Payment Counting & SQL Reconciliation (`src/analytics/payment_counting.py`)**
   - Counts `SUCCESS`, `FAILED`, `PENDING`, `REVERSED`, P2P/P2M splits, settled vs attempted INR volume, and verifies exact source-record reconciliation via both Pandas and SQL.

4. **Fraud Detection, Calibration & Risk Scoring (`src/models/fraud_model.py`, `src/models/preprocessing.py`)**
   - Compares **Logistic Regression**, **Random Forest**, **XGBoost**, and **Isolation Forest** on chronological train/validation/test splits.
   - Platt sigmoid calibration on validation probabilities, F1 threshold tuning, and blended 0–100 risk scoring with explainable risk indicators.

5. **Payment Volume & Amount Forecasting (`src/models/prediction_model.py`)**
   - Compares **7-Day Moving Average**, **Seasonal Holt-Winters**, **XGBoost Regressor**, and **LightGBM Regressor** on chronological holdout days using MAE, RMSE, and MAPE.

6. **MLflow Experiment Tracking & Model Registry (`src/models/mlflow_utils.py`)**
   - Tracks all fraud and forecasting candidate runs (`PaySense-UPI-Fraud-Detection`, `PaySense-UPI-Payment-Forecasting`), diagnostic matplotlib artifacts, model signatures, and registers winning models under `"champion"` aliases (`paysense_upi_fraud_detector`, `paysense_upi_volume_forecaster`, `paysense_upi_amount_forecaster`).

7. **Monitoring & Drift (`src/monitoring/model_monitor.py`)**
   - Population Stability Index (PSI), Kolmogorov-Smirnov (KS) tests, and rolling API latency/error metrics.

---

## Quickstart (Local Development)

### 1. Install Dependencies
```bash
python -m pip install -r requirements.txt
cd frontend && npm install && cd ..
```

### 2. Generate Data, Train Models & Log Experiments to MLflow
```bash
python scripts/run_pipeline.py
```
Launch the MLflow UI to inspect runs, comparison metrics, plots, and registered champion models:
```bash
mlflow ui --backend-store-uri sqlite:///./mlflow.db --port 5000
```

### 3. Run the FastAPI Backend & React Dashboard
```bash
# Terminal 1: FastAPI
uvicorn api.main:app --reload --port 8000

# Terminal 2: React + Vite Dashboard
cd frontend && npm run dev
```
Open `http://localhost:5173` for the dashboard and `http://127.0.0.1:8000/docs` for Swagger API docs.

### 4. Run Automated Tests
```bash
pytest
```

---

## API Endpoints

| Endpoint | Method | Purpose |
|---|---|---|
| `/health` | `GET` | Service readiness, DB connectivity, loaded models, latency stats |
| `/mlflow/experiments` | `GET` | Live MLflow runs and registered champion versions |
| `/transactions/upload` | `POST` | Upload UPI CSV, run data quality & PII checks, persist & score |
| `/transactions/count` | `GET` | Payment counts, status breakdown, and SQL reconciliation |
| `/transactions/summary` | `GET` | Daily and monthly settled payment summaries |
| `/fraud/predict` | `POST` | Calibrated fraud probability, 0–100 risk score, and indicators |
| `/fraud/alerts` | `GET` | View flagged suspicious transactions |
| `/fraud/alerts/{id}/review` | `POST` | Update analyst review status (`CONFIRMED_FRAUD` / `FALSE_POSITIVE`) |
| `/forecast/volume` | `GET` | Multi-day daily transaction count forecast |
| `/forecast/amount` | `GET` | Multi-day daily settled INR amount forecast |
| `/monitoring/drift` | `GET` | PSI and KS-test feature drift report |

---

## Deployment Plan

- **Docker Compose (Full Stack)**: `docker compose up --build` starts PostgreSQL 16, MLflow Server, FastAPI API, and Nginx-served React frontend.
- **Managed Cloud (Simple Production)**:
  - **Backend + PostgreSQL**: Deploy `Dockerfile` and managed PostgreSQL using `render.yaml` on Render.
  - **Frontend**: Deploy `frontend/` to Vercel with `VITE_API_BASE_URL` pointing to the Render API URL.
  - **CI/CD**: `.github/workflows/ci.yml` executes pipeline smoke training, `pytest`, frontend Vite build, and Docker image verification on every push.
