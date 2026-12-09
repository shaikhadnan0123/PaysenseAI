"""End-to-end FastAPI integration tests covering all PaySense AI endpoints."""

from __future__ import annotations

from fastapi.testclient import TestClient

from api.main import create_app
from src.config import load_config
from src.models.fraud_model import train_fraud_models
from src.models.prediction_model import train_forecast_models


def test_api_endpoints_end_to_end(sample_upi_df, isolated_env):
    cfg = load_config()
    train_fraud_models(sample_upi_df, cfg=cfg, log_to_mlflow=True, save_artifacts=True)
    train_forecast_models(sample_upi_df, cfg=cfg, log_to_mlflow=True, save_artifacts=True)

    app = create_app()
    with TestClient(app) as client:
        # 1. Health
        r_health = client.get("/health")
        assert r_health.status_code == 200
        health = r_health.json()
        assert health["status"] == "ok"
        assert health["database_connected"] is True
        assert health["fraud_model_loaded"] is True
        assert health["forecast_model_loaded"] is True

        # 2. Upload CSV
        csv_bytes = sample_upi_df.head(60).to_csv(index=False).encode("utf-8")
        r_up = client.post(
            "/transactions/upload",
            files={"file": ("upi_batch.csv", csv_bytes, "text/csv")},
        )
        assert r_up.status_code == 200
        up_data = r_up.json()
        assert up_data["inserted_rows"] == 60
        assert up_data["counting_summary"]["reconciled"] is True

        # Reject PII CSV
        pii_csv = (
            "transaction_id,transaction_timestamp,sender_id,receiver_id,amount,transaction_type,payment_status,upi_pin\n"
            "TXN_PII,2026-12-01 10:00:00,USR_1,MER_1,100,P2M,SUCCESS,9999\n"
        ).encode("utf-8")
        r_pii = client.post(
            "/transactions/upload",
            files={"file": ("bad.csv", pii_csv, "text/csv")},
        )
        assert r_pii.status_code == 422

        # 3. Counting & Summary
        r_cnt = client.get("/transactions/count")
        assert r_cnt.status_code == 200
        assert r_cnt.json()["total_transactions"] == 60
        assert r_cnt.json()["sql_reconciled"] is True

        r_sum = client.get("/transactions/summary")
        assert r_sum.status_code == 200
        assert len(r_sum.json()["daily"]) >= 1

        # 4. Fraud Prediction & Alerts
        r_pred = client.post(
            "/fraud/predict",
            json={
                "amount": 25000,
                "transaction_type": "P2P",
                "is_new_device": 1,
                "is_new_receiver": 1,
                "transactions_last_5min": 6,
                "hour_of_day": 1,
                "sender_avg_amount": 1000,
            },
        )
        assert r_pred.status_code == 200
        pred = r_pred.json()
        assert pred["risk_level"] in {"MEDIUM", "HIGH"}
        assert pred["risk_score"] >= 36

        r_alerts = client.get("/fraud/alerts")
        assert r_alerts.status_code == 200
        alerts = r_alerts.json()
        assert len(alerts) >= 1

        alert_id = alerts[0]["id"]
        r_rev = client.post(
            f"/fraud/alerts/{alert_id}/review",
            json={"review_status": "CONFIRMED_FRAUD"},
        )
        assert r_rev.status_code == 200
        assert r_rev.json()["review_status"] == "CONFIRMED_FRAUD"

        # 5. Forecast endpoints
        r_vol = client.get("/forecast/volume?horizon=7")
        assert r_vol.status_code == 200
        assert len(r_vol.json()["predictions"]) == 7

        r_amt = client.get("/forecast/amount?horizon=7")
        assert r_amt.status_code == 200
        assert len(r_amt.json()["predictions"]) == 7

        # 6. MLflow & Drift endpoints
        r_ml = client.get("/mlflow/experiments")
        assert r_ml.status_code == 200
        assert len(r_ml.json()["fraud_runs"]) == 4

        r_dr = client.get("/monitoring/drift")
        assert r_dr.status_code == 200
        assert r_dr.json()["overall_status"] in {"HEALTHY", "WARNING", "DRIFT_ALERT"}
