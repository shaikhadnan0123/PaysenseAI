"""Tests for Fraud ML pipeline, Forecasting pipeline, Risk Scoring, Drift Monitor, and MLflow logging."""

from __future__ import annotations

import numpy as np

from src.config import load_config
from src.models.fraud_model import score_single_transaction, train_fraud_models
from src.models.mlflow_utils import get_registered_models_summary, list_experiment_runs
from src.models.prediction_model import predict_future_payments, train_forecast_models
from src.models.preprocessing import compute_transaction_risk_score
from src.monitoring.model_monitor import compute_psi


def test_fraud_pipeline_and_mlflow_tracking(sample_upi_df, isolated_env):
    cfg = load_config()
    out = train_fraud_models(sample_upi_df, cfg=cfg, log_to_mlflow=True, save_artifacts=True)

    assert out["champion_model"] in {"LogisticRegression", "RandomForest", "XGBoost"}
    assert len(out["results"]) == 4
    assert out["test_metrics"]["pr_auc"] > 0.35

    runs = list_experiment_runs(cfg["mlflow"]["fraud_experiment"], cfg=cfg)
    assert len(runs) == 4
    run_names = {r["run_name"] for r in runs}
    assert {"LogisticRegression", "RandomForest", "XGBoost", "IsolationForest"}.issubset(run_names)

    registered = get_registered_models_summary(cfg)
    fraud_reg = next(m for m in registered if m["name"] == cfg["mlflow"]["registered_fraud_model"])
    assert fraud_reg["latest_version"] is not None
    assert "champion" in fraud_reg["aliases"]

    # Score high-risk vs normal transactions
    bundle = out["bundle"]
    high_risk = score_single_transaction(
        bundle,
        {
            "amount": 35000,
            "transaction_type": "P2P",
            "device_type": "Web",
            "is_new_device": 1,
            "is_new_receiver": 1,
            "transactions_last_5min": 5,
            "hour_of_day": 2,
            "sender_avg_amount": 1200,
        },
        cfg=cfg,
    )
    low_risk = score_single_transaction(
        bundle,
        {
            "amount": 320,
            "transaction_type": "P2M",
            "device_type": "Android",
            "merchant_category": "Groceries",
            "is_new_device": 0,
            "is_new_receiver": 0,
            "transactions_last_5min": 0,
            "hour_of_day": 14,
            "sender_avg_amount": 550,
        },
        cfg=cfg,
    )
    assert high_risk["risk_score"] > low_risk["risk_score"]
    assert 0 <= low_risk["risk_score"] <= 100
    assert high_risk["risk_level"] in {"MEDIUM", "HIGH"}


def test_forecasting_pipeline_and_mlflow_tracking(sample_upi_df, isolated_env):
    cfg = load_config()
    out = train_forecast_models(sample_upi_df, cfg=cfg, log_to_mlflow=True, save_artifacts=True)

    assert out["volume_champion"] in {
        "MovingAverage7D",
        "SeasonalHoltWinters",
        "XGBoostRegressor",
        "LightGBMRegressor",
    }
    runs = list_experiment_runs(cfg["mlflow"]["forecast_experiment"], cfg=cfg)
    assert len(runs) >= 8

    fc_vol = predict_future_payments(out["bundle"], target="transaction_count", horizon_days=7)
    fc_amt = predict_future_payments(out["bundle"], target="total_amount", horizon_days=7)
    assert len(fc_vol["predictions"]) == 7
    assert len(fc_amt["predictions"]) == 7
    assert all(p["predicted_value"] >= 0 for p in fc_vol["predictions"])
    assert all(p["predicted_value"] >= 0 for p in fc_amt["predictions"])


def test_psi_drift_detection():
    rng = np.random.default_rng(7)
    ref = rng.normal(1000, 200, size=500)
    same = rng.normal(1000, 200, size=500)
    shifted = rng.normal(3500, 400, size=500)

    assert compute_psi(ref, same) < 0.10
    assert compute_psi(ref, shifted) > 0.25


def test_velocity_indicator_requires_at_least_3_in_5min():
    for low_cnt in (0, 1):
        res_low = compute_transaction_risk_score(
            fraud_probability=0.5,
            features_row={
                "amount": 5000,
                "amount_diff_ratio": 1.2,
                "txns_last_5min": low_cnt,
                "txns_last_1h": 7,  # even with elevated hourly count, 5-min rapid msg must not fire
                "transaction_type": "P2P",
            },
        )
        assert not any(
            "Multiple rapid transactions in short window" in ind
            for ind in res_low["risk_indicators"]
        )

    for high_cnt in (3, 8):
        res_high = compute_transaction_risk_score(
            fraud_probability=0.5,
            features_row={
                "amount": 5000,
                "amount_diff_ratio": 1.2,
                "txns_last_5min": high_cnt,
                "txns_last_1h": high_cnt,
                "transaction_type": "P2P",
            },
        )
        assert (
            f"Multiple rapid transactions in short window ({high_cnt} in 5 min)"
            in res_high["risk_indicators"]
        )
