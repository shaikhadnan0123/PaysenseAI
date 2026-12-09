"""FastAPI application entrypoint for PaySense AI."""

from __future__ import annotations

from contextlib import asynccontextmanager
import json
import logging
import os
import time
from typing import AsyncGenerator

from fastapi import FastAPI, Request
from fastapi.middleware.cors import CORSMiddleware
import pandas as pd

from api.database import FraudAlert, SessionLocal, TransactionRecord, init_db
from api.routes import forecast, fraud, health, monitoring, transactions
from src.config import load_config, resolve_path
from src.data.ingestion import load_transactions
from src.models.fraud_model import load_fraud_bundle, score_transactions_batch
from src.models.prediction_model import load_forecast_bundle
from src.monitoring.model_monitor import LatencyTracker

logger = logging.getLogger(__name__)


def _load_artifacts_into_state(app: FastAPI) -> None:
    cfg = load_config()
    try:
        app.state.fraud_bundle = load_fraud_bundle()
    except FileNotFoundError:
        app.state.fraud_bundle = None

    try:
        app.state.forecast_bundle = load_forecast_bundle()
    except FileNotFoundError:
        app.state.forecast_bundle = None

    ref_path = resolve_path(cfg["paths"]["reference_stats_artifact"])
    if ref_path.exists():
        with open(ref_path, "r", encoding="utf-8") as fh:
            app.state.reference_stats = json.load(fh)
    else:
        app.state.reference_stats = None


def _seed_initial_data_if_empty(app: FastAPI) -> None:
    """Populate database from synthetic CSV on initial boot if DB is empty."""
    cfg = load_config()
    synthetic_path = resolve_path(cfg["paths"]["synthetic_data"])
    if not synthetic_path.exists():
        return

    db = SessionLocal()
    try:
        existing_count = db.query(TransactionRecord).count()
        if existing_count > 0:
            return

        cleaned_df, report = load_transactions(synthetic_path, source_type="upi")
        if not report.passed or cleaned_df.empty:
            return

        fraud_bundle = getattr(app.state, "fraud_bundle", None)
        if fraud_bundle is not None:
            scored_df = score_transactions_batch(fraud_bundle, cleaned_df)
        else:
            scored_df = cleaned_df.copy()
            scored_df["fraud_probability"] = None
            scored_df["risk_score"] = None
            scored_df["risk_level"] = None
            scored_df["recommendation"] = None
            scored_df["risk_indicators"] = [[] for _ in range(len(scored_df))]

        txns: list[TransactionRecord] = []
        alerts: list[FraudAlert] = []
        for _, row in scored_df.iterrows():
            prob_val = None if pd.isna(row.get("fraud_probability")) else float(row["fraud_probability"])
            score_val = None if pd.isna(row.get("risk_score")) else int(row["risk_score"])
            level_val = None if row.get("risk_level") is None else str(row["risk_level"])
            rec_val = None if row.get("recommendation") is None else str(row["recommendation"])

            txns.append(
                TransactionRecord(
                    transaction_id=str(row["transaction_id"]),
                    transaction_timestamp=pd.to_datetime(row["transaction_timestamp"]).to_pydatetime(),
                    sender_id=str(row["sender_id"]),
                    receiver_id=str(row["receiver_id"]),
                    amount=float(row["amount"]),
                    transaction_type=str(row["transaction_type"]),
                    payment_status=str(row["payment_status"]),
                    device_type=str(row.get("device_type", "Android")),
                    merchant_category=str(row.get("merchant_category", "Peer Transfer")),
                    is_new_device=int(row.get("is_new_device", 0)),
                    is_new_receiver=int(row.get("is_new_receiver", 0)),
                    transaction_velocity=int(row.get("transaction_velocity", 0)),
                    is_fraud=int(row["is_fraud"]) if "is_fraud" in row and pd.notna(row["is_fraud"]) else None,
                    fraud_probability=prob_val,
                    risk_score=score_val,
                    risk_level=level_val,
                    recommendation=rec_val,
                )
            )
            if level_val == "HIGH" and len(alerts) < 100:
                alerts.append(
                    FraudAlert(
                        transaction_id=str(row["transaction_id"]),
                        sender_id=str(row["sender_id"]),
                        receiver_id=str(row["receiver_id"]),
                        amount=float(row["amount"]),
                        transaction_type=str(row["transaction_type"]),
                        fraud_probability=prob_val or 0.0,
                        risk_score=score_val or 0,
                        risk_level=level_val,
                        recommendation=rec_val or "MANUAL_REVIEW",
                        risk_indicators_json=json.dumps(row.get("risk_indicators", [])),
                        review_status="OPEN",
                        created_at=pd.to_datetime(row["transaction_timestamp"]).to_pydatetime(),
                    )
                )

        db.bulk_save_objects(txns)
        if alerts:
            db.bulk_save_objects(alerts)
        db.commit()
        logger.info("Seeded %d synthetic UPI transactions and %d initial alerts.", len(txns), len(alerts))
    finally:
        db.close()


@asynccontextmanager
async def lifespan(app: FastAPI) -> AsyncGenerator[None, None]:
    """Initialize DB tables, load trained ML bundles, and track latency."""
    app.state.start_time = time.time()
    app.state.latency_tracker = LatencyTracker()
    init_db()
    _load_artifacts_into_state(app)
    if os.getenv("PAYSENSE_SKIP_AUTO_SEED", "0") != "1":
        _seed_initial_data_if_empty(app)
    yield


def create_app() -> FastAPI:
    cfg = load_config()
    application = FastAPI(
        title=cfg["project"]["name"],
        description="UPI Payment Detection, Counting, Forecasting, Fraud Risk Scoring & MLflow API",
        version=cfg["project"]["version"],
        lifespan=lifespan,
    )

    cors_raw = os.getenv(
        "PAYSENSE_CORS_ORIGINS",
        "http://localhost:5173,http://127.0.0.1:5173,http://localhost:3000",
    )
    allow_origins = [o.strip() for o in cors_raw.split(",") if o.strip()]

    application.add_middleware(
        CORSMiddleware,
        allow_origins=allow_origins,
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )

    @application.middleware("http")
    async def latency_middleware(request: Request, call_next):
        start = time.perf_counter()
        is_error = False
        try:
            response = await call_next(request)
            is_error = response.status_code >= 500
            return response
        except Exception:
            is_error = True
            raise
        finally:
            elapsed_ms = (time.perf_counter() - start) * 1000.0
            tracker = getattr(request.app.state, "latency_tracker", None)
            if tracker is not None:
                tracker.record(elapsed_ms, is_error=is_error)

    application.include_router(health.router)
    application.include_router(transactions.router)
    application.include_router(fraud.router)
    application.include_router(forecast.router)
    application.include_router(monitoring.router)
    return application


app = create_app()
