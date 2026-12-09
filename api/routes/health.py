"""Health check and MLflow observability routes."""

from __future__ import annotations

import time
from typing import Any

from fastapi import APIRouter, Depends, Request
from sqlalchemy import text
from sqlalchemy.orm import Session

from api.database import get_db
from api.schemas.transaction import HealthResponse
from src.config import get_mlflow_tracking_uri, load_config
from src.models.mlflow_utils import get_registered_models_summary, list_experiment_runs

router = APIRouter(tags=["Health & MLOps"])


@router.get("/health", response_model=HealthResponse)
def health_check(request: Request, db: Session = Depends(get_db)) -> HealthResponse:
    """Return service readiness, DB connectivity, loaded models, and latency stats."""
    db_ok = False
    try:
        db.execute(text("SELECT 1"))
        db_ok = True
    except Exception:
        db_ok = False

    state = request.app.state
    uptime = round(time.time() - getattr(state, "start_time", time.time()), 2)
    tracker = getattr(state, "latency_tracker", None)
    latency_metrics = tracker.summary() if tracker else {}

    return HealthResponse(
        status="ok" if db_ok else "degraded",
        version=load_config()["project"]["version"],
        database_connected=db_ok,
        fraud_model_loaded=getattr(state, "fraud_bundle", None) is not None,
        forecast_model_loaded=getattr(state, "forecast_bundle", None) is not None,
        mlflow_tracking_uri=get_mlflow_tracking_uri(),
        uptime_seconds=uptime,
        latency_metrics=latency_metrics,
    )


@router.get("/mlflow/experiments")
def get_mlflow_experiments() -> dict[str, Any]:
    """Expose MLflow experiment runs and Model Registry champion versions for the UI."""
    cfg = load_config()
    return {
        "tracking_uri": get_mlflow_tracking_uri(cfg),
        "fraud_experiment": cfg["mlflow"]["fraud_experiment"],
        "forecast_experiment": cfg["mlflow"]["forecast_experiment"],
        "fraud_runs": list_experiment_runs(cfg["mlflow"]["fraud_experiment"], limit=15, cfg=cfg),
        "forecast_runs": list_experiment_runs(cfg["mlflow"]["forecast_experiment"], limit=20, cfg=cfg),
        "registered_models": get_registered_models_summary(cfg),
    }
