"""Payment volume & amount forecasting routes (Model B Part 2)."""

from __future__ import annotations

from typing import Any

from fastapi import APIRouter, HTTPException, Query, Request

from src.models.prediction_model import predict_future_payments

router = APIRouter(prefix="/forecast", tags=["Payment Forecasting"])


@router.get("/volume")
def forecast_volume(
    request: Request,
    horizon: int = Query(default=7, ge=1, le=60),
) -> dict[str, Any]:
    """Predict future daily successful UPI transaction counts."""
    forecast_bundle = getattr(request.app.state, "forecast_bundle", None)
    if forecast_bundle is None:
        raise HTTPException(
            status_code=503,
            detail="Forecasting model is not loaded. Run `python scripts/run_pipeline.py` first.",
        )
    return predict_future_payments(forecast_bundle, target="transaction_count", horizon_days=horizon)


@router.get("/amount")
def forecast_amount(
    request: Request,
    horizon: int = Query(default=7, ge=1, le=60),
) -> dict[str, Any]:
    """Predict future daily successful UPI transaction values (INR)."""
    forecast_bundle = getattr(request.app.state, "forecast_bundle", None)
    if forecast_bundle is None:
        raise HTTPException(
            status_code=503,
            detail="Forecasting model is not loaded. Run `python scripts/run_pipeline.py` first.",
        )
    return predict_future_payments(forecast_bundle, target="total_amount", horizon_days=horizon)
