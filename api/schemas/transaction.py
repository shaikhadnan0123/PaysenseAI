"""Pydantic v2 schemas for transaction analytics, fraud prediction, and forecasting."""

from __future__ import annotations

from datetime import datetime
from typing import Any, Literal

from pydantic import BaseModel, Field, field_validator


class FraudPredictRequest(BaseModel):
    """Input payload for POST /fraud/predict."""

    transaction_id: str | None = Field(default=None, description="Optional caller-supplied transaction ID")
    sender_id: str = Field(default="USR_MANUAL", max_length=64)
    receiver_id: str = Field(default="EXT_UNKNOWN", max_length=64)
    amount: float = Field(..., gt=0, le=500000, description="Transaction amount in INR")
    transaction_type: Literal["P2P", "P2M"] = Field(default="P2P")
    device_type: Literal["Android", "iOS", "Web"] = Field(default="Android")
    merchant_category: str = Field(default="Peer Transfer", max_length=64)
    is_new_device: int = Field(default=0, ge=0, le=1)
    is_new_receiver: int = Field(default=0, ge=0, le=1)
    transactions_last_5min: int = Field(default=0, ge=0, le=500)
    transactions_last_1h: int | None = Field(default=None, ge=0, le=2000)
    amount_last_1h: float | None = Field(default=None, ge=0)
    sender_avg_amount: float | None = Field(default=None, gt=0)
    hour_of_day: int | None = Field(default=None, ge=0, le=23)
    transaction_timestamp: str | None = Field(default=None)

    @field_validator("transaction_type", mode="before")
    @classmethod
    def _upper_type(cls, v: str) -> str:
        return str(v).strip().upper()


class FraudPredictResponse(BaseModel):
    """Calibrated fraud risk score response."""

    transaction_id: str
    fraud_probability: float
    risk_score: int = Field(..., ge=0, le=100)
    risk_level: Literal["LOW", "MEDIUM", "HIGH"]
    recommendation: str
    risk_indicators: list[str]
    model_name: str
    model_version: str | None = None
    mlflow_run_id: str | None = None
    advisory_note: str


class FraudAlertItem(BaseModel):
    """Persisted fraud alert for dashboard review."""

    id: int
    transaction_id: str
    sender_id: str
    receiver_id: str
    amount: float
    transaction_type: str
    fraud_probability: float
    risk_score: int
    risk_level: str
    recommendation: str
    risk_indicators: list[str]
    review_status: str
    created_at: datetime


class AlertReviewUpdate(BaseModel):
    """Update analyst review status for a fraud alert."""

    review_status: Literal["OPEN", "CONFIRMED_FRAUD", "FALSE_POSITIVE"]


class UploadTransactionsResponse(BaseModel):
    """Response for POST /transactions/upload."""

    inserted_rows: int
    skipped_duplicates: int
    flagged_alerts_created: int
    quality_report: dict[str, Any]
    counting_summary: dict[str, Any]


class HealthResponse(BaseModel):
    """API health and model readiness response."""

    status: str
    version: str
    database_connected: bool
    fraud_model_loaded: bool
    forecast_model_loaded: bool
    mlflow_tracking_uri: str
    uptime_seconds: float
    latency_metrics: dict[str, Any]
