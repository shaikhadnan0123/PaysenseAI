"""Fraud prediction and flagged alert review routes (Models A & C)."""

from __future__ import annotations

from datetime import datetime, timedelta, timezone
import json
import uuid

from fastapi import APIRouter, Depends, HTTPException, Query, Request
from sqlalchemy.orm import Session

from api.database import FraudAlert, TransactionRecord, get_db
from api.schemas.transaction import AlertReviewUpdate, FraudAlertItem, FraudPredictRequest, FraudPredictResponse
from src.models.fraud_model import score_single_transaction

router = APIRouter(prefix="/fraud", tags=["Fraud Detection & Risk Scoring"])


def _lookup_sender_history(db: Session, sender_id: str) -> dict[str, float | int]:
    """Fetch point-in-time sender stats from persisted transactions for inference enrichment."""
    if not sender_id or sender_id == "USR_MANUAL":
        return {}
    rows = (
        db.query(TransactionRecord.amount, TransactionRecord.transaction_timestamp)
        .filter(TransactionRecord.sender_id == sender_id)
        .all()
    )
    if not rows:
        return {}

    now = datetime.now(timezone.utc).replace(tzinfo=None)
    cutoff_1h = now - timedelta(hours=1)
    amounts = [float(r[0]) for r in rows]
    recent_1h = [float(r[0]) for r in rows if r[1] and r[1] >= cutoff_1h]
    return {
        "sender_avg_amount": sum(amounts) / len(amounts),
        "sender_txn_count": len(amounts),
        "txns_last_1h": len(recent_1h),
        "amount_last_1h": sum(recent_1h),
    }


@router.post("/predict", response_model=FraudPredictResponse)
def predict_fraud(
    payload: FraudPredictRequest,
    request: Request,
    db: Session = Depends(get_db),
) -> FraudPredictResponse:
    """Predict calibrated fraud probability, 0-100 risk score, and review recommendation."""
    fraud_bundle = getattr(request.app.state, "fraud_bundle", None)
    if fraud_bundle is None:
        raise HTTPException(
            status_code=503,
            detail="Fraud detection model is not loaded. Run `python scripts/run_pipeline.py` first.",
        )

    txn_id = payload.transaction_id or f"TXN_{uuid.uuid4().hex[:8].upper()}"
    history_stats = _lookup_sender_history(db, payload.sender_id)
    scored = score_single_transaction(
        fraud_bundle,
        payload.model_dump(),
        history_stats=history_stats,
    )

    # Log medium/high risk scoring results to the analyst alert queue
    if scored["risk_level"] in {"HIGH", "MEDIUM"}:
        alert = FraudAlert(
            transaction_id=txn_id,
            sender_id=payload.sender_id,
            receiver_id=payload.receiver_id,
            amount=float(payload.amount),
            transaction_type=payload.transaction_type,
            fraud_probability=float(scored["fraud_probability"]),
            risk_score=int(scored["risk_score"]),
            risk_level=str(scored["risk_level"]),
            recommendation=str(scored["recommendation"]),
            risk_indicators_json=json.dumps(scored["risk_indicators"]),
            review_status="OPEN",
        )
        db.add(alert)
        db.commit()

    return FraudPredictResponse(
        transaction_id=txn_id,
        fraud_probability=scored["fraud_probability"],
        risk_score=scored["risk_score"],
        risk_level=scored["risk_level"],
        recommendation=scored["recommendation"],
        risk_indicators=scored["risk_indicators"],
        model_name=scored["model_name"],
        model_version=scored.get("model_version"),
        mlflow_run_id=scored.get("mlflow_run_id"),
        advisory_note=scored["advisory_note"],
    )


@router.get("/alerts", response_model=list[FraudAlertItem])
def list_fraud_alerts(
    limit: int = Query(default=50, ge=1, le=500),
    risk_level: str | None = Query(default=None),
    review_status: str | None = Query(default=None),
    db: Session = Depends(get_db),
) -> list[FraudAlertItem]:
    """List flagged suspicious transactions ordered by newest/highest risk."""
    query = db.query(FraudAlert)
    if risk_level:
        query = query.filter(FraudAlert.risk_level == risk_level.upper())
    if review_status:
        query = query.filter(FraudAlert.review_status == review_status.upper())

    alerts = query.order_by(FraudAlert.created_at.desc(), FraudAlert.risk_score.desc()).limit(limit).all()
    return [
        FraudAlertItem(
            id=a.id,
            transaction_id=a.transaction_id,
            sender_id=a.sender_id,
            receiver_id=a.receiver_id,
            amount=a.amount,
            transaction_type=a.transaction_type,
            fraud_probability=a.fraud_probability,
            risk_score=a.risk_score,
            risk_level=a.risk_level,
            recommendation=a.recommendation,
            risk_indicators=a.risk_indicators,
            review_status=a.review_status,
            created_at=a.created_at,
        )
        for a in alerts
    ]


@router.post("/alerts/{alert_id}/review", response_model=FraudAlertItem)
def review_fraud_alert(
    alert_id: int,
    update: AlertReviewUpdate,
    db: Session = Depends(get_db),
) -> FraudAlertItem:
    """Update analyst review status for a flagged alert."""
    alert = db.query(FraudAlert).filter(FraudAlert.id == alert_id).first()
    if not alert:
        raise HTTPException(status_code=404, detail=f"Fraud alert {alert_id} not found.")
    alert.review_status = update.review_status
    db.commit()
    db.refresh(alert)
    return FraudAlertItem(
        id=alert.id,
        transaction_id=alert.transaction_id,
        sender_id=alert.sender_id,
        receiver_id=alert.receiver_id,
        amount=alert.amount,
        transaction_type=alert.transaction_type,
        fraud_probability=alert.fraud_probability,
        risk_score=alert.risk_score,
        risk_level=alert.risk_level,
        recommendation=alert.recommendation,
        risk_indicators=alert.risk_indicators,
        review_status=alert.review_status,
        created_at=alert.created_at,
    )
