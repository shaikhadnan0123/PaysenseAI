"""Model drift and operational monitoring routes."""

from __future__ import annotations

from typing import Any

from fastapi import APIRouter, Depends, Request
import pandas as pd
from sqlalchemy.orm import Session

from api.database import TransactionRecord, get_db
from src.features.feature_engineering import engineer_fraud_features
from src.monitoring.model_monitor import evaluate_feature_drift

router = APIRouter(prefix="/monitoring", tags=["Monitoring & Drift"])


@router.get("/drift")
def get_drift_report(request: Request, db: Session = Depends(get_db)) -> dict[str, Any]:
    """Evaluate feature drift (PSI & KS test) between training baseline and recent DB records."""
    ref_stats = getattr(request.app.state, "reference_stats", None)
    if not ref_stats:
        return {
            "overall_status": "UNAVAILABLE",
            "message": "Reference training stats not found. Run training pipeline first.",
            "features": [],
        }

    rows = (
        db.query(TransactionRecord)
        .order_by(TransactionRecord.transaction_timestamp.desc())
        .limit(3000)
        .all()
    )
    if len(rows) < 10:
        return {
            "overall_status": "INSUFFICIENT_DATA",
            "n_reference": ref_stats.get("n_reference", 0),
            "n_current": len(rows),
            "features": [],
        }

    df = pd.DataFrame(
        [
            {
                "transaction_id": r.transaction_id,
                "transaction_timestamp": r.transaction_timestamp,
                "sender_id": r.sender_id,
                "receiver_id": r.receiver_id,
                "amount": r.amount,
                "transaction_type": r.transaction_type,
                "payment_status": r.payment_status,
                "device_type": r.device_type,
                "merchant_category": r.merchant_category,
                "is_new_device": r.is_new_device,
                "is_new_receiver": r.is_new_receiver,
                "transaction_velocity": r.transaction_velocity,
            }
            for r in rows
        ]
    )
    feat_df = engineer_fraud_features(df)
    return evaluate_feature_drift(feat_df, ref_stats)
