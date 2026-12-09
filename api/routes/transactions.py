"""Transaction ingestion, SQL/Pandas counting, and period summary routes."""

from __future__ import annotations

import json
from typing import Any

from fastapi import APIRouter, Depends, File, HTTPException, Query, Request, UploadFile
import pandas as pd
from sqlalchemy.orm import Session

from api.database import FraudAlert, TransactionRecord, get_db
from api.schemas.transaction import UploadTransactionsResponse
from src.analytics.payment_counting import (
    compute_payment_counts,
    compute_period_summaries,
    compute_sql_payment_counts,
)
from src.data.ingestion import load_transactions
from src.models.fraud_model import score_transactions_batch

router = APIRouter(prefix="/transactions", tags=["Transactions & Counting"])


def _fetch_transactions_df(db: Session, limit: int | None = None) -> pd.DataFrame:
    query = db.query(TransactionRecord).order_by(TransactionRecord.transaction_timestamp.asc())
    if limit:
        query = query.limit(limit)
    rows = query.all()
    if not rows:
        return pd.DataFrame()
    return pd.DataFrame(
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
                "is_fraud": r.is_fraud,
            }
            for r in rows
        ]
    )


@router.post("/upload", response_model=UploadTransactionsResponse)
async def upload_transactions(
    request: Request,
    file: UploadFile = File(...),
    db: Session = Depends(get_db),
) -> UploadTransactionsResponse:
    """Ingest a UPI transactions CSV, run data quality & PII checks, store & score records."""
    raw_bytes = await file.read()
    if not raw_bytes:
        raise HTTPException(status_code=400, detail="Uploaded CSV file is empty.")

    try:
        cleaned_df, report = load_transactions(raw_bytes, source_type="auto")
    except Exception as exc:
        raise HTTPException(status_code=400, detail=f"Failed to parse CSV: {exc}") from exc

    if report.pii_violations:
        raise HTTPException(
            status_code=422,
            detail=f"PII safety violation: {'; '.join(report.pii_violations)}",
        )
    if report.missing_required_columns:
        raise HTTPException(
            status_code=422,
            detail=f"Missing required columns: {', '.join(report.missing_required_columns)}",
        )
    if cleaned_df.empty:
        raise HTTPException(status_code=422, detail="No valid transaction rows remained after validation.")

    # Filter out transaction_ids already persisted
    incoming_ids = cleaned_df["transaction_id"].tolist()
    existing_ids: set[str] = set()
    chunk_size = 500
    for i in range(0, len(incoming_ids), chunk_size):
        chunk = incoming_ids[i : i + chunk_size]
        existing = db.query(TransactionRecord.transaction_id).filter(
            TransactionRecord.transaction_id.in_(chunk)
        ).all()
        existing_ids.update(row[0] for row in existing)

    new_df = cleaned_df[~cleaned_df["transaction_id"].isin(existing_ids)].copy()
    skipped_duplicates = len(cleaned_df) - len(new_df)

    fraud_bundle = getattr(request.app.state, "fraud_bundle", None)
    alerts_created = 0
    if not new_df.empty:
        if fraud_bundle is not None:
            scored_df = score_transactions_batch(fraud_bundle, new_df)
        else:
            scored_df = new_df.copy()
            scored_df["fraud_probability"] = None
            scored_df["risk_score"] = None
            scored_df["risk_level"] = None
            scored_df["recommendation"] = None
            scored_df["risk_indicators"] = [[] for _ in range(len(scored_df))]

        records_to_insert: list[TransactionRecord] = []
        alerts_to_insert: list[FraudAlert] = []
        for _, row in scored_df.iterrows():
            prob_val = None if pd.isna(row.get("fraud_probability")) else float(row["fraud_probability"])
            score_val = None if pd.isna(row.get("risk_score")) else int(row["risk_score"])
            level_val = None if row.get("risk_level") is None else str(row["risk_level"])
            rec_val = None if row.get("recommendation") is None else str(row["recommendation"])

            records_to_insert.append(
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
            if level_val in {"HIGH", "MEDIUM"} and (score_val or 0) >= 60:
                alerts_to_insert.append(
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
                    )
                )

        db.bulk_save_objects(records_to_insert)
        if alerts_to_insert:
            db.bulk_save_objects(alerts_to_insert)
            alerts_created = len(alerts_to_insert)
        db.commit()

    counting_summary = compute_payment_counts(cleaned_df)
    return UploadTransactionsResponse(
        inserted_rows=len(new_df),
        skipped_duplicates=skipped_duplicates,
        flagged_alerts_created=alerts_created,
        quality_report=report.to_dict(),
        counting_summary=counting_summary,
    )


@router.get("/count")
def get_transaction_counts(db: Session = Depends(get_db)) -> dict[str, Any]:
    """Return exact payment counts, status reconciliation, and category/device breakdowns."""
    sql_counts = compute_sql_payment_counts(db)
    df = _fetch_transactions_df(db)
    pandas_counts = compute_payment_counts(df)
    pandas_counts["sql_reconciled"] = sql_counts["reconciled"] and (
        sql_counts["total_transactions"] == pandas_counts["total_transactions"]
    )
    return pandas_counts


@router.get("/summary")
def get_transaction_summary(
    days: int = Query(default=90, ge=1, le=365),
    db: Session = Depends(get_db),
) -> dict[str, Any]:
    """Return daily and monthly payment time-series summaries."""
    df = _fetch_transactions_df(db)
    if df.empty:
        return {"daily": [], "monthly": [], "total_records": 0}
    summaries = compute_period_summaries(df)
    summaries["daily"] = summaries["daily"][-days:]
    summaries["total_records"] = len(df)
    return summaries
