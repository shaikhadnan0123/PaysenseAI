"""Payment counting, status breakdown, and source-record reconciliation."""

from __future__ import annotations

from typing import Any

import pandas as pd
from sqlalchemy import text
from sqlalchemy.orm import Session


def compute_payment_counts(df: pd.DataFrame) -> dict[str, Any]:
    """Compute comprehensive payment counts, volumes, and reconciliation checks via Pandas."""
    if df.empty:
        return {
            "total_transactions": 0,
            "unique_transaction_ids": 0,
            "duplicate_count": 0,
            "successful_payments": 0,
            "failed_payments": 0,
            "pending_payments": 0,
            "reversed_payments": 0,
            "success_rate_pct": 0.0,
            "total_attempted_amount": 0.0,
            "total_settled_amount": 0.0,
            "reversed_amount": 0.0,
            "average_successful_amount": 0.0,
            "p2p_count": 0,
            "p2m_count": 0,
            "reconciled": True,
            "reconciliation_diff": 0,
            "status_breakdown": {},
            "category_breakdown": [],
            "device_breakdown": {},
        }

    work = df.copy()
    work["payment_status"] = work["payment_status"].astype(str).str.upper()
    work["transaction_type"] = work["transaction_type"].astype(str).str.upper()
    work["amount"] = pd.to_numeric(work["amount"], errors="coerce").fillna(0.0)

    total = int(len(work))
    unique_ids = int(work["transaction_id"].nunique())
    dup_count = total - unique_ids

    status_counts = work["payment_status"].value_counts().to_dict()
    success_cnt = int(status_counts.get("SUCCESS", 0))
    failed_cnt = int(status_counts.get("FAILED", 0))
    pending_cnt = int(status_counts.get("PENDING", 0))
    reversed_cnt = int(status_counts.get("REVERSED", 0))

    sum_statuses = success_cnt + failed_cnt + pending_cnt + reversed_cnt
    reconciliation_diff = total - sum_statuses

    successful_df = work[work["payment_status"] == "SUCCESS"]
    reversed_df = work[work["payment_status"] == "REVERSED"]

    total_attempted_amt = round(float(work["amount"].sum()), 2)
    total_settled_amt = round(float(successful_df["amount"].sum()), 2)
    reversed_amt = round(float(reversed_df["amount"].sum()), 2)
    avg_success_amt = round(float(successful_df["amount"].mean()), 2) if success_cnt > 0 else 0.0

    type_counts = work["transaction_type"].value_counts().to_dict()
    device_counts = (
        work["device_type"].value_counts().to_dict() if "device_type" in work.columns else {}
    )

    cat_rows: list[dict[str, Any]] = []
    if "merchant_category" in work.columns:
        cat_agg = (
            work.groupby("merchant_category", as_index=False)
            .agg(
                transaction_count=("transaction_id", "count"),
                total_amount=("amount", "sum"),
                avg_amount=("amount", "mean"),
            )
            .sort_values("total_amount", ascending=False)
        )
        cat_rows = [
            {
                "category": str(r["merchant_category"]),
                "count": int(r["transaction_count"]),
                "total_amount": round(float(r["total_amount"]), 2),
                "avg_amount": round(float(r["avg_amount"]), 2),
            }
            for _, r in cat_agg.iterrows()
        ]

    return {
        "total_transactions": total,
        "unique_transaction_ids": unique_ids,
        "duplicate_count": dup_count,
        "successful_payments": success_cnt,
        "failed_payments": failed_cnt,
        "pending_payments": pending_cnt,
        "reversed_payments": reversed_cnt,
        "success_rate_pct": round((success_cnt / total) * 100.0, 2) if total else 0.0,
        "total_attempted_amount": total_attempted_amt,
        "total_settled_amount": total_settled_amt,
        "reversed_amount": reversed_amt,
        "average_successful_amount": avg_success_amt,
        "p2p_count": int(type_counts.get("P2P", 0)),
        "p2m_count": int(type_counts.get("P2M", 0)),
        "reconciled": reconciliation_diff == 0 and dup_count == 0,
        "reconciliation_diff": reconciliation_diff,
        "status_breakdown": {
            "SUCCESS": success_cnt,
            "FAILED": failed_cnt,
            "PENDING": pending_cnt,
            "REVERSED": reversed_cnt,
        },
        "category_breakdown": cat_rows,
        "device_breakdown": {str(k): int(v) for k, v in device_counts.items()},
    }


def compute_period_summaries(df: pd.DataFrame) -> dict[str, list[dict[str, Any]]]:
    """Compute daily and monthly payment counts and settled amounts."""
    if df.empty:
        return {"daily": [], "monthly": []}

    work = df.copy()
    work["transaction_timestamp"] = pd.to_datetime(work["transaction_timestamp"])
    work["date_str"] = work["transaction_timestamp"].dt.strftime("%Y-%m-%d")
    work["month_str"] = work["transaction_timestamp"].dt.strftime("%Y-%m")
    work["is_success"] = (work["payment_status"].astype(str).str.upper() == "SUCCESS").astype(int)
    work["settled_amount"] = work["amount"].where(work["is_success"] == 1, 0.0)

    daily = (
        work.groupby("date_str", as_index=False)
        .agg(
            total_count=("transaction_id", "count"),
            successful_count=("is_success", "sum"),
            settled_amount=("settled_amount", "sum"),
            attempted_amount=("amount", "sum"),
        )
        .sort_values("date_str")
    )
    monthly = (
        work.groupby("month_str", as_index=False)
        .agg(
            total_count=("transaction_id", "count"),
            successful_count=("is_success", "sum"),
            settled_amount=("settled_amount", "sum"),
            attempted_amount=("amount", "sum"),
        )
        .sort_values("month_str")
    )

    return {
        "daily": [
            {
                "date": r["date_str"],
                "total_count": int(r["total_count"]),
                "successful_count": int(r["successful_count"]),
                "settled_amount": round(float(r["settled_amount"]), 2),
                "attempted_amount": round(float(r["attempted_amount"]), 2),
            }
            for _, r in daily.iterrows()
        ],
        "monthly": [
            {
                "month": r["month_str"],
                "total_count": int(r["total_count"]),
                "successful_count": int(r["successful_count"]),
                "settled_amount": round(float(r["settled_amount"]), 2),
                "attempted_amount": round(float(r["attempted_amount"]), 2),
            }
            for _, r in monthly.iterrows()
        ],
    }


def compute_sql_payment_counts(db: Session, table_name: str = "transactions") -> dict[str, Any]:
    """Execute SQL aggregation for payment counting and reconciliation directly against the database."""
    sql = text(
        f"""
        SELECT
            COUNT(*) AS total_transactions,
            COUNT(DISTINCT transaction_id) AS unique_transaction_ids,
            SUM(CASE WHEN UPPER(payment_status) = 'SUCCESS' THEN 1 ELSE 0 END) AS successful_payments,
            SUM(CASE WHEN UPPER(payment_status) = 'FAILED' THEN 1 ELSE 0 END) AS failed_payments,
            SUM(CASE WHEN UPPER(payment_status) = 'PENDING' THEN 1 ELSE 0 END) AS pending_payments,
            SUM(CASE WHEN UPPER(payment_status) = 'REVERSED' THEN 1 ELSE 0 END) AS reversed_payments,
            SUM(CASE WHEN UPPER(transaction_type) = 'P2P' THEN 1 ELSE 0 END) AS p2p_count,
            SUM(CASE WHEN UPPER(transaction_type) = 'P2M' THEN 1 ELSE 0 END) AS p2m_count,
            COALESCE(SUM(amount), 0.0) AS total_attempted_amount,
            COALESCE(SUM(CASE WHEN UPPER(payment_status) = 'SUCCESS' THEN amount ELSE 0.0 END), 0.0) AS total_settled_amount,
            COALESCE(SUM(CASE WHEN UPPER(payment_status) = 'REVERSED' THEN amount ELSE 0.0 END), 0.0) AS reversed_amount
        FROM {table_name}
        """
    )
    row = db.execute(sql).mappings().first()
    if not row or not row["total_transactions"]:
        return {
            "total_transactions": 0,
            "unique_transaction_ids": 0,
            "successful_payments": 0,
            "failed_payments": 0,
            "pending_payments": 0,
            "reversed_payments": 0,
            "p2p_count": 0,
            "p2m_count": 0,
            "total_attempted_amount": 0.0,
            "total_settled_amount": 0.0,
            "reversed_amount": 0.0,
            "reconciled": True,
        }

    total = int(row["total_transactions"] or 0)
    unique_ids = int(row["unique_transaction_ids"] or 0)
    succ = int(row["successful_payments"] or 0)
    fail = int(row["failed_payments"] or 0)
    pend = int(row["pending_payments"] or 0)
    rev = int(row["reversed_payments"] or 0)
    return {
        "total_transactions": total,
        "unique_transaction_ids": unique_ids,
        "successful_payments": succ,
        "failed_payments": fail,
        "pending_payments": pend,
        "reversed_payments": rev,
        "p2p_count": int(row["p2p_count"] or 0),
        "p2m_count": int(row["p2m_count"] or 0),
        "total_attempted_amount": round(float(row["total_attempted_amount"] or 0.0), 2),
        "total_settled_amount": round(float(row["total_settled_amount"] or 0.0), 2),
        "reversed_amount": round(float(row["reversed_amount"] or 0.0), 2),
        "reconciled": (total == succ + fail + pend + rev) and (total == unique_ids),
    }
