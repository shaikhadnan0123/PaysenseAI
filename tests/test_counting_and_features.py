"""Tests for payment counting reconciliation and leakage-free feature engineering."""

from __future__ import annotations

import pandas as pd

from api.database import TransactionRecord
from src.analytics.payment_counting import (
    compute_payment_counts,
    compute_period_summaries,
    compute_sql_payment_counts,
)
from src.features.feature_engineering import aggregate_daily_payments, engineer_fraud_features


def test_payment_counting_and_sql_reconciliation(sample_upi_df, isolated_env):
    counts = compute_payment_counts(sample_upi_df)
    assert counts["total_transactions"] == len(sample_upi_df)
    assert counts["reconciled"] is True
    assert (
        counts["successful_payments"]
        + counts["failed_payments"]
        + counts["pending_payments"]
        + counts["reversed_payments"]
        == counts["total_transactions"]
    )

    summaries = compute_period_summaries(sample_upi_df)
    assert len(summaries["daily"]) >= 40
    assert len(summaries["monthly"]) >= 1

    # Verify SQL query matches Pandas reconciliation
    db = isolated_env["session_local"]()
    try:
        subset = sample_upi_df.head(50)
        db.bulk_save_objects(
            [
                TransactionRecord(
                    transaction_id=r["transaction_id"],
                    transaction_timestamp=pd.to_datetime(r["transaction_timestamp"]).to_pydatetime(),
                    sender_id=r["sender_id"],
                    receiver_id=r["receiver_id"],
                    amount=float(r["amount"]),
                    transaction_type=r["transaction_type"],
                    payment_status=r["payment_status"],
                    device_type=r["device_type"],
                    merchant_category=r["merchant_category"],
                )
                for _, r in subset.iterrows()
            ]
        )
        db.commit()
        sql_counts = compute_sql_payment_counts(db)
        pd_counts = compute_payment_counts(subset)
        assert sql_counts["reconciled"] is True
        assert sql_counts["total_transactions"] == pd_counts["total_transactions"]
        assert sql_counts["successful_payments"] == pd_counts["successful_payments"]
        assert abs(sql_counts["total_settled_amount"] - pd_counts["total_settled_amount"]) < 0.05
    finally:
        db.close()


def test_fraud_features_have_zero_future_leakage():
    base = pd.DataFrame(
        [
            {
                "transaction_id": "T1",
                "transaction_timestamp": "2026-12-01 10:00:00",
                "sender_id": "USR_1",
                "receiver_id": "MER_1",
                "amount": 500.0,
                "transaction_type": "P2M",
                "payment_status": "SUCCESS",
                "is_new_receiver": 0,
            },
            {
                "transaction_id": "T2",
                "transaction_timestamp": "2026-12-01 10:02:00",
                "sender_id": "USR_1",
                "receiver_id": "EXT_1",
                "amount": 1500.0,
                "transaction_type": "P2P",
                "payment_status": "SUCCESS",
                "is_new_receiver": 1,
            },
            {
                "transaction_id": "T3",
                "transaction_timestamp": "2026-12-01 10:03:00",
                "sender_id": "USR_1",
                "receiver_id": "EXT_2",
                "amount": 9000.0,
                "transaction_type": "P2P",
                "payment_status": "SUCCESS",
                "is_new_receiver": 1,
            },
        ]
    )
    perturbed = base.copy()
    perturbed.loc[2, "amount"] = 99999.0

    f_base = engineer_fraud_features(base)
    f_pert = engineer_fraud_features(perturbed)

    # Row T1 and Row T2 features must be completely unaffected by modifying future T3
    for col in ("txns_last_5min", "txns_last_1h", "amount_last_1h", "sender_avg_amount", "amount_diff_ratio"):
        assert f_base.loc[0, col] == f_pert.loc[0, col]
        assert f_base.loc[1, col] == f_pert.loc[1, col]

    assert f_base.loc[2, "txns_last_5min"] == 2
    assert f_base.loc[2, "sender_avg_amount"] == 1000.0


def test_daily_aggregation_continuity(sample_upi_df):
    daily = aggregate_daily_payments(sample_upi_df, status_filter="SUCCESS")
    assert len(daily) >= 40
    assert daily["date"].is_monotonic_increasing
    assert (daily["transaction_count"] >= 0).all()
