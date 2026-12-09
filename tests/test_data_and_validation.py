"""Tests for synthetic UPI data generation, schema adapters, PII checks, and data quality."""

from __future__ import annotations

import pandas as pd

from src.data.ingestion import load_transactions_df
from src.data.validation import (
    MAX_TRANSACTION_AMOUNT_INR,
    REQUIRED_COLUMNS,
    validate_and_clean_transactions,
)


def test_synthetic_dataset_schema_and_labels(sample_upi_df):
    for col in REQUIRED_COLUMNS:
        assert col in sample_upi_df.columns
    assert len(sample_upi_df) == 1800
    assert set(sample_upi_df["payment_status"].unique()).issubset({"SUCCESS", "FAILED", "PENDING", "REVERSED"})
    assert set(sample_upi_df["transaction_type"].unique()).issubset({"P2P", "P2M"})
    assert sample_upi_df["is_fraud"].isin([0, 1]).all()
    assert sample_upi_df["amount"].gt(0).all()


def test_validation_filters_bad_rows_and_deduplicates():
    df = pd.DataFrame(
        [
            {
                "transaction_id": "TXN_1",
                "transaction_timestamp": "2026-12-01 10:00:00",
                "sender_id": "USR_001",
                "receiver_id": "MER_001",
                "amount": 500.0,
                "transaction_type": "p2m",
                "payment_status": "success",
            },
            {
                "transaction_id": "TXN_1",
                "transaction_timestamp": "2026-12-01 10:00:00",
                "sender_id": "USR_001",
                "receiver_id": "MER_001",
                "amount": 500.0,
                "transaction_type": "P2M",
                "payment_status": "SUCCESS",
            },
            {
                "transaction_id": "TXN_2",
                "transaction_timestamp": "not-a-date",
                "sender_id": "USR_002",
                "receiver_id": "MER_002",
                "amount": -100.0,
                "transaction_type": "P2P",
                "payment_status": "SUCCESS",
            },
        ]
    )
    cleaned, report = validate_and_clean_transactions(df)
    assert len(cleaned) == 1
    assert cleaned.iloc[0]["transaction_type"] == "P2M"
    assert cleaned.iloc[0]["payment_status"] == "SUCCESS"
    assert report.duplicate_transaction_ids == 1
    assert report.invalid_rows == 1


def test_pii_guardrails_reject_sensitive_columns_and_handles():
    df_pin = pd.DataFrame(
        [
            {
                "transaction_id": "TXN_9",
                "transaction_timestamp": "2026-12-01 10:00:00",
                "sender_id": "USR_001",
                "receiver_id": "MER_001",
                "amount": 200.0,
                "transaction_type": "P2M",
                "payment_status": "SUCCESS",
                "upi_pin": "1234",
            }
        ]
    )
    _, report_pin = validate_and_clean_transactions(df_pin)
    assert not report_pin.passed
    assert any("upi_pin" in v.lower() for v in report_pin.pii_violations)

    df_handle = pd.DataFrame(
        [
            {
                "transaction_id": "TXN_10",
                "transaction_timestamp": "2026-12-01 10:00:00",
                "sender_id": "adnan@okicici",
                "receiver_id": "MER_001",
                "amount": 200.0,
                "transaction_type": "P2M",
                "payment_status": "SUCCESS",
            }
        ]
    )
    _, report_handle = validate_and_clean_transactions(df_handle)
    assert not report_handle.passed
    assert len(report_handle.pii_violations) >= 1


def test_paysim_adapter_normalization():
    paysim_df = pd.DataFrame(
        [
            {
                "step": 1,
                "type": "TRANSFER",
                "amount": 4500.0,
                "nameOrig": "C123",
                "oldbalanceOrg": 5000.0,
                "newbalanceOrig": 500.0,
                "nameDest": "C999",
                "oldbalanceDest": 0.0,
                "newbalanceDest": 4500.0,
                "isFraud": 1,
            }
        ]
    )
    cleaned, report = load_transactions_df(paysim_df, source_type="auto")
    assert report.passed
    assert cleaned.iloc[0]["transaction_type"] == "P2P"
    assert cleaned.iloc[0]["is_fraud"] == 1


def test_amount_cap_filters_implausible_upi_amounts():
    df = pd.DataFrame(
        [
            {
                "transaction_id": "TXN_OK_CAP",
                "transaction_timestamp": "2026-12-01 10:00:00",
                "sender_id": "USR_001",
                "receiver_id": "MER_001",
                "amount": float(MAX_TRANSACTION_AMOUNT_INR),
                "transaction_type": "P2M",
                "payment_status": "SUCCESS",
            },
            {
                "transaction_id": "TXN_TOO_HIGH",
                "transaction_timestamp": "2026-12-01 10:05:00",
                "sender_id": "USR_002",
                "receiver_id": "EXT_999",
                "amount": 100_000_000.0,
                "transaction_type": "P2P",
                "payment_status": "SUCCESS",
            },
        ]
    )
    cleaned, report = validate_and_clean_transactions(df)
    assert len(cleaned) == 1
    assert cleaned.iloc[0]["transaction_id"] == "TXN_OK_CAP"
    assert report.invalid_rows == 1
    assert report.invalid_amounts == 1
    assert any("500,000" in w for w in report.warnings)


def test_messy_batch_emits_unique_warnings():
    df = pd.DataFrame(
        [
            {
                "transaction_id": "TXN_DUP",
                "transaction_timestamp": "2026-12-01 10:00:00",
                "sender_id": "USR_001",
                "receiver_id": "MER_001",
                "amount": 1500.0,
                "transaction_type": "P2M",
                "payment_status": "SUCCESS",
            },
            {
                "transaction_id": "TXN_DUP",
                "transaction_timestamp": "2026-12-01 10:01:00",
                "sender_id": "USR_001",
                "receiver_id": "MER_001",
                "amount": 1500.0,
                "transaction_type": "P2M",
                "payment_status": "SUCCESS",
            },
            {
                "transaction_id": "TXN_BAD",
                "transaction_timestamp": "2026-12-01 10:02:00",
                "sender_id": "USR_002",
                "receiver_id": "MER_002",
                "amount": -50.0,
                "transaction_type": "P2P",
                "payment_status": "SUCCESS",
            },
        ]
    )
    _, report = validate_and_clean_transactions(df)
    dup_warnings = [w for w in report.warnings if "duplicate" in w.lower()]
    invalid_warnings = [w for w in report.warnings if "filtered" in w.lower()]
    assert len(dup_warnings) == 1
    assert len(invalid_warnings) == 1
    assert len(report.warnings) == len({w.lower() for w in report.warnings})
