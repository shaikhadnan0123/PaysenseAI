"""Data ingestion and schema adapters for UPI, Indian Banking, and PaySim datasets."""

from __future__ import annotations

from io import BytesIO, StringIO
from pathlib import Path
from typing import BinaryIO, Literal

import numpy as np
import pandas as pd

from src.data.validation import DataQualityReport, validate_and_clean_transactions

SourceType = Literal["auto", "upi", "indian_banking", "paysim"]


def _adapt_paysim(df: pd.DataFrame) -> pd.DataFrame:
    """Adapt PaySim mobile money dataset columns to the PaySense schema (benchmarking only)."""
    base_ts = pd.Timestamp("2025-01-01 00:00:00")
    steps = pd.to_numeric(df["step"], errors="coerce").fillna(0).astype(int)
    timestamps = base_ts + pd.to_timedelta(steps, unit="h")

    txn_type = np.where(df["type"].astype(str).isin(["TRANSFER", "CASH_OUT"]), "P2P", "P2M")
    out = pd.DataFrame(
        {
            "transaction_id": [f"PAYSIM_{i:07d}" for i in range(1, len(df) + 1)],
            "transaction_timestamp": timestamps,
            "sender_id": df["nameOrig"].astype(str),
            "receiver_id": df["nameDest"].astype(str),
            "amount": pd.to_numeric(df["amount"], errors="coerce"),
            "transaction_type": txn_type,
            "payment_status": "SUCCESS",
            "device_type": "Android",
            "merchant_category": df["type"].astype(str),
            "is_new_device": 0,
            "is_new_receiver": 1,
            "transaction_velocity": 0,
            "is_fraud": pd.to_numeric(df.get("isFraud", 0), errors="coerce").fillna(0).astype(int),
        }
    )
    return out


def _adapt_indian_banking(df: pd.DataFrame) -> pd.DataFrame:
    """Adapt Kaggle Indian Banking Transactions 2019-2024 CSV variants to PaySense schema."""
    col_map: dict[str, str] = {}
    lower = {c.lower().strip(): c for c in df.columns}
    alias_candidates = {
        "transaction_id": ["transaction_id", "txn_id", "id", "tx_id"],
        "transaction_timestamp": ["transaction_timestamp", "timestamp", "date", "transaction_date", "datetime"],
        "sender_id": ["sender_id", "customer_id", "sender", "account_id", "from_account"],
        "receiver_id": ["receiver_id", "merchant_id", "receiver", "beneficiary_id", "to_account"],
        "amount": ["amount", "transaction_amount", "amount_inr"],
        "transaction_type": ["transaction_type", "channel", "payment_mode", "type"],
        "payment_status": ["payment_status", "status", "txn_status"],
        "device_type": ["device_type", "device"],
        "merchant_category": ["merchant_category", "category", "merchant_type"],
        "is_fraud": ["is_fraud", "fraud", "fraud_flag", "label"],
    }
    for target, aliases in alias_candidates.items():
        for alias in aliases:
            if alias in lower:
                col_map[lower[alias]] = target
                break

    out = df.rename(columns=col_map).copy()
    if "transaction_id" not in out.columns:
        out["transaction_id"] = [f"IB_{i:07d}" for i in range(1, len(out) + 1)]
    if "receiver_id" not in out.columns:
        out["receiver_id"] = "MER_UNKNOWN"
    if "payment_status" not in out.columns:
        out["payment_status"] = "SUCCESS"
    if "transaction_type" not in out.columns:
        out["transaction_type"] = "P2M"
    else:
        out["transaction_type"] = np.where(
            out["transaction_type"].astype(str).str.upper().isin(["P2P", "IMPS", "NEFT", "RTGS", "TRANSFER"]),
            "P2P",
            "P2M",
        )
    return out


def _detect_source_type(df: pd.DataFrame) -> SourceType:
    cols = {c.lower().strip() for c in df.columns}
    if {"step", "nameorig", "namedest", "isfraud"}.issubset(cols):
        return "paysim"
    if {"transaction_id", "transaction_timestamp", "sender_id", "receiver_id", "amount", "payment_status"}.issubset(cols):
        return "upi"
    return "indian_banking"


def load_transactions_df(
    df: pd.DataFrame,
    source_type: SourceType = "auto",
) -> tuple[pd.DataFrame, DataQualityReport]:
    """Normalize an input DataFrame from a supported format and validate it."""
    detected = _detect_source_type(df) if source_type == "auto" else source_type
    if detected == "paysim":
        normalized = _adapt_paysim(df)
    elif detected == "indian_banking":
        normalized = _adapt_indian_banking(df)
    else:
        normalized = df.copy()
    return validate_and_clean_transactions(normalized)


def load_transactions(
    source: str | Path | bytes | BinaryIO,
    source_type: SourceType = "auto",
) -> tuple[pd.DataFrame, DataQualityReport]:
    """Load transactions from CSV path, raw bytes, or file-like buffer and validate."""
    if isinstance(source, (str, Path)):
        raw_df = pd.read_csv(source)
    elif isinstance(source, bytes):
        raw_df = pd.read_csv(BytesIO(source))
    else:
        content = source.read()
        if isinstance(content, bytes):
            raw_df = pd.read_csv(BytesIO(content))
        else:
            raw_df = pd.read_csv(StringIO(content))
    return load_transactions_df(raw_df, source_type=source_type)
