"""Data validation, PII guardrails, and data quality scoring for UPI transactions."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
import re
from typing import Any

import numpy as np
import pandas as pd

REQUIRED_COLUMNS = [
    "transaction_id",
    "transaction_timestamp",
    "sender_id",
    "receiver_id",
    "amount",
    "transaction_type",
    "payment_status",
]

OPTIONAL_STANDARD_COLUMNS = [
    "device_type",
    "merchant_category",
    "is_new_device",
    "is_new_receiver",
    "transaction_velocity",
    "is_fraud",
]

VALID_STATUSES = {"SUCCESS", "FAILED", "PENDING", "REVERSED"}
VALID_TXN_TYPES = {"P2P", "P2M"}
VALID_DEVICES = {"Android", "iOS", "Web"}
MAX_TRANSACTION_AMOUNT_INR = 500000

FORBIDDEN_PII_COLUMNS = {
    "upi_pin",
    "pin",
    "otp",
    "password",
    "passcode",
    "cvv",
    "account_number",
    "bank_account_number",
    "ifsc",
    "aadhaar",
    "pan",
    "mobile_number",
    "phone_number",
}

RAW_UPI_HANDLE_RE = re.compile(r"[a-zA-Z0-9._-]+@(?:okaxis|okicici|oksbi|okhdfcbank|ybl|ibl|axl|paytm|upi)\b", re.IGNORECASE)


@dataclass
class DataQualityReport:
    """Structured data quality audit summary for an ingested batch."""

    total_rows: int
    valid_rows: int
    invalid_rows: int
    duplicate_transaction_ids: int
    missing_values: dict[str, int] = field(default_factory=dict)
    missing_required_columns: list[str] = field(default_factory=list)
    invalid_amounts: int = 0
    invalid_timestamps: int = 0
    invalid_statuses: int = 0
    invalid_transaction_types: int = 0
    pii_violations: list[str] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)
    quality_score: float = 100.0
    passed: bool = True

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def check_pii_safety(df: pd.DataFrame) -> list[str]:
    """Detect forbidden sensitive columns or unmasked UPI handles."""
    violations: list[str] = []
    lower_cols = {c.lower().strip(): c for c in df.columns}
    for forbidden in sorted(FORBIDDEN_PII_COLUMNS):
        if forbidden in lower_cols:
            violations.append(f"Forbidden sensitive column present: '{lower_cols[forbidden]}'")

    for col in ("sender_id", "receiver_id"):
        if col in df.columns:
            sample = df[col].dropna().astype(str).head(200)
            if sample.str.contains(RAW_UPI_HANDLE_RE, regex=True).any():
                violations.append(f"Unmasked personal UPI handle detected in column '{col}'")
    return violations


def validate_and_clean_transactions(
    df: pd.DataFrame,
    drop_invalid: bool = True,
    deduplicate: bool = True,
) -> tuple[pd.DataFrame, DataQualityReport]:
    """Validate schema, check PII guardrails, clean normalized UPI fields, and produce a quality report."""
    work = df.copy()
    work.columns = [str(c).strip() for c in work.columns]

    missing_required = [c for c in REQUIRED_COLUMNS if c not in work.columns]
    pii_violations = check_pii_safety(work)

    if missing_required:
        report = DataQualityReport(
            total_rows=len(work),
            valid_rows=0,
            invalid_rows=len(work),
            duplicate_transaction_ids=0,
            missing_required_columns=missing_required,
            pii_violations=pii_violations,
            warnings=[f"Missing required columns: {', '.join(missing_required)}"],
            quality_score=0.0,
            passed=False,
        )
        return pd.DataFrame(columns=REQUIRED_COLUMNS + OPTIONAL_STANDARD_COLUMNS), report

    total_rows = len(work)
    missing_values = {
        col: int(work[col].isna().sum())
        for col in work.columns
        if int(work[col].isna().sum()) > 0
    }

    # Normalize string columns
    work["transaction_id"] = work["transaction_id"].astype(str).str.strip()
    work["sender_id"] = work["sender_id"].astype(str).str.strip()
    work["receiver_id"] = work["receiver_id"].astype(str).str.strip()
    work["transaction_type"] = work["transaction_type"].astype(str).str.strip().str.upper()
    work["payment_status"] = work["payment_status"].astype(str).str.strip().str.upper()

    # Coerce timestamps & amounts
    parsed_ts = pd.to_datetime(work["transaction_timestamp"], errors="coerce")
    numeric_amt = pd.to_numeric(work["amount"], errors="coerce")

    invalid_ts_mask = parsed_ts.isna()
    over_cap_mask = numeric_amt > MAX_TRANSACTION_AMOUNT_INR
    invalid_amt_mask = (
        numeric_amt.isna()
        | (numeric_amt <= 0)
        | over_cap_mask
        | (~np.isfinite(numeric_amt.fillna(-1)))
    )
    invalid_status_mask = ~work["payment_status"].isin(VALID_STATUSES)
    invalid_type_mask = ~work["transaction_type"].isin(VALID_TXN_TYPES)
    missing_id_mask = (
        work["transaction_id"].isin(["", "nan", "None"])
        | work["sender_id"].isin(["", "nan", "None"])
        | work["receiver_id"].isin(["", "nan", "None"])
    )

    dup_mask = work.duplicated(subset=["transaction_id"], keep="first")
    dup_count = int(dup_mask.sum())

    work["transaction_timestamp"] = parsed_ts
    work["amount"] = numeric_amt

    # Fill optional defaults safely
    if "device_type" not in work.columns:
        work["device_type"] = "Android"
    else:
        work["device_type"] = (
            work["device_type"].fillna("Android").astype(str).str.strip()
            .where(lambda s: s.isin(VALID_DEVICES), "Android")
        )

    if "merchant_category" not in work.columns:
        work["merchant_category"] = np.where(work["transaction_type"] == "P2P", "Peer Transfer", "E-Commerce")
    else:
        work["merchant_category"] = work["merchant_category"].fillna("Peer Transfer").astype(str).str.strip()

    for bin_col in ("is_new_device", "is_new_receiver"):
        if bin_col not in work.columns:
            work[bin_col] = 0
        else:
            work[bin_col] = pd.to_numeric(work[bin_col], errors="coerce").fillna(0).clip(0, 1).astype(int)

    if "transaction_velocity" not in work.columns:
        work["transaction_velocity"] = 0
    else:
        work["transaction_velocity"] = pd.to_numeric(work["transaction_velocity"], errors="coerce").fillna(0).clip(lower=0).astype(int)

    if "is_fraud" in work.columns:
        work["is_fraud"] = pd.to_numeric(work["is_fraud"], errors="coerce").fillna(0).clip(0, 1).astype(int)

    row_invalid_mask = (
        invalid_ts_mask | invalid_amt_mask | invalid_status_mask | invalid_type_mask | missing_id_mask
    )
    invalid_rows = int(row_invalid_mask.sum())

    cleaned = work.copy()
    if drop_invalid:
        cleaned = cleaned.loc[~row_invalid_mask].copy()
    if deduplicate and not cleaned.empty:
        cleaned = cleaned.drop_duplicates(subset=["transaction_id"], keep="first").copy()

    cleaned = cleaned.sort_values("transaction_timestamp").reset_index(drop=True)

    warnings: list[str] = []
    over_cap_count = int(over_cap_mask.fillna(False).sum())
    if dup_count > 0:
        warnings.append(f"Removed {dup_count} duplicate transaction_id row(s) during deduplication.")
    if invalid_rows > 0:
        if over_cap_count > 0:
            warnings.append(
                f"Filtered {invalid_rows} invalid row(s) (including {over_cap_count} exceeding ₹{MAX_TRANSACTION_AMOUNT_INR:,} limit, or bad timestamp/amount/type/status)."
            )
        else:
            warnings.append(f"Filtered {invalid_rows} malformed row(s) (invalid timestamp, amount, type, or status).")
    if not cleaned.empty and (cleaned["amount"] > 100000).any():
        high_cnt = int((cleaned["amount"] > 100000).sum())
        warnings.append(f"{high_cnt} transactions exceed standard ₹1,00,000 UPI limit (retained for review).")

    # Dedupe warnings while preserving insertion order
    seen_warnings: set[str] = set()
    deduped_warnings: list[str] = []
    for w in warnings:
        norm = w.strip().lower()
        if norm not in seen_warnings:
            seen_warnings.add(norm)
            deduped_warnings.append(w)
    warnings = deduped_warnings

    bad_ratio = (invalid_rows + dup_count) / max(total_rows, 1)
    quality_score = round(max(0.0, 100.0 * (1.0 - bad_ratio) - (25.0 if pii_violations else 0.0)), 2)
    passed = (len(pii_violations) == 0) and (len(cleaned) > 0) and (quality_score >= 60.0)

    report = DataQualityReport(
        total_rows=total_rows,
        valid_rows=len(cleaned),
        invalid_rows=invalid_rows,
        duplicate_transaction_ids=dup_count,
        missing_values=missing_values,
        missing_required_columns=[],
        invalid_amounts=int(invalid_amt_mask.sum()),
        invalid_timestamps=int(invalid_ts_mask.sum()),
        invalid_statuses=int(invalid_status_mask.sum()),
        invalid_transaction_types=int(invalid_type_mask.sum()),
        pii_violations=pii_violations,
        warnings=warnings,
        quality_score=quality_score,
        passed=passed,
    )
    return cleaned, report
