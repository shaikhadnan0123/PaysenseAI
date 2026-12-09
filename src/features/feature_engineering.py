"""Leakage-free point-in-time feature engineering for UPI fraud and forecasting."""

from __future__ import annotations

from collections import defaultdict, deque
from typing import Any

import numpy as np
import pandas as pd

# Fixed representative Indian public holidays (month, day) for calendar indicators
INDIAN_FIXED_HOLIDAYS: set[tuple[int, int]] = {
    (1, 1),   # New Year
    (1, 26),  # Republic Day
    (5, 1),   # May Day / Labour Day
    (8, 15),  # Independence Day
    (10, 2),  # Gandhi Jayanti
    (12, 25), # Christmas
}

FRAUD_NUMERIC_FEATURES: list[str] = [
    "amount",
    "log_amount",
    "is_new_device",
    "is_new_receiver",
    "transaction_velocity",
    "txns_last_5min",
    "txns_last_1h",
    "amount_last_1h",
    "sender_avg_amount",
    "sender_txn_count",
    "amount_diff_from_avg",
    "amount_diff_ratio",
    "new_beneficiaries_24h",
    "hour_of_day",
    "day_of_week",
    "is_weekend",
    "is_unusual_hour",
    "is_p2p",
]

FRAUD_CATEGORICAL_FEATURES: list[str] = [
    "transaction_type",
    "device_type",
    "merchant_category",
]

FRAUD_FEATURE_COLUMNS: list[str] = FRAUD_NUMERIC_FEATURES + FRAUD_CATEGORICAL_FEATURES


def engineer_fraud_features(df: pd.DataFrame, default_avg_amount: float = 1500.0) -> pd.DataFrame:
    """Compute strictly chronological, point-in-time behavioral and velocity features.

    Every sender-level feature at transaction t only observes transactions strictly
    before t, preventing target or temporal leakage during training and evaluation.
    """
    if df.empty:
        out = df.copy()
        for col in FRAUD_NUMERIC_FEATURES:
            if col not in out.columns:
                out[col] = pd.Series(dtype=float)
        return out

    work = df.copy()
    work["_orig_order"] = np.arange(len(work))
    work["transaction_timestamp"] = pd.to_datetime(work["transaction_timestamp"])
    work = work.sort_values(["transaction_timestamp", "_orig_order"]).reset_index(drop=True)

    n = len(work)
    txns_5m = np.zeros(n, dtype=int)
    txns_1h = np.zeros(n, dtype=int)
    amt_1h = np.zeros(n, dtype=float)
    sender_avg = np.zeros(n, dtype=float)
    sender_cnt = np.zeros(n, dtype=int)
    new_benef_24h = np.zeros(n, dtype=int)

    # Per-sender sliding windows storing (timestamp_ns, amount, receiver_id, is_new_receiver)
    win_5m: dict[str, deque[int]] = defaultdict(deque)
    win_1h: dict[str, deque[tuple[int, float]]] = defaultdict(deque)
    sum_1h: dict[str, float] = defaultdict(float)
    win_24h_new_rec: dict[str, deque[tuple[int, str]]] = defaultdict(deque)
    prior_sum: dict[str, float] = defaultdict(float)
    prior_count: dict[str, int] = defaultdict(int)

    ns_5m = 5 * 60 * 1_000_000_000
    ns_1h = 60 * 60 * 1_000_000_000
    ns_24h = 24 * 60 * 60 * 1_000_000_000

    ts_ns_arr = work["transaction_timestamp"].astype("int64").to_numpy()
    senders = work["sender_id"].astype(str).to_numpy()
    receivers = work["receiver_id"].astype(str).to_numpy()
    amounts = work["amount"].astype(float).to_numpy()
    is_new_rec_arr = (
        pd.to_numeric(work.get("is_new_receiver", 0), errors="coerce").fillna(0).astype(int).to_numpy()
    )

    for i in range(n):
        s = senders[i]
        t = int(ts_ns_arr[i])
        amt = float(amounts[i])
        rec = receivers[i]
        new_rec_flag = int(is_new_rec_arr[i])

        q5 = win_5m[s]
        cutoff5 = t - ns_5m
        while q5 and q5[0] < cutoff5:
            q5.popleft()
        txns_5m[i] = len(q5)

        q1h = win_1h[s]
        cutoff1h = t - ns_1h
        while q1h and q1h[0][0] < cutoff1h:
            _, old_amt = q1h.popleft()
            sum_1h[s] -= old_amt
        txns_1h[i] = len(q1h)
        amt_1h[i] = max(0.0, sum_1h[s])

        q24 = win_24h_new_rec[s]
        cutoff24 = t - ns_24h
        while q24 and q24[0][0] < cutoff24:
            q24.popleft()
        new_benef_24h[i] = len({r for _, r in q24})

        cnt = prior_count[s]
        sender_cnt[i] = cnt
        sender_avg[i] = (prior_sum[s] / cnt) if cnt > 0 else float(default_avg_amount)

        # Update state AFTER computing features for current transaction
        q5.append(t)
        q1h.append((t, amt))
        sum_1h[s] += amt
        if new_rec_flag == 1:
            q24.append((t, rec))
        prior_sum[s] += amt
        prior_count[s] = cnt + 1

    work["txns_last_5min"] = txns_5m
    work["txns_last_1h"] = txns_1h
    work["amount_last_1h"] = np.round(amt_1h, 2)
    work["sender_avg_amount"] = np.round(sender_avg, 2)
    work["sender_txn_count"] = sender_cnt
    work["amount_diff_from_avg"] = np.round(work["amount"] - work["sender_avg_amount"], 2)
    work["amount_diff_ratio"] = np.round(work["amount"] / np.maximum(work["sender_avg_amount"], 1.0), 4)
    work["new_beneficiaries_24h"] = new_benef_24h

    # Ensure transaction_velocity reflects at least computed 1h history if missing/zero
    if "transaction_velocity" not in work.columns:
        work["transaction_velocity"] = txns_1h
    else:
        work["transaction_velocity"] = np.maximum(
            pd.to_numeric(work["transaction_velocity"], errors="coerce").fillna(0).astype(int),
            txns_1h,
        )

    work["log_amount"] = np.log1p(work["amount"].clip(lower=0.0))
    work["hour_of_day"] = work["transaction_timestamp"].dt.hour.astype(int)
    work["day_of_week"] = work["transaction_timestamp"].dt.dayofweek.astype(int)
    work["is_weekend"] = (work["day_of_week"] >= 5).astype(int)
    work["is_unusual_hour"] = ((work["hour_of_day"] >= 0) & (work["hour_of_day"] <= 4)).astype(int)
    work["is_p2p"] = (work["transaction_type"].astype(str).str.upper() == "P2P").astype(int)

    if "device_type" not in work.columns:
        work["device_type"] = "Android"
    if "merchant_category" not in work.columns:
        work["merchant_category"] = np.where(work["is_p2p"] == 1, "Peer Transfer", "E-Commerce")
    if "is_new_device" not in work.columns:
        work["is_new_device"] = 0
    if "is_new_receiver" not in work.columns:
        work["is_new_receiver"] = 0

    work = work.sort_values("_orig_order").drop(columns=["_orig_order"]).reset_index(drop=True)
    return work


def _coalesce(*values: Any) -> Any:
    """Return the first non-None value (preserving valid numeric zeros)."""
    for v in values:
        if v is not None:
            return v
    return None


def build_single_transaction_features(payload: dict[str, Any], history_stats: dict[str, Any] | None = None) -> pd.DataFrame:
    """Build a 1-row feature DataFrame for real-time /fraud/predict requests."""
    stats = history_stats or {}
    amount = float(payload["amount"])
    txn_type = str(_coalesce(payload.get("transaction_type"), "P2P")).upper()
    device_type = str(_coalesce(payload.get("device_type"), "Android"))
    merchant_category = str(
        _coalesce(payload.get("merchant_category"), "Peer Transfer" if txn_type == "P2P" else "E-Commerce")
    )

    txns_5m = int(_coalesce(payload.get("transactions_last_5min"), 0))
    txns_1h = max(int(_coalesce(payload.get("transactions_last_1h"), stats.get("txns_last_1h"), txns_5m)), txns_5m)
    sender_avg = float(_coalesce(payload.get("sender_avg_amount"), stats.get("sender_avg_amount"), 1500.0))
    sender_cnt = int(_coalesce(payload.get("sender_txn_count"), stats.get("sender_txn_count"), 10))
    amt_1h = float(_coalesce(payload.get("amount_last_1h"), stats.get("amount_last_1h"), txns_1h * sender_avg))
    new_benef = int(
        _coalesce(payload.get("new_beneficiaries_24h"), stats.get("new_beneficiaries_24h"), payload.get("is_new_receiver"), 0)
    )

    ts = pd.to_datetime(payload.get("transaction_timestamp")) if payload.get("transaction_timestamp") else pd.Timestamp.now()
    hour = int(payload["hour_of_day"]) if payload.get("hour_of_day") is not None else int(ts.hour)
    dow = int(ts.dayofweek)
    is_weekend = int(dow >= 5)
    is_unusual_hour = int(0 <= hour <= 4)

    row = {
        "amount": amount,
        "log_amount": float(np.log1p(max(amount, 0.0))),
        "is_new_device": int(_coalesce(payload.get("is_new_device"), 0)),
        "is_new_receiver": int(_coalesce(payload.get("is_new_receiver"), 0)),
        "transaction_velocity": max(int(_coalesce(payload.get("transaction_velocity"), txns_1h)), txns_1h),
        "txns_last_5min": txns_5m,
        "txns_last_1h": txns_1h,
        "amount_last_1h": amt_1h,
        "sender_avg_amount": sender_avg,
        "sender_txn_count": sender_cnt,
        "amount_diff_from_avg": round(amount - sender_avg, 2),
        "amount_diff_ratio": round(amount / max(sender_avg, 1.0), 4),
        "new_beneficiaries_24h": new_benef,
        "hour_of_day": hour,
        "day_of_week": dow,
        "is_weekend": is_weekend,
        "is_unusual_hour": is_unusual_hour,
        "is_p2p": int(txn_type == "P2P"),
        "transaction_type": txn_type,
        "device_type": device_type,
        "merchant_category": merchant_category,
    }
    return pd.DataFrame([row], columns=FRAUD_FEATURE_COLUMNS)


def aggregate_daily_payments(df: pd.DataFrame, status_filter: str | None = "SUCCESS") -> pd.DataFrame:
    """Aggregate transaction records into a contiguous daily time series."""
    if df.empty:
        return pd.DataFrame(columns=["date", "transaction_count", "total_amount", "avg_amount"])

    work = df.copy()
    work["transaction_timestamp"] = pd.to_datetime(work["transaction_timestamp"])
    if status_filter:
        work = work[work["payment_status"].astype(str).str.upper() == status_filter.upper()]

    if work.empty:
        return pd.DataFrame(columns=["date", "transaction_count", "total_amount", "avg_amount"])

    daily = (
        work.set_index("transaction_timestamp")
        .resample("D")
        .agg(
            transaction_count=("transaction_id", "count"),
            total_amount=("amount", "sum"),
        )
        .asfreq("D", fill_value=0)
        .reset_index()
        .rename(columns={"transaction_timestamp": "date"})
    )
    daily["avg_amount"] = np.where(
        daily["transaction_count"] > 0,
        daily["total_amount"] / daily["transaction_count"],
        0.0,
    )
    daily["total_amount"] = daily["total_amount"].round(2)
    daily["avg_amount"] = daily["avg_amount"].round(2)
    return daily


def build_forecast_features(
    daily_df: pd.DataFrame,
    target_col: str,
    lags: tuple[int, ...] = (1, 2, 3, 7, 14),
    rolling_windows: tuple[int, ...] = (3, 7, 14, 30),
) -> tuple[pd.DataFrame, list[str]]:
    """Build strictly causal time-series features for daily payment volume/amount regression."""
    work = daily_df.sort_values("date").reset_index(drop=True).copy()
    work["date"] = pd.to_datetime(work["date"])

    feature_cols: list[str] = []

    for lag in lags:
        col = f"lag_{lag}"
        work[col] = work[target_col].shift(lag)
        feature_cols.append(col)

    shifted = work[target_col].shift(1)
    for win in rolling_windows:
        mean_col = f"roll_mean_{win}"
        work[mean_col] = shifted.rolling(window=win, min_periods=1).mean()
        feature_cols.append(mean_col)

    work["roll_std_7"] = shifted.rolling(window=7, min_periods=1).std().fillna(0.0)
    work["day_of_week"] = work["date"].dt.dayofweek
    work["day_of_month"] = work["date"].dt.day
    work["month"] = work["date"].dt.month
    work["is_weekend"] = (work["day_of_week"] >= 5).astype(int)
    work["is_payday_window"] = ((work["day_of_month"] >= 1) & (work["day_of_month"] <= 7)).astype(int)
    work["is_holiday"] = [
        int((int(m), int(d)) in INDIAN_FIXED_HOLIDAYS)
        for m, d in zip(work["month"], work["day_of_month"])
    ]
    work["dow_sin"] = np.sin(2 * np.pi * work["day_of_week"] / 7.0)
    work["dow_cos"] = np.cos(2 * np.pi * work["day_of_week"] / 7.0)
    work["trend_idx"] = np.arange(len(work), dtype=float)

    feature_cols.extend(
        [
            "roll_std_7",
            "day_of_week",
            "day_of_month",
            "month",
            "is_weekend",
            "is_payday_window",
            "is_holiday",
            "dow_sin",
            "dow_cos",
            "trend_idx",
        ]
    )
    return work, feature_cols
