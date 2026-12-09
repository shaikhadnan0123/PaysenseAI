"""Synthetic Indian UPI transaction dataset generator with realistic seasonality and fraud rings."""

from __future__ import annotations

from datetime import datetime, timedelta
from pathlib import Path

import numpy as np
import pandas as pd

from src.config import load_config, resolve_path

MERCHANT_CATEGORIES = [
    "Groceries",
    "Food & Dining",
    "Utilities & Bills",
    "Travel & Transit",
    "Electronics",
    "Healthcare",
    "Entertainment",
    "Education",
    "E-Commerce",
]

CATEGORY_AMOUNT_PARAMS: dict[str, tuple[float, float]] = {
    "Groceries": (5.9, 0.65),
    "Food & Dining": (5.6, 0.60),
    "Utilities & Bills": (6.7, 0.70),
    "Travel & Transit": (6.4, 0.85),
    "Electronics": (8.3, 0.90),
    "Healthcare": (6.8, 0.75),
    "Entertainment": (5.8, 0.65),
    "Education": (7.6, 0.80),
    "E-Commerce": (6.9, 0.85),
    "Peer Transfer": (6.5, 0.95),
}

DEVICE_TYPES = ["Android", "iOS", "Web"]
DEVICE_WEIGHTS = [0.78, 0.19, 0.03]


def _daily_volume_multiplier(dt: pd.Timestamp, day_index: int) -> float:
    """Compute realistic UPI daily volume multiplier: growth + payday + weekend effects."""
    growth = 1.0 + 0.0018 * day_index
    # Weekend (Fri=4, Sat=5, Sun=6) activity boost
    dow = dt.dayofweek
    dow_factor = {0: 0.94, 1: 0.90, 2: 0.95, 3: 1.00, 4: 1.08, 5: 1.16, 6: 1.12}[dow]
    # Salary / bill-pay window (1st - 7th of month)
    payday_factor = 1.20 if dt.day <= 7 else (1.06 if 14 <= dt.day <= 16 else 0.96)
    return growth * dow_factor * payday_factor


def generate_synthetic_upi_transactions(
    n_transactions: int = 18000,
    n_days: int = 90,
    n_users: int = 650,
    n_merchants: int = 180,
    fraud_rate: float = 0.025,
    seed: int = 42,
    end_date: datetime | None = None,
) -> pd.DataFrame:
    """Generate an anonymized synthetic UPI transaction dataset.

    Generates chronologically ordered P2P/P2M transactions with realistic:
    - Day-of-week, payday-window, and upward trend seasonality
    - Sender baseline spending profiles, known devices, and frequent receivers
    - Multi-mode fraud scenarios (account takeover bursts, high-amount mule drains,
      late-night new-device transfers) plus legitimate edge cases so classifiers learn
      calibrated patterns instead of trivial rules.
    """
    rng = np.random.default_rng(seed)
    anchor_end = pd.Timestamp(end_date or datetime.now()).normalize() - pd.Timedelta(seconds=1)
    start_day = (anchor_end - pd.Timedelta(days=n_days - 1)).normalize()

    # Allocate daily transaction counts smoothly according to seasonal multipliers
    days = [start_day + pd.Timedelta(days=i) for i in range(n_days)]
    multipliers = np.array([_daily_volume_multiplier(d, i) for i, d in enumerate(days)], dtype=float)
    noisy_weights = multipliers * rng.normal(1.0, 0.06, size=n_days).clip(0.75, 1.35)
    probs = noisy_weights / noisy_weights.sum()
    daily_counts = rng.multinomial(n_transactions, probs)

    # Sender profiles
    user_ids = [f"USR_{i:04d}" for i in range(1, n_users + 1)]
    merchant_ids = [f"MER_{i:04d}" for i in range(1, n_merchants + 1)]
    merchant_cats = rng.choice(MERCHANT_CATEGORIES, size=n_merchants)
    merchant_cat_map = dict(zip(merchant_ids, merchant_cats))

    user_primary_device = {u: rng.choice(DEVICE_TYPES, p=DEVICE_WEIGHTS) for u in user_ids}
    user_spend_scale = {u: float(np.exp(rng.normal(0.0, 0.45))) for u in user_ids}
    user_known_devices: dict[str, set[str]] = {u: {user_primary_device[u]} for u in user_ids}
    user_known_receivers: dict[str, set[str]] = {u: set() for u in user_ids}
    user_recent_timestamps: dict[str, list[pd.Timestamp]] = {u: [] for u in user_ids}

    # Pre-seed a few regular receivers per user so not all early transactions are "new receiver"
    for u in user_ids:
        k_peers = int(rng.integers(2, 6))
        k_merchants = int(rng.integers(2, 7))
        peers = rng.choice(user_ids, size=k_peers, replace=False)
        merch = rng.choice(merchant_ids, size=k_merchants, replace=False)
        user_known_receivers[u].update(p for p in peers if p != u)
        user_known_receivers[u].update(merch)

    # Hour-of-day weights (Indian UPI peaks 10-14 and 18-22, quiet 01-05)
    hour_weights = np.array(
        [
            0.012, 0.007, 0.005, 0.005, 0.007, 0.015,
            0.030, 0.048, 0.062, 0.072, 0.078, 0.080,
            0.076, 0.068, 0.060, 0.056, 0.058, 0.066,
            0.076, 0.080, 0.068, 0.044, 0.025, 0.016,
        ],
        dtype=float,
    )
    hour_weights /= hour_weights.sum()

    # Build chronological event schedule: mix of normal events & fraud bursts
    raw_events: list[tuple[pd.Timestamp, bool, str | None]] = []
    for day_dt, count in zip(days, daily_counts):
        n_fraud_day = int(rng.binomial(count, fraud_rate))
        n_legit_day = count - n_fraud_day

        # Legitimate timestamps
        legit_hours = rng.choice(24, size=n_legit_day, p=hour_weights)
        legit_mins = rng.integers(0, 60, size=n_legit_day)
        legit_secs = rng.integers(0, 60, size=n_legit_day)
        for h, m, s in zip(legit_hours, legit_mins, legit_secs):
            ts = day_dt + pd.Timedelta(hours=int(h), minutes=int(m), seconds=int(s))
            raw_events.append((ts, False, None))

        # Fraud events: ~55% occur in short velocity bursts on a targeted victim account
        idx = 0
        while idx < n_fraud_day:
            is_burst = rng.random() < 0.55 and (n_fraud_day - idx) >= 2
            if is_burst:
                burst_len = int(min(rng.integers(2, 5), n_fraud_day - idx))
                victim = str(rng.choice(user_ids))
                # Fraud bursts skew toward late night / off-hours or afternoon spike
                if rng.random() < 0.45:
                    base_h = int(rng.choice([0, 1, 2, 3, 4, 23]))
                else:
                    base_h = int(rng.choice(24, p=hour_weights))
                base_ts = day_dt + pd.Timedelta(
                    hours=base_h,
                    minutes=int(rng.integers(0, 50)),
                    seconds=int(rng.integers(0, 60)),
                )
                for b in range(burst_len):
                    ts = base_ts + pd.Timedelta(seconds=int(b * rng.integers(25, 110)))
                    raw_events.append((ts, True, victim))
                idx += burst_len
            else:
                victim = str(rng.choice(user_ids))
                h = int(rng.choice([0, 1, 2, 3, 22, 23])) if rng.random() < 0.35 else int(rng.choice(24, p=hour_weights))
                ts = day_dt + pd.Timedelta(
                    hours=h,
                    minutes=int(rng.integers(0, 60)),
                    seconds=int(rng.integers(0, 60)),
                )
                raw_events.append((ts, True, victim))
                idx += 1

    # Strict chronological ordering before simulating stateful features
    raw_events.sort(key=lambda item: item[0])

    rows: list[dict[str, object]] = []
    for txn_idx, (ts, is_fraud, forced_sender) in enumerate(raw_events, start=1):
        sender = forced_sender or str(rng.choice(user_ids))
        scale = user_spend_scale[sender]

        if is_fraud:
            # Fraud patterns: P2P heavy, often new receiver, often new device, elevated amount
            txn_type = "P2P" if rng.random() < 0.78 else "P2M"
            if txn_type == "P2P":
                # Pick an unfamiliar peer most of the time
                candidate = f"EXT_{int(rng.integers(1000, 9999))}" if rng.random() < 0.75 else str(rng.choice(user_ids))
                while candidate == sender:
                    candidate = str(rng.choice(user_ids))
                receiver = candidate
                category = "Peer Transfer"
            else:
                receiver = str(rng.choice(merchant_ids))
                category = str(merchant_cat_map[receiver])

            # 60% new device on fraud, 40% existing (e.g. social engineering)
            if rng.random() < 0.62:
                alt_devices = [d for d in DEVICE_TYPES if d != user_primary_device[sender]]
                device = str(rng.choice(alt_devices))
            else:
                device = user_primary_device[sender]

            is_new_device = int(device not in user_known_devices[sender])
            is_new_receiver = int(receiver not in user_known_receivers[sender])

            # Amount inflation (1.8x to 7x normal, sometimes smaller probe transfers)
            mu, sigma = CATEGORY_AMOUNT_PARAMS[category]
            base_amt = np.exp(rng.normal(mu, sigma)) * scale
            multiplier = rng.uniform(0.4, 1.3) if rng.random() < 0.15 else rng.uniform(2.2, 6.8)
            amount = float(np.clip(round(base_amt * multiplier, 2), 10.0, 99500.0))

            # Fraud attempts fail/reverse slightly more often due to bank checks
            status = str(rng.choice(["SUCCESS", "FAILED", "PENDING", "REVERSED"], p=[0.84, 0.10, 0.03, 0.03]))
        else:
            txn_type = "P2P" if rng.random() < 0.48 else "P2M"
            known_list = list(user_known_receivers[sender])
            if txn_type == "P2P":
                if known_list and rng.random() < 0.78:
                    peer_known = [r for r in known_list if r.startswith("USR_")]
                    receiver = str(rng.choice(peer_known)) if peer_known else str(rng.choice(user_ids))
                else:
                    receiver = str(rng.choice(user_ids))
                while receiver == sender:
                    receiver = str(rng.choice(user_ids))
                category = "Peer Transfer"
            else:
                if known_list and rng.random() < 0.80:
                    merch_known = [r for r in known_list if r.startswith("MER_")]
                    receiver = str(rng.choice(merch_known)) if merch_known else str(rng.choice(merchant_ids))
                else:
                    receiver = str(rng.choice(merchant_ids))
                category = str(merchant_cat_map[receiver])

            # Occasional legitimate device switch (~3.5%)
            if rng.random() < 0.035:
                device = str(rng.choice(DEVICE_TYPES, p=DEVICE_WEIGHTS))
            else:
                device = user_primary_device[sender]

            is_new_device = int(device not in user_known_devices[sender])
            is_new_receiver = int(receiver not in user_known_receivers[sender])

            mu, sigma = CATEGORY_AMOUNT_PARAMS[category]
            amount = float(np.clip(round(np.exp(rng.normal(mu, sigma)) * scale, 2), 1.0, 95000.0))

            # Higher amounts/peak hours have slightly elevated transient failures
            fail_prob = 0.035 + (0.015 if amount > 20000 else 0.0)
            status = str(
                rng.choice(
                    ["SUCCESS", "FAILED", "PENDING", "REVERSED"],
                    p=[1.0 - fail_prob - 0.015 - 0.012, fail_prob, 0.015, 0.012],
                )
            )

        # Compute prior 1-hour velocity strictly before updating history
        cutoff_1h = ts - pd.Timedelta(hours=1)
        recent_list = [t for t in user_recent_timestamps[sender] if t >= cutoff_1h]
        txn_velocity = len(recent_list)
        recent_list.append(ts)
        user_recent_timestamps[sender] = recent_list

        # Update user history ONLY for legitimate completed flows (or gradually for devices)
        if status == "SUCCESS" and not is_fraud:
            user_known_receivers[sender].add(receiver)
            if rng.random() < 0.65:
                user_known_devices[sender].add(device)

        rows.append(
            {
                "transaction_id": f"TXN_{txn_idx:06d}",
                "transaction_timestamp": ts.strftime("%Y-%m-%d %H:%M:%S"),
                "sender_id": sender,
                "receiver_id": receiver,
                "amount": amount,
                "transaction_type": txn_type,
                "payment_status": status,
                "device_type": device,
                "merchant_category": category,
                "is_new_device": is_new_device,
                "is_new_receiver": is_new_receiver,
                "transaction_velocity": txn_velocity,
                "is_fraud": int(is_fraud),
            }
        )

    return pd.DataFrame(rows)


def generate_and_save_synthetic_data(output_path: str | Path | None = None) -> Path:
    """Generate synthetic UPI CSV using config.yaml parameters and save to disk."""
    cfg = load_config()
    gen_cfg = cfg["synthetic_data"]
    dest = Path(output_path) if output_path else resolve_path(cfg["paths"]["synthetic_data"])
    dest.parent.mkdir(parents=True, exist_ok=True)

    df = generate_synthetic_upi_transactions(
        n_transactions=int(gen_cfg["n_transactions"]),
        n_days=int(gen_cfg["n_days"]),
        n_users=int(gen_cfg["n_users"]),
        n_merchants=int(gen_cfg["n_merchants"]),
        fraud_rate=float(gen_cfg["fraud_rate"]),
        seed=int(gen_cfg["seed"]),
    )
    df.to_csv(dest, index=False)
    return dest
