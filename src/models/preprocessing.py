"""Preprocessing pipeline and Model C: Calibrated Transaction Risk Scoring."""

from __future__ import annotations

from typing import Any

from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from src.config import load_config
from src.features.feature_engineering import FRAUD_CATEGORICAL_FEATURES, FRAUD_NUMERIC_FEATURES


def build_fraud_preprocessor() -> ColumnTransformer:
    """Create a scikit-learn ColumnTransformer for numeric and categorical UPI features."""
    numeric_pipe = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
        ]
    )
    categorical_pipe = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("encoder", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
        ]
    )
    return ColumnTransformer(
        transformers=[
            ("num", numeric_pipe, FRAUD_NUMERIC_FEATURES),
            ("cat", categorical_pipe, FRAUD_CATEGORICAL_FEATURES),
        ],
        remainder="drop",
    )


def compute_transaction_risk_score(
    fraud_probability: float,
    features_row: dict[str, Any],
    decision_threshold: float = 0.5,
    cfg: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Model C: Combine calibrated ML probability with interpretable risk indicators.

    Produces a 0-100 risk score, risk level (LOW/MEDIUM/HIGH), review recommendation,
    and human-readable indicators. Intended to trigger human review, not automatic accusation.
    """
    config = cfg or load_config()
    risk_cfg = config.get("risk_scoring", {})
    w_model = float(risk_cfg.get("model_probability_weight", 0.72))
    w_rule = float(risk_cfg.get("rule_score_weight", 0.28))
    thresholds = risk_cfg.get("thresholds", {})
    low_max = int(thresholds.get("low_max", 35))
    medium_max = int(thresholds.get("medium_max", 69))
    rules_cfg = risk_cfg.get("rules", {})

    amount = float(features_row.get("amount", 0.0))
    ratio = float(features_row.get("amount_diff_ratio", 1.0))
    is_new_device = int(features_row.get("is_new_device", 0))
    is_new_receiver = int(features_row.get("is_new_receiver", 0))
    txns_5m = int(features_row.get("txns_last_5min", 0))
    txns_1h = int(features_row.get("txns_last_1h", 0))
    is_unusual_hour = int(features_row.get("is_unusual_hour", 0))
    txn_type = str(features_row.get("transaction_type", "P2P")).upper()

    indicators: list[str] = []
    rule_points = 0.0

    high_amt_mult = float(rules_cfg.get("high_amount_multiplier", 3.0))
    if ratio >= high_amt_mult or amount >= 25000.0:
        indicators.append("Unusually high transaction amount relative to baseline")
        rule_points += 0.30

    if is_new_device == 1:
        indicators.append("Unrecognized or newly observed device")
        rule_points += 0.22

    if is_new_receiver == 1:
        indicators.append("First-time receiver / new payee")
        rule_points += 0.16

    if txns_5m >= 3:
        indicators.append(f"Multiple rapid transactions in short window ({txns_5m} in 5 min)")
        rule_points += 0.24
    elif txns_1h >= 5:
        indicators.append(f"High hourly transaction frequency ({txns_1h} in 1 h)")
        rule_points += 0.24

    if is_unusual_hour == 1:
        indicators.append("Late-night / unusual transaction hour (00:00–04:59)")
        rule_points += 0.12

    if txn_type == "P2P" and amount >= 10000.0 and is_new_receiver == 1:
        indicators.append("High-value P2P transfer to unfamiliar peer")
        rule_points += 0.12

    rule_score = min(1.0, rule_points)
    prob = float(max(0.0, min(1.0, fraud_probability)))
    blended = (w_model * prob) + (w_rule * rule_score)

    # Ensure predictions crossing the tuned classifier threshold are never underestimated as LOW
    if prob >= decision_threshold and blended < 0.55:
        blended = max(blended, 0.55 + (prob - decision_threshold) * 0.45)

    risk_score = int(round(max(0.0, min(1.0, blended)) * 100))

    if risk_score <= low_max:
        risk_level = "LOW"
        recommendation = "ALLOW"
    elif risk_score <= medium_max:
        risk_level = "MEDIUM"
        recommendation = "STEP_UP_VERIFICATION"
    else:
        risk_level = "HIGH"
        recommendation = "MANUAL_REVIEW"

    if not indicators:
        indicators.append("Transaction aligns with typical sender activity")

    return {
        "fraud_probability": round(prob, 4),
        "rule_risk_component": round(rule_score, 4),
        "risk_score": risk_score,
        "risk_level": risk_level,
        "recommendation": recommendation,
        "risk_indicators": indicators,
        "advisory_note": "Calibrated risk estimate to prioritize analyst review; not an automated fraud determination.",
    }
