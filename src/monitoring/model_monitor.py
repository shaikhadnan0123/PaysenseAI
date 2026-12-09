"""Feature drift (PSI & KS test), prediction drift, and API latency monitoring."""

from __future__ import annotations

from collections import deque
import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from scipy.stats import ks_2samp

from src.config import load_config, resolve_path


def compute_psi(expected: np.ndarray, actual: np.ndarray, bins: int = 10) -> float:
    """Compute Population Stability Index (PSI) between reference and current arrays."""
    exp = np.asarray(expected, dtype=float)
    act = np.asarray(actual, dtype=float)
    exp = exp[np.isfinite(exp)]
    act = act[np.isfinite(act)]
    if len(exp) == 0 or len(act) == 0:
        return 0.0

    unique_vals = np.unique(exp)
    if len(unique_vals) <= 3:
        # Discrete / binary feature handling
        cats = np.unique(np.concatenate([exp, act]))
        exp_counts = np.array([(exp == c).sum() for c in cats], dtype=float)
        act_counts = np.array([(act == c).sum() for c in cats], dtype=float)
    else:
        quantiles = np.linspace(0, 100, bins + 1)
        edges = np.unique(np.percentile(exp, quantiles))
        if len(edges) < 2:
            return 0.0
        edges[0] = -np.inf
        edges[-1] = np.inf
        exp_counts, _ = np.histogram(exp, bins=edges)
        act_counts, _ = np.histogram(act, bins=edges)

    eps = 1e-6
    exp_pct = np.clip(exp_counts / max(exp_counts.sum(), 1.0), eps, None)
    act_pct = np.clip(act_counts / max(act_counts.sum(), 1.0), eps, None)
    psi = float(np.sum((act_pct - exp_pct) * np.log(act_pct / exp_pct)))
    return round(max(0.0, psi), 4)


def build_reference_statistics(feature_df: pd.DataFrame, feature_names: list[str]) -> dict[str, Any]:
    """Capture baseline distributions for drift monitoring."""
    stats: dict[str, Any] = {"n_reference": int(len(feature_df)), "features": {}}
    for feat in feature_names:
        if feat not in feature_df.columns:
            continue
        vals = pd.to_numeric(feature_df[feat], errors="coerce").dropna().to_numpy(dtype=float)
        if len(vals) == 0:
            continue
        # Store compact quantile sample (up to 1000 values) for fast PSI/KS checks
        sample = (
            np.random.default_rng(42).choice(vals, size=min(1000, len(vals)), replace=False)
            if len(vals) > 1000
            else vals
        )
        stats["features"][feat] = {
            "mean": round(float(np.mean(vals)), 4),
            "std": round(float(np.std(vals)), 4),
            "p50": round(float(np.percentile(vals, 50)), 4),
            "p95": round(float(np.percentile(vals, 95)), 4),
            "sample": [round(float(x), 4) for x in sample],
        }
    return stats


def save_reference_statistics(stats: dict[str, Any], path: str | Path | None = None) -> Path:
    cfg = load_config()
    dest = Path(path) if path else resolve_path(cfg["paths"]["reference_stats_artifact"])
    dest.parent.mkdir(parents=True, exist_ok=True)
    with open(dest, "w", encoding="utf-8") as fh:
        json.dump(stats, fh, indent=2)
    return dest


def evaluate_feature_drift(
    current_df: pd.DataFrame,
    reference_stats: dict[str, Any],
    cfg: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Compare current batch feature distributions against training reference via PSI and KS."""
    config = cfg or load_config()
    mon_cfg = config.get("monitoring", {})
    psi_warn = float(mon_cfg.get("psi_warning_threshold", 0.10))
    psi_alert = float(mon_cfg.get("psi_alert_threshold", 0.25))

    ref_features = reference_stats.get("features", {})
    feature_reports: list[dict[str, Any]] = []
    overall_status = "HEALTHY"

    for feat, ref in ref_features.items():
        if feat not in current_df.columns:
            continue
        cur_vals = pd.to_numeric(current_df[feat], errors="coerce").dropna().to_numpy(dtype=float)
        ref_sample = np.asarray(ref.get("sample", []), dtype=float)
        if len(cur_vals) < 5 or len(ref_sample) < 5:
            continue

        psi = compute_psi(ref_sample, cur_vals)
        ks_stat, ks_p = ks_2samp(ref_sample, cur_vals)

        if psi >= psi_alert:
            status = "DRIFT_ALERT"
            overall_status = "DRIFT_ALERT"
        elif psi >= psi_warn:
            status = "WARNING"
            if overall_status == "HEALTHY":
                overall_status = "WARNING"
        else:
            status = "HEALTHY"

        feature_reports.append(
            {
                "feature": feat,
                "psi": psi,
                "ks_statistic": round(float(ks_stat), 4),
                "ks_p_value": round(float(ks_p), 4),
                "reference_mean": ref["mean"],
                "current_mean": round(float(np.mean(cur_vals)), 4),
                "status": status,
            }
        )

    return {
        "overall_status": overall_status,
        "n_reference": reference_stats.get("n_reference", 0),
        "n_current": int(len(current_df)),
        "psi_thresholds": {"warning": psi_warn, "alert": psi_alert},
        "features": feature_reports,
    }


class LatencyTracker:
    """In-memory rolling API request latency & error rate tracker."""

    def __init__(self, maxlen: int = 500) -> None:
        self._latencies_ms: deque[float] = deque(maxlen=maxlen)
        self._errors: int = 0
        self._total: int = 0

    def record(self, latency_ms: float, is_error: bool = False) -> None:
        self._latencies_ms.append(float(latency_ms))
        self._total += 1
        if is_error:
            self._errors += 1

    def summary(self) -> dict[str, Any]:
        arr = np.asarray(list(self._latencies_ms), dtype=float)
        if len(arr) == 0:
            return {
                "total_requests": self._total,
                "error_count": self._errors,
                "error_rate_pct": 0.0,
                "avg_latency_ms": 0.0,
                "p95_latency_ms": 0.0,
            }
        return {
            "total_requests": self._total,
            "error_count": self._errors,
            "error_rate_pct": round((self._errors / max(self._total, 1)) * 100.0, 2),
            "avg_latency_ms": round(float(np.mean(arr)), 2),
            "p95_latency_ms": round(float(np.percentile(arr, 95)), 2),
        }
