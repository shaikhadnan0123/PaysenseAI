"""Model A & C: Fraud detection training, probability calibration, threshold tuning, and MLflow logging."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import mlflow
import numpy as np
import pandas as pd
from sklearn.ensemble import IsolationForest, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    average_precision_score,
    confusion_matrix,
    f1_score,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.pipeline import Pipeline
from xgboost import XGBClassifier

from src.config import load_config, resolve_path
from src.features.feature_engineering import (
    FRAUD_FEATURE_COLUMNS,
    build_single_transaction_features,
    engineer_fraud_features,
)
from src.models.mlflow_utils import (
    configure_mlflow,
    log_figure_artifact,
    register_champion_model,
    safe_log_sklearn_model,
)
from src.models.preprocessing import build_fraud_preprocessor, compute_transaction_risk_score
from src.monitoring.model_monitor import build_reference_statistics, save_reference_statistics


class PlattCalibrator:
    """Version-independent Platt sigmoid calibrator fitted on validation logits."""

    def __init__(self) -> None:
        self._lr = LogisticRegression(C=1.0, max_iter=500)
        self._fitted = False

    @staticmethod
    def _to_logits(probs: np.ndarray) -> np.ndarray:
        clipped = np.clip(np.asarray(probs, dtype=float), 1e-6, 1.0 - 1e-6)
        return np.log(clipped / (1.0 - clipped)).reshape(-1, 1)

    def fit(self, raw_probs: np.ndarray, y_true: np.ndarray) -> "PlattCalibrator":
        if len(np.unique(y_true)) < 2:
            self._fitted = False
            return self
        self._lr.fit(self._to_logits(raw_probs), y_true)
        self._fitted = True
        return self

    def predict_proba(self, raw_probs: np.ndarray) -> np.ndarray:
        arr = np.clip(np.asarray(raw_probs, dtype=float), 0.0, 1.0)
        if not self._fitted:
            return arr
        return self._lr.predict_proba(self._to_logits(arr))[:, 1]


def _evaluate_binary_predictions(
    y_true: np.ndarray,
    probs: np.ndarray,
    threshold: float,
) -> dict[str, Any]:
    preds = (probs >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_true, preds, labels=[0, 1]).ravel()
    fpr = float(fp / max(fp + tn, 1))
    pr_auc = float(average_precision_score(y_true, probs)) if len(np.unique(y_true)) > 1 else 0.0
    roc_auc = float(roc_auc_score(y_true, probs)) if len(np.unique(y_true)) > 1 else 0.5
    return {
        "pr_auc": round(pr_auc, 4),
        "roc_auc": round(roc_auc, 4),
        "precision": round(float(precision_score(y_true, preds, zero_division=0)), 4),
        "recall": round(float(recall_score(y_true, preds, zero_division=0)), 4),
        "f1": round(float(f1_score(y_true, preds, zero_division=0)), 4),
        "fpr": round(fpr, 4),
        "tn": int(tn),
        "fp": int(fp),
        "fn": int(fn),
        "tp": int(tp),
    }


def _tune_threshold(
    y_val: np.ndarray,
    val_probs: np.ndarray,
    min_precision_floor: float = 0.50,
) -> float:
    """Tune classification threshold on validation probabilities to maximize F1."""
    if len(np.unique(y_val)) < 2:
        return 0.50

    precisions, recalls, thresholds = precision_recall_curve(y_val, val_probs)
    if len(thresholds) == 0:
        return 0.50

    best_thresh = 0.50
    best_f1 = -1.0
    for p, r, t in zip(precisions[:-1], recalls[:-1], thresholds):
        if p < min_precision_floor:
            continue
        f1 = (2 * p * r) / max(p + r, 1e-9)
        if f1 > best_f1:
            best_f1 = f1
            best_thresh = float(t)

    # Fallback without precision floor if nothing met floor
    if best_f1 < 0:
        f1_scores = (2 * precisions[:-1] * recalls[:-1]) / np.maximum(precisions[:-1] + recalls[:-1], 1e-9)
        best_idx = int(np.argmax(f1_scores))
        best_thresh = float(thresholds[best_idx])

    return round(float(np.clip(best_thresh, 0.15, 0.90)), 4)


def _create_fraud_diagnostic_figure(
    y_test: np.ndarray,
    test_probs: np.ndarray,
    metrics: dict[str, Any],
    model_name: str,
) -> plt.Figure:
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2))
    prec, rec, _ = precision_recall_curve(y_test, test_probs)
    axes[0].plot(rec, prec, color="#0ea5e9", lw=2, label=f"PR-AUC = {metrics['pr_auc']:.3f}")
    axes[0].set_title(f"{model_name} — Precision-Recall Curve")
    axes[0].set_xlabel("Recall")
    axes[0].set_ylabel("Precision")
    axes[0].legend(loc="lower left")
    axes[0].grid(alpha=0.25)

    cm = np.array([[metrics["tn"], metrics["fp"]], [metrics["fn"], metrics["tp"]]])
    axes[1].imshow(cm, cmap="Blues")
    axes[1].set_title("Test Confusion Matrix")
    axes[1].set_xticks([0, 1], ["Legit (0)", "Fraud (1)"])
    axes[1].set_yticks([0, 1], ["Legit (0)", "Fraud (1)"])
    for i in range(2):
        for j in range(2):
            axes[1].text(j, i, str(cm[i, j]), ha="center", va="center", color="black", fontsize=12)

    fig.tight_layout()
    return fig


def train_fraud_models(
    df: pd.DataFrame,
    cfg: dict[str, Any] | None = None,
    log_to_mlflow: bool = True,
    save_artifacts: bool = True,
) -> dict[str, Any]:
    """Train Logistic Regression, Random Forest, XGBoost, and Isolation Forest chronologically.

    Logs all candidates to MLflow, calibrates probabilities on validation split, tunes
    the classification threshold, registers the champion model, and exports artifacts.
    """
    config = cfg or load_config()
    f_cfg = config["fraud_model"]
    seed = int(f_cfg["random_state"])
    min_prec = float(f_cfg.get("min_precision_floor", 0.50))

    feat_df = engineer_fraud_features(df)
    feat_df = feat_df.sort_values("transaction_timestamp").reset_index(drop=True)

    if "is_fraud" not in feat_df.columns or feat_df["is_fraud"].nunique() < 2:
        raise ValueError("Training data must include binary 'is_fraud' labels with both classes.")

    n = len(feat_df)
    train_end = int(n * float(f_cfg["chronological_train_ratio"]))
    val_end = int(n * (float(f_cfg["chronological_train_ratio"]) + float(f_cfg["chronological_val_ratio"])))

    train_df = feat_df.iloc[:train_end].copy()
    val_df = feat_df.iloc[train_end:val_end].copy()
    test_df = feat_df.iloc[val_end:].copy()

    X_train = train_df[FRAUD_FEATURE_COLUMNS]
    y_train = train_df["is_fraud"].to_numpy(dtype=int)
    X_val = val_df[FRAUD_FEATURE_COLUMNS]
    y_val = val_df["is_fraud"].to_numpy(dtype=int)
    X_test = test_df[FRAUD_FEATURE_COLUMNS]
    y_test = test_df["is_fraud"].to_numpy(dtype=int)

    n_pos = max(int((y_train == 1).sum()), 1)
    n_neg = max(int((y_train == 0).sum()), 1)
    pos_weight = round(n_neg / n_pos, 2)

    candidates: list[tuple[str, str, Any, dict[str, Any]]] = [
        (
            "LogisticRegression",
            "supervised",
            LogisticRegression(class_weight="balanced", max_iter=1000, random_state=seed),
            {"class_weight": "balanced", "max_iter": 1000},
        ),
        (
            "RandomForest",
            "supervised",
            RandomForestClassifier(
                n_estimators=180,
                max_depth=12,
                min_samples_leaf=2,
                class_weight="balanced_subsample",
                random_state=seed,
                n_jobs=1,
            ),
            {"n_estimators": 180, "max_depth": 12, "class_weight": "balanced_subsample"},
        ),
        (
            "XGBoost",
            "supervised",
            XGBClassifier(
                n_estimators=220,
                max_depth=5,
                learning_rate=0.06,
                subsample=0.85,
                colsample_bytree=0.85,
                scale_pos_weight=pos_weight,
                eval_metric="aucpr",
                random_state=seed,
                n_jobs=4,
            ),
            {"n_estimators": 220, "max_depth": 5, "learning_rate": 0.06, "scale_pos_weight": pos_weight},
        ),
        (
            "IsolationForest",
            "unsupervised",
            IsolationForest(
                n_estimators=150,
                contamination=float(f_cfg.get("isolation_forest_contamination", 0.03)),
                random_state=seed,
                n_jobs=1,
            ),
            {"n_estimators": 150, "contamination": f_cfg.get("isolation_forest_contamination", 0.03)},
        ),
    ]

    mlflow_client = None
    if log_to_mlflow:
        _, mlflow_client = configure_mlflow(config["mlflow"]["fraud_experiment"], config)

    artifacts_dir = resolve_path(config["paths"]["artifacts_dir"])
    plot_dir = artifacts_dir / "plots"

    results: list[dict[str, Any]] = []
    trained_objects: dict[str, dict[str, Any]] = {}

    for name, kind, estimator, params in candidates:
        preprocessor = build_fraud_preprocessor()
        pipe = Pipeline(steps=[("preprocessor", preprocessor), ("model", estimator)])

        if kind == "supervised":
            pipe.fit(X_train, y_train)
            val_raw = pipe.predict_proba(X_val)[:, 1]
            test_raw = pipe.predict_proba(X_test)[:, 1]
            calibrator = PlattCalibrator().fit(val_raw, y_val)
            val_probs = calibrator.predict_proba(val_raw)
            test_probs = calibrator.predict_proba(test_raw)
        else:
            pipe.fit(X_train)
            # Invert IsolationForest decision_function so higher = more anomalous, mapped via sigmoid
            val_scores = -pipe.decision_function(X_val)
            test_scores = -pipe.decision_function(X_test)
            val_probs = 1.0 / (1.0 + np.exp(-3.0 * val_scores))
            test_probs = 1.0 / (1.0 + np.exp(-3.0 * test_scores))
            calibrator = PlattCalibrator()

        threshold = _tune_threshold(y_val, val_probs, min_precision_floor=min_prec)
        val_metrics = _evaluate_binary_predictions(y_val, val_probs, threshold)
        test_metrics = _evaluate_binary_predictions(y_test, test_probs, threshold)

        run_id: str | None = None
        logged_model_uri: str | None = None
        if log_to_mlflow:
            with mlflow.start_run(run_name=name) as run:
                run_id = run.info.run_id
                mlflow.set_tags({"pipeline": "fraud_detection", "model_kind": kind, "direction": "upi"})
                mlflow.log_params(
                    {
                        **params,
                        "train_rows": len(train_df),
                        "val_rows": len(val_df),
                        "test_rows": len(test_df),
                        "fraud_rate_train": round(float(y_train.mean()), 4),
                        "tuned_threshold": threshold,
                    }
                )
                mlflow.log_metrics(
                    {
                        "val_pr_auc": val_metrics["pr_auc"],
                        "val_f1": val_metrics["f1"],
                        "test_pr_auc": test_metrics["pr_auc"],
                        "test_roc_auc": test_metrics["roc_auc"],
                        "test_precision": test_metrics["precision"],
                        "test_recall": test_metrics["recall"],
                        "test_f1": test_metrics["f1"],
                        "test_fpr": test_metrics["fpr"],
                    }
                )
                fig = _create_fraud_diagnostic_figure(y_test, test_probs, test_metrics, name)
                log_figure_artifact(fig, f"fraud_{name.lower()}_eval.png", plot_dir)
                plt.close(fig)
                logged_model_uri = safe_log_sklearn_model(
                    pipe,
                    artifact_name="model",
                    input_example=X_train.head(3),
                    predictions_example=val_probs[:3],
                )

        trained_objects[name] = {
            "pipeline": pipe,
            "calibrator": calibrator,
            "threshold": threshold,
            "kind": kind,
            "run_id": run_id,
            "model_uri": logged_model_uri,
            "val_metrics": val_metrics,
            "test_metrics": test_metrics,
        }
        results.append(
            {
                "model_name": name,
                "kind": kind,
                "threshold": threshold,
                "run_id": run_id,
                "val_pr_auc": val_metrics["pr_auc"],
                **{f"test_{k}": v for k, v in test_metrics.items()},
            }
        )

    supervised_names = [n for n, info in trained_objects.items() if info["kind"] == "supervised"]
    champion_name = max(
        supervised_names,
        key=lambda n: (trained_objects[n]["val_metrics"]["pr_auc"], trained_objects[n]["val_metrics"]["f1"]),
    )
    champ = trained_objects[champion_name]

    registered_version: str | None = None
    if log_to_mlflow and mlflow_client and champ["run_id"]:
        registered_version = register_champion_model(
            client=mlflow_client,
            run_id=champ["run_id"],
            artifact_path="model",
            registered_name=config["mlflow"]["registered_fraud_model"],
            tags={
                "algorithm": champion_name,
                "test_pr_auc": str(champ["test_metrics"]["pr_auc"]),
                "test_f1": str(champ["test_metrics"]["f1"]),
            },
            model_uri=champ["model_uri"],
        )

    bundle = {
        "model_name": champion_name,
        "model_version": registered_version,
        "mlflow_run_id": champ["run_id"],
        "pipeline": champ["pipeline"],
        "calibrator": champ["calibrator"],
        "threshold": champ["threshold"],
        "feature_columns": FRAUD_FEATURE_COLUMNS,
        "default_sender_avg": round(float(train_df["amount"].mean()), 2),
        "test_metrics": champ["test_metrics"],
        "comparison": results,
    }

    artifact_path: Path | None = None
    ref_stats_path: Path | None = None
    if save_artifacts:
        artifact_path = resolve_path(config["paths"]["fraud_model_artifact"])
        artifact_path.parent.mkdir(parents=True, exist_ok=True)
        joblib.dump(bundle, artifact_path)

        drift_cols = config.get("monitoring", {}).get("drift_features", [])
        ref_stats = build_reference_statistics(train_df, drift_cols)
        ref_stats_path = save_reference_statistics(ref_stats)

    return {
        "champion_model": champion_name,
        "model_version": registered_version,
        "champion_run_id": champ["run_id"],
        "threshold": champ["threshold"],
        "test_metrics": champ["test_metrics"],
        "results": results,
        "artifact_path": str(artifact_path) if artifact_path else None,
        "reference_stats_path": str(ref_stats_path) if ref_stats_path else None,
        "bundle": bundle,
    }


def load_fraud_bundle(path: str | Path | None = None) -> dict[str, Any]:
    """Load persisted fraud detection bundle from disk."""
    cfg = load_config()
    src_path = Path(path) if path else resolve_path(cfg["paths"]["fraud_model_artifact"])
    if not src_path.exists():
        raise FileNotFoundError(f"Fraud model bundle not found at {src_path}")
    return joblib.load(src_path)


def score_single_transaction(
    bundle: dict[str, Any],
    payload: dict[str, Any],
    history_stats: dict[str, Any] | None = None,
    cfg: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Score a single transaction payload and return Model C calibrated risk score."""
    stats = dict(history_stats or {})
    stats.setdefault("sender_avg_amount", bundle.get("default_sender_avg", 1500.0))
    feat_df = build_single_transaction_features(payload, history_stats=stats)
    raw_prob = float(bundle["pipeline"].predict_proba(feat_df)[:, 1][0])
    cal_prob = float(bundle["calibrator"].predict_proba(np.array([raw_prob]))[0])

    risk_out = compute_transaction_risk_score(
        fraud_probability=cal_prob,
        features_row=feat_df.iloc[0].to_dict(),
        decision_threshold=float(bundle.get("threshold", 0.5)),
        cfg=cfg,
    )
    return {
        **risk_out,
        "model_name": bundle.get("model_name", "XGBoost"),
        "model_version": bundle.get("model_version"),
        "mlflow_run_id": bundle.get("mlflow_run_id"),
    }


def score_transactions_batch(
    bundle: dict[str, Any],
    df: pd.DataFrame,
    cfg: dict[str, Any] | None = None,
) -> pd.DataFrame:
    """Compute features and calibrated risk scores for a batch of transactions."""
    if df.empty:
        return df.copy()
    feat_df = engineer_fraud_features(df, default_avg_amount=float(bundle.get("default_sender_avg", 1500.0)))
    raw_probs = bundle["pipeline"].predict_proba(feat_df[FRAUD_FEATURE_COLUMNS])[:, 1]
    cal_probs = bundle["calibrator"].predict_proba(raw_probs)
    threshold = float(bundle.get("threshold", 0.5))

    risk_rows = [
        compute_transaction_risk_score(
            fraud_probability=float(p),
            features_row=feat_df.iloc[idx].to_dict(),
            decision_threshold=threshold,
            cfg=cfg,
        )
        for idx, p in enumerate(cal_probs)
    ]
    out = feat_df.copy()
    out["fraud_probability"] = [r["fraud_probability"] for r in risk_rows]
    out["risk_score"] = [r["risk_score"] for r in risk_rows]
    out["risk_level"] = [r["risk_level"] for r in risk_rows]
    out["recommendation"] = [r["recommendation"] for r in risk_rows]
    out["risk_indicators"] = [r["risk_indicators"] for r in risk_rows]
    return out
