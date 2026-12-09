"""Centralized MLflow experiment tracking, artifact logging, and Model Registry helpers."""

from __future__ import annotations

import inspect
import logging
from pathlib import Path
from typing import Any

import mlflow
from mlflow.models import infer_signature
from mlflow.tracking import MlflowClient

from src.config import get_mlflow_tracking_uri, load_config

logger = logging.getLogger(__name__)


def configure_mlflow(experiment_name: str, cfg: dict[str, Any] | None = None) -> tuple[str, MlflowClient]:
    """Configure MLflow tracking URI and ensure the target experiment exists."""
    tracking_uri = get_mlflow_tracking_uri(cfg)
    mlflow.set_tracking_uri(tracking_uri)
    client = MlflowClient(tracking_uri=tracking_uri)

    existing = client.get_experiment_by_name(experiment_name)
    if existing is None:
        mlflow.create_experiment(experiment_name)
    elif existing.lifecycle_stage == "deleted":
        client.restore_experiment(existing.experiment_id)

    mlflow.set_experiment(experiment_name)
    return tracking_uri, client


def safe_log_sklearn_model(
    model: Any,
    artifact_name: str,
    input_example: Any = None,
    predictions_example: Any = None,
) -> str:
    """Log a scikit-learn compatible model across both MLflow 2.x and 3.x APIs."""
    sig = inspect.signature(mlflow.sklearn.log_model)
    kwargs: dict[str, Any] = {
        "pip_requirements": [
            "scikit-learn",
            "xgboost",
            "lightgbm",
            "pandas",
            "numpy",
            "cloudpickle",
        ]
    }
    if "serialization_format" in sig.parameters:
        kwargs["serialization_format"] = mlflow.sklearn.SERIALIZATION_FORMAT_CLOUDPICKLE

    if input_example is not None:
        try:
            example = input_example.copy()
            if hasattr(example, "select_dtypes"):
                int_cols = list(example.select_dtypes(include=["integer"]).columns)
                if int_cols:
                    example[int_cols] = example[int_cols].astype("float64")
            kwargs["signature"] = infer_signature(example, predictions_example)
            kwargs["input_example"] = example
        except Exception:
            pass

    if "name" in sig.parameters:
        model_info = mlflow.sklearn.log_model(sk_model=model, name=artifact_name, **kwargs)
        return getattr(model_info, "model_uri", f"runs:/{mlflow.active_run().info.run_id}/{artifact_name}")

    mlflow.sklearn.log_model(sk_model=model, artifact_path=artifact_name, **kwargs)
    return f"runs:/{mlflow.active_run().info.run_id}/{artifact_name}"


def register_champion_model(
    client: MlflowClient,
    run_id: str,
    artifact_path: str,
    registered_name: str,
    tags: dict[str, str] | None = None,
    model_uri: str | None = None,
) -> str | None:
    """Register a logged MLflow model run and assign the 'champion' alias."""
    try:
        uri = model_uri or f"runs:/{run_id}/{artifact_path}"
        result = mlflow.register_model(model_uri=uri, name=registered_name)
        version = str(result.version)
        client.set_registered_model_alias(
            name=registered_name,
            alias="champion",
            version=version,
        )
        if tags:
            for k, v in tags.items():
                client.set_model_version_tag(
                    name=registered_name,
                    version=version,
                    key=k,
                    value=str(v),
                )
        return version
    except Exception as exc:
        logger.warning("MLflow model registration skipped/failed for %s: %s", registered_name, exc)
        return None


def list_experiment_runs(
    experiment_name: str,
    limit: int = 15,
    cfg: dict[str, Any] | None = None,
) -> list[dict[str, Any]]:
    """Return recent MLflow runs for an experiment for dashboard observability."""
    tracking_uri = get_mlflow_tracking_uri(cfg)
    client = MlflowClient(tracking_uri=tracking_uri)
    exp = client.get_experiment_by_name(experiment_name)
    if exp is None:
        return []

    runs = client.search_runs(
        experiment_ids=[exp.experiment_id],
        order_by=["attributes.start_time DESC"],
        max_results=limit,
    )
    out: list[dict[str, Any]] = []
    for r in runs:
        out.append(
            {
                "run_id": r.info.run_id,
                "run_name": r.info.run_name or r.data.tags.get("mlflow.runName", "run"),
                "status": r.info.status,
                "start_time": r.info.start_time,
                "metrics": {k: round(float(v), 4) for k, v in r.data.metrics.items()},
                "params": dict(r.data.params),
                "tags": {
                    k: v
                    for k, v in r.data.tags.items()
                    if not k.startswith("mlflow.")
                },
            }
        )
    return out


def get_registered_models_summary(cfg: dict[str, Any] | None = None) -> list[dict[str, Any]]:
    """Return registered models and their champion versions from MLflow Model Registry."""
    config = cfg or load_config()
    tracking_uri = get_mlflow_tracking_uri(config)
    client = MlflowClient(tracking_uri=tracking_uri)
    model_names = [
        config["mlflow"]["registered_fraud_model"],
        config["mlflow"]["registered_volume_model"],
        config["mlflow"]["registered_amount_model"],
    ]
    summaries: list[dict[str, Any]] = []
    for name in model_names:
        try:
            rm = client.get_registered_model(name)
            versions = client.search_model_versions(f"name='{name}'")
            latest = max(versions, key=lambda v: int(v.version)) if versions else None
            summaries.append(
                {
                    "name": rm.name,
                    "latest_version": latest.version if latest else None,
                    "aliases": dict(rm.aliases) if getattr(rm, "aliases", None) else {},
                    "status": latest.status if latest else "NONE",
                    "run_id": latest.run_id if latest else None,
                }
            )
        except Exception:
            summaries.append(
                {
                    "name": name,
                    "latest_version": None,
                    "aliases": {},
                    "status": "UNREGISTERED",
                    "run_id": None,
                }
            )
    return summaries


def log_figure_artifact(fig: Any, filename: str, output_dir: Path) -> Path:
    """Save a matplotlib figure locally and log it as an MLflow artifact."""
    output_dir.mkdir(parents=True, exist_ok=True)
    path = output_dir / filename
    fig.savefig(path, dpi=150, bbox_inches="tight")
    mlflow.log_artifact(str(path), artifact_path="plots")
    return path
