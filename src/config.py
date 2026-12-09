"""Configuration loader for PaySense AI."""

from __future__ import annotations

import os
from functools import lru_cache
from pathlib import Path
from typing import Any

import yaml

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_CONFIG_PATH = PROJECT_ROOT / "configs" / "config.yaml"


def resolve_path(path_value: str | Path) -> Path:
    """Resolve a relative project path against PROJECT_ROOT."""
    p = Path(path_value)
    if p.is_absolute():
        return p
    return (PROJECT_ROOT / p).resolve()


@lru_cache(maxsize=1)
def load_config(config_path: str | Path | None = None) -> dict[str, Any]:
    """Load YAML configuration with environment variable overrides."""
    path = Path(config_path) if config_path else DEFAULT_CONFIG_PATH
    with open(path, "r", encoding="utf-8") as fh:
        cfg: dict[str, Any] = yaml.safe_load(fh) or {}

    if env_tracking := os.getenv("MLFLOW_TRACKING_URI"):
        cfg.setdefault("mlflow", {})["tracking_uri"] = env_tracking

    if env_artifacts := os.getenv("PAYSENSE_ARTIFACTS_DIR"):
        cfg.setdefault("paths", {})["artifacts_dir"] = env_artifacts
        cfg["paths"]["fraud_model_artifact"] = str(Path(env_artifacts) / "fraud_bundle.joblib")
        cfg["paths"]["forecast_model_artifact"] = str(Path(env_artifacts) / "forecast_bundle.joblib")
        cfg["paths"]["reference_stats_artifact"] = str(Path(env_artifacts) / "reference_stats.json")

    return cfg


def get_database_url() -> str:
    """Return SQLAlchemy database URL, defaulting to local SQLite."""
    return os.getenv("PAYSENSE_DATABASE_URL", f"sqlite:///{(PROJECT_ROOT / 'paysense.db').as_posix()}")


def get_mlflow_tracking_uri(cfg: dict[str, Any] | None = None) -> str:
    """Return MLflow tracking URI resolved cleanly for local SQLite or remote server."""
    config = cfg or load_config()
    uri = os.getenv("MLFLOW_TRACKING_URI") or config.get("mlflow", {}).get("tracking_uri", "sqlite:///./mlflow.db")
    if uri.startswith("sqlite:///./"):
        rel = uri.removeprefix("sqlite:///./")
        return f"sqlite:///{(PROJECT_ROOT / rel).as_posix()}"
    return uri
