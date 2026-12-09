"""Pytest fixtures providing isolated datasets, MLflow tracking, artifacts, and DB sessions."""

from __future__ import annotations

from pathlib import Path
import sys

import pytest
from sqlalchemy.orm import sessionmaker

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from api import database as db_module
from src.config import load_config
from src.data.synthetic_generator import generate_synthetic_upi_transactions


@pytest.fixture(scope="session")
def sample_upi_df():
    """Small deterministic synthetic UPI dataset (45 days, 1800 txns) for fast tests."""
    return generate_synthetic_upi_transactions(
        n_transactions=1800,
        n_days=45,
        n_users=120,
        n_merchants=40,
        fraud_rate=0.04,
        seed=123,
    )


@pytest.fixture()
def isolated_env(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    """Isolate database, artifacts directory, and MLflow tracking URI into tmp_path."""
    artifacts_dir = tmp_path / "artifacts"
    artifacts_dir.mkdir(parents=True, exist_ok=True)
    mlflow_db = tmp_path / "mlflow.db"
    app_db = tmp_path / "test_paysense.db"

    monkeypatch.setenv("PAYSENSE_ARTIFACTS_DIR", str(artifacts_dir))
    monkeypatch.setenv("MLFLOW_TRACKING_URI", f"sqlite:///{mlflow_db.as_posix()}")
    monkeypatch.setenv("PAYSENSE_DATABASE_URL", f"sqlite:///{app_db.as_posix()}")
    monkeypatch.setenv("PAYSENSE_SKIP_AUTO_SEED", "1")

    load_config.cache_clear()
    test_engine = db_module.create_db_engine(f"sqlite:///{app_db.as_posix()}")
    test_session_local = sessionmaker(autocommit=False, autoflush=False, bind=test_engine)
    db_module.init_db(test_engine)

    monkeypatch.setattr(db_module, "engine", test_engine)
    monkeypatch.setattr(db_module, "SessionLocal", test_session_local)

    yield {
        "tmp_path": tmp_path,
        "artifacts_dir": artifacts_dir,
        "mlflow_uri": f"sqlite:///{mlflow_db.as_posix()}",
        "session_local": test_session_local,
    }
    test_engine.dispose()
    load_config.cache_clear()
