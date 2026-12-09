"""SQLAlchemy ORM models and database session management (PostgreSQL / SQLite)."""

from __future__ import annotations

from datetime import datetime, timezone
import json
from typing import Generator

from sqlalchemy import Column, DateTime, Float, Integer, String, Text, create_engine
from sqlalchemy.orm import DeclarativeBase, Session, sessionmaker

from src.config import get_database_url


class Base(DeclarativeBase):
    """Declarative base for PaySense ORM models."""


class TransactionRecord(Base):
    """Stored UPI transaction record with optional ML risk metadata."""

    __tablename__ = "transactions"

    id = Column(Integer, primary_key=True, autoincrement=True)
    transaction_id = Column(String(64), unique=True, index=True, nullable=False)
    transaction_timestamp = Column(DateTime, index=True, nullable=False)
    sender_id = Column(String(64), index=True, nullable=False)
    receiver_id = Column(String(64), index=True, nullable=False)
    amount = Column(Float, nullable=False)
    transaction_type = Column(String(16), index=True, nullable=False)
    payment_status = Column(String(16), index=True, nullable=False)
    device_type = Column(String(32), default="Android")
    merchant_category = Column(String(64), default="Peer Transfer")
    is_new_device = Column(Integer, default=0)
    is_new_receiver = Column(Integer, default=0)
    transaction_velocity = Column(Integer, default=0)
    is_fraud = Column(Integer, nullable=True)
    fraud_probability = Column(Float, nullable=True)
    risk_score = Column(Integer, nullable=True)
    risk_level = Column(String(16), nullable=True)
    recommendation = Column(String(32), nullable=True)
    ingested_at = Column(DateTime, default=lambda: datetime.now(timezone.utc).replace(tzinfo=None))


class FraudAlert(Base):
    """Flagged suspicious transaction queued for analyst review."""

    __tablename__ = "fraud_alerts"

    id = Column(Integer, primary_key=True, autoincrement=True)
    transaction_id = Column(String(64), index=True, nullable=False)
    sender_id = Column(String(64), default="USR_MANUAL")
    receiver_id = Column(String(64), default="EXT_UNKNOWN")
    amount = Column(Float, nullable=False)
    transaction_type = Column(String(16), default="P2P")
    fraud_probability = Column(Float, nullable=False)
    risk_score = Column(Integer, nullable=False)
    risk_level = Column(String(16), nullable=False)
    recommendation = Column(String(32), nullable=False)
    risk_indicators_json = Column(Text, default="[]")
    review_status = Column(String(32), default="OPEN", index=True)
    created_at = Column(DateTime, default=lambda: datetime.now(timezone.utc).replace(tzinfo=None), index=True)

    @property
    def risk_indicators(self) -> list[str]:
        try:
            return json.loads(self.risk_indicators_json or "[]")
        except Exception:
            return []


def create_db_engine(database_url: str | None = None):
    url = database_url or get_database_url()
    connect_args = {"check_same_thread": False} if url.startswith("sqlite") else {}
    return create_engine(url, connect_args=connect_args, pool_pre_ping=True)


engine = create_db_engine()
SessionLocal = sessionmaker(autocommit=False, autoflush=False, bind=engine)


def init_db(target_engine=None) -> None:
    """Create tables if they do not exist."""
    eng = target_engine or engine
    Base.metadata.create_all(bind=eng)


def get_db() -> Generator[Session, None, None]:
    """FastAPI dependency yielding a SQLAlchemy session."""
    db = SessionLocal()
    try:
        yield db
    finally:
        db.close()
