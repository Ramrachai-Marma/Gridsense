"""SQLAlchemy engine and session helpers. The connection string comes from DATABASE_URL."""

from __future__ import annotations

from collections.abc import Iterator
from contextlib import contextmanager
from functools import lru_cache

from sqlalchemy import Engine, create_engine
from sqlalchemy.orm import Session, sessionmaker

from gridsense.config import settings


def make_engine(url: str) -> Engine:
    """Create a SQLAlchemy engine for ``url`` (pool pre-ping avoids stale connections)."""
    if not url:
        raise RuntimeError("DATABASE_URL is not set; copy .env.example to .env")
    return create_engine(url, pool_pre_ping=True, future=True)


@lru_cache(maxsize=1)
def get_engine() -> Engine:
    """Return the shared engine built from ``settings.database_url``."""
    return make_engine(settings.database_url)


@contextmanager
def session_scope(engine: Engine | None = None) -> Iterator[Session]:
    """Yield a session that commits on success and rolls back on error."""
    factory = sessionmaker(bind=engine or get_engine(), expire_on_commit=False)
    session = factory()
    try:
        yield session
        session.commit()
    except Exception:
        session.rollback()
        raise
    finally:
        session.close()
