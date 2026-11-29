"""SQLAlchemy engine and session helpers. The connection string comes from DATABASE_URL."""

from __future__ import annotations

import json
from collections.abc import Iterator
from contextlib import contextmanager
from datetime import UTC, datetime
from functools import lru_cache
from typing import Any, cast

import pandas as pd
from sqlalchemy import Engine, MetaData, Table, create_engine, text
from sqlalchemy.dialects.postgresql import insert as pg_insert
from sqlalchemy.orm import Session, sessionmaker

from gridsense.config import settings


def make_engine(url: str) -> Engine:
    """Create a SQLAlchemy engine for ``url`` (pool pre-ping avoids stale connections)."""
    if not url:
        raise RuntimeError("DATABASE_URL is not set; copy .env.example to .env")
    connect_args: dict[str, Any] = {}
    if url.startswith("postgresql"):
        connect_args["options"] = "-c timezone=UTC"  # timestamps come back in UTC
    return create_engine(url, pool_pre_ping=True, future=True, connect_args=connect_args)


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


def _records(df: pd.DataFrame) -> list[dict[str, Any]]:
    """DataFrame rows as dicts with NaN/NaT turned into None (SQL NULL)."""
    clean = df.astype(object).where(df.notna(), None)
    return cast(list[dict[str, Any]], clean.to_dict(orient="records"))


def upsert(
    engine: Engine,
    table_name: str,
    df: pd.DataFrame,
    key_columns: list[str] | None = None,
    constraint: str | None = None,
    chunk_size: int = 5000,
) -> int:
    """Insert rows, updating non-key columns when the key already exists (idempotent).

    Pass the conflict target as ``key_columns`` (primary key) or ``constraint`` (named unique
    constraint). Returns the number of rows sent.
    """
    if df.empty:
        return 0
    if (key_columns is None) == (constraint is None):
        raise ValueError("give exactly one of key_columns or constraint")
    table = Table(table_name, MetaData(), autoload_with=engine)
    keys = set(key_columns or [])
    rows = _records(df)
    with engine.begin() as conn:
        for i in range(0, len(rows), chunk_size):
            stmt = pg_insert(table).values(rows[i : i + chunk_size])
            update_cols = {
                c: stmt.excluded[c] for c in df.columns if c not in keys and c != "created_at"
            }
            if constraint:
                stmt = stmt.on_conflict_do_update(constraint=constraint, set_=update_cols)
            else:
                stmt = stmt.on_conflict_do_update(index_elements=key_columns, set_=update_cols)
            conn.execute(stmt)
    return len(rows)


RUN_STATUSES = ("success", "skipped", "waiting", "failed")


@contextmanager
def pipeline_run(engine: Engine, flow_name: str) -> Iterator[dict[str, Any]]:
    """Record one ``pipeline_runs`` row for a flow run (spec Section 14).

    Yields a ``details`` dict the flow can fill; the row is written when the block ends,
    with status 'success', or 'failed' plus the error if an exception escapes. A flow that
    did no work sets ``details["status"]`` to 'skipped' (outside its window / already done)
    or 'waiting' (input not published yet).
    """
    started = datetime.now(UTC)
    details: dict[str, Any] = {}
    status = "success"
    try:
        yield details
        status = str(details.pop("status", "success"))
        if status not in RUN_STATUSES:
            raise ValueError(f"unknown pipeline status {status!r}")
    except BaseException as exc:
        status = "failed"
        details["error"] = f"{type(exc).__name__}: {exc}"
        raise
    finally:
        with engine.begin() as conn:
            conn.execute(
                text(
                    "INSERT INTO pipeline_runs (flow_name, started_at, finished_at, status, "
                    "details) VALUES (:f, :s, :e, :st, CAST(:d AS JSONB))"
                ),
                {
                    "f": flow_name,
                    "s": started,
                    "e": datetime.now(UTC),
                    "st": status,
                    "d": json.dumps(details, default=str),
                },
            )
