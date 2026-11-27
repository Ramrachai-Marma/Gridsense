"""Tests for the database helpers (in-memory SQLite, no server needed)."""

import pytest
from sqlalchemy import text

from gridsense.db import make_engine, session_scope


def test_make_engine_requires_url() -> None:
    """An empty DATABASE_URL gives a clear error."""
    with pytest.raises(RuntimeError, match="DATABASE_URL"):
        make_engine("")


def test_session_scope_commits() -> None:
    """Work inside session_scope is committed."""
    engine = make_engine("sqlite://")
    with session_scope(engine) as s:
        s.execute(text("CREATE TABLE t (x INT)"))
        s.execute(text("INSERT INTO t VALUES (1)"))
    with session_scope(engine) as s:
        assert s.execute(text("SELECT count(*) FROM t")).scalar_one() == 1


def test_session_scope_rolls_back_on_error() -> None:
    """An exception inside session_scope rolls back the transaction."""
    engine = make_engine("sqlite://")
    with session_scope(engine) as s:
        s.execute(text("CREATE TABLE t (x INT)"))
    with pytest.raises(ValueError), session_scope(engine) as s:
        s.execute(text("INSERT INTO t VALUES (1)"))
        raise ValueError("boom")
    with session_scope(engine) as s:
        assert s.execute(text("SELECT count(*) FROM t")).scalar_one() == 0
