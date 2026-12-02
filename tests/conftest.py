"""Shared pytest fixtures.

Database tests need a PostgreSQL server. The admin URL comes from TEST_DATABASE_URL or, if
unset, DATABASE_URL. Each test session creates a throw-away database and drops it at the end.
Tests are skipped when no server is reachable (CI always provides one).
"""

from __future__ import annotations

import argparse
import os
import uuid
from collections.abc import Iterator
from pathlib import Path

import pytest
from sqlalchemy import Engine, create_engine, text
from sqlalchemy.engine import make_url

from gridsense.config import settings

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture(autouse=True)
def _no_api_key(monkeypatch: pytest.MonkeyPatch) -> None:
    """Tests start without an API key, even if the local ``.env`` sets GRIDSENSE_API_KEY.

    Tests that need a key set it themselves with ``monkeypatch``.
    """
    monkeypatch.setattr(settings, "gridsense_api_key", "")


def _admin_url() -> str:
    return os.environ.get("TEST_DATABASE_URL") or settings.database_url


def alembic_config(url: str) -> object:
    """Return an Alembic Config for this repo that targets ``url``."""
    from alembic.config import Config

    cfg = Config(str(ROOT / "alembic.ini"))
    cfg.set_main_option("script_location", str(ROOT / "migrations"))
    cfg.cmd_opts = argparse.Namespace(x=[f"url={url}"])
    return cfg


@pytest.fixture(scope="session")
def temp_db_url() -> Iterator[str]:
    """Create an empty temporary database and yield its URL."""
    admin = _admin_url()
    if not admin:
        pytest.skip("no DATABASE_URL / TEST_DATABASE_URL configured")
    admin_engine = create_engine(admin, isolation_level="AUTOCOMMIT")
    try:
        with admin_engine.connect():
            pass
    except Exception as exc:  # pragma: no cover - depends on the machine
        pytest.skip(f"PostgreSQL not reachable: {exc.__class__.__name__}")
    name = f"gridsense_test_{uuid.uuid4().hex[:8]}"
    with admin_engine.connect() as c:
        c.execute(text(f'CREATE DATABASE "{name}"'))
    url = make_url(admin).set(database=name).render_as_string(hide_password=False)
    try:
        yield url
    finally:
        with admin_engine.connect() as c:
            c.execute(text(f'DROP DATABASE IF EXISTS "{name}" WITH (FORCE)'))
        admin_engine.dispose()


@pytest.fixture(scope="session")
def migrated_engine(temp_db_url: str) -> Iterator[Engine]:
    """Engine on a temporary database with all migrations applied."""
    from alembic import command

    command.upgrade(alembic_config(temp_db_url), "head")  # type: ignore[arg-type]
    engine = create_engine(temp_db_url)
    yield engine
    engine.dispose()
