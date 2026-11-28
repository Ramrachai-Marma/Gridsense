"""The Alembic migration creates every table of spec Section 8 with the right keys."""

from __future__ import annotations

import pytest
from sqlalchemy import Engine, create_engine, inspect, text
from sqlalchemy.exc import IntegrityError

from tests.conftest import alembic_config

EXPECTED_PK = {
    "raw_api_responses": ["id"],
    "prices": ["ts_utc", "bzn"],
    "generation_actual": ["ts_utc", "production_type"],
    "generation_forecast": ["issue_time_utc", "ts_utc", "production_type"],
    "weather_forecast": ["issue_time_utc", "ts_utc", "location", "variable"],
    "renewable_share": ["id"],  # decision log #12
    "predictions": ["target", "issue_time_utc", "ts_utc", "model_version"],
    "evaluation_daily": ["delivery_date", "target", "model_version"],
    "pipeline_runs": ["id"],
}

EXPECTED_COLUMNS = {
    "prices": {
        "ts_utc", "bzn", "price_eur_mwh", "resolution_min", "is_upsampled", "source",
        "ingested_at", "created_at",
    },
    "predictions": {
        "run_id", "model_version", "target", "issue_time_utc", "ts_utc", "p10", "p50", "p90",
        "created_at",
    },
    "evaluation_daily": {
        "delivery_date", "target", "model_version", "mae", "rmse", "pinball_p10",
        "pinball_p50", "pinball_p90", "coverage_p10_p90", "baseline_mae", "n_slots",
        "created_at",
    },
}  # fmt: skip


def test_all_tables_exist(migrated_engine: Engine) -> None:
    """Every Section 8 table exists."""
    tables = set(inspect(migrated_engine).get_table_names())
    assert set(EXPECTED_PK) <= tables


@pytest.mark.parametrize("table", list(EXPECTED_PK))
def test_primary_keys(migrated_engine: Engine, table: str) -> None:
    """Primary keys match Section 8 and every table has created_at."""
    insp = inspect(migrated_engine)
    assert insp.get_pk_constraint(table)["constrained_columns"] == EXPECTED_PK[table]
    assert "created_at" in {c["name"] for c in insp.get_columns(table)}


@pytest.mark.parametrize("table", list(EXPECTED_COLUMNS))
def test_columns(migrated_engine: Engine, table: str) -> None:
    """Column names match Section 8 exactly."""
    cols = {c["name"] for c in inspect(migrated_engine).get_columns(table)}
    assert cols == EXPECTED_COLUMNS[table]


def test_timestamps_are_timestamptz(migrated_engine: Engine) -> None:
    """All *_utc / *_at columns are TIMESTAMP WITH TIME ZONE."""
    with migrated_engine.connect() as c:
        rows = c.execute(
            text(
                "SELECT table_name, column_name, data_type FROM information_schema.columns "
                "WHERE table_schema='public' AND (column_name LIKE '%\\_utc' "
                "OR column_name LIKE '%\\_at') AND table_name <> 'alembic_version'"
            )
        ).all()
    assert rows
    assert {r.data_type for r in rows} == {"timestamp with time zone"}


def test_session_timezone_is_utc(temp_db_url: str) -> None:
    """Engines from db.make_engine return timestamps in UTC."""
    from gridsense.db import make_engine

    engine = make_engine(temp_db_url)
    with engine.connect() as c:
        assert c.execute(text("SHOW timezone")).scalar_one() == "UTC"
    engine.dispose()


def test_price_defaults(migrated_engine: Engine) -> None:
    """bzn defaults to DE-LU and is_upsampled to false."""
    with migrated_engine.begin() as c:
        c.execute(
            text(
                "INSERT INTO prices (ts_utc, price_eur_mwh, resolution_min, source, ingested_at)"
                " VALUES ('2026-01-01T00:00Z', 50, 15, 'test', now())"
            )
        )
        row = c.execute(text("SELECT bzn, is_upsampled, created_at FROM prices")).one()
        c.execute(text("DELETE FROM prices"))
    assert row.bzn == "DE-LU"
    assert row.is_upsampled is False
    assert row.created_at is not None


def test_renewable_share_null_issue_time_unique(migrated_engine: Engine) -> None:
    """Actual rows (issue_time_utc NULL) are allowed but not duplicated."""
    insert = text(
        "INSERT INTO renewable_share (ts_utc, kind, issue_time_utc, share_pct) "
        "VALUES ('2026-01-01T00:00Z', 'actual', NULL, 55.0)"
    )
    with migrated_engine.begin() as c:
        c.execute(insert)
    with pytest.raises(IntegrityError), migrated_engine.begin() as c:
        c.execute(insert)
    with migrated_engine.begin() as c:
        c.execute(text("DELETE FROM renewable_share"))


def test_downgrade_and_upgrade(temp_db_url: str, migrated_engine: Engine) -> None:
    """The migration can be rolled back and re-applied."""
    from alembic import command

    cfg = alembic_config(temp_db_url)
    command.downgrade(cfg, "base")  # type: ignore[arg-type]
    engine = create_engine(temp_db_url)
    assert not set(EXPECTED_PK) & set(inspect(engine).get_table_names())
    command.upgrade(cfg, "head")  # type: ignore[arg-type]
    assert set(EXPECTED_PK) <= set(inspect(engine).get_table_names())
    engine.dispose()
