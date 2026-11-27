"""Create all tables from spec Section 8.

Revision ID: 0001
Revises:
Create Date: 2026-11-28

Every table gets ``created_at TIMESTAMPTZ DEFAULT now()`` as required by Section 8.
Deviation (decision log #12): ``renewable_share`` cannot use ``issue_time_utc`` (NULL for
actuals) in a PRIMARY KEY, because PostgreSQL forces PK columns to NOT NULL. It gets a
surrogate ``id`` key plus ``UNIQUE NULLS NOT DISTINCT (ts_utc, kind, issue_time_utc)``.
"""

from __future__ import annotations

from alembic import op

revision = "0001"
down_revision = None
branch_labels = None
depends_on = None

TABLES_DDL = [
    """
    CREATE TABLE raw_api_responses (
      id BIGSERIAL PRIMARY KEY,
      source TEXT NOT NULL,
      endpoint TEXT NOT NULL,
      params JSONB NOT NULL,
      fetched_at TIMESTAMPTZ NOT NULL,
      http_status INT NOT NULL,
      license TEXT,
      storage_path TEXT NOT NULL,
      created_at TIMESTAMPTZ DEFAULT now()
    )
    """,
    """
    CREATE TABLE prices (
      ts_utc TIMESTAMPTZ NOT NULL,
      bzn TEXT NOT NULL DEFAULT 'DE-LU',
      price_eur_mwh DOUBLE PRECISION,
      resolution_min INT NOT NULL,
      is_upsampled BOOLEAN NOT NULL DEFAULT FALSE,
      source TEXT NOT NULL,
      ingested_at TIMESTAMPTZ NOT NULL,
      created_at TIMESTAMPTZ DEFAULT now(),
      PRIMARY KEY (ts_utc, bzn)
    )
    """,
    """
    CREATE TABLE generation_actual (
      ts_utc TIMESTAMPTZ NOT NULL,
      production_type TEXT NOT NULL,
      mw DOUBLE PRECISION,
      source TEXT NOT NULL,
      ingested_at TIMESTAMPTZ NOT NULL,
      created_at TIMESTAMPTZ DEFAULT now(),
      PRIMARY KEY (ts_utc, production_type)
    )
    """,
    """
    CREATE TABLE generation_forecast (
      issue_time_utc TIMESTAMPTZ NOT NULL,
      ts_utc TIMESTAMPTZ NOT NULL,
      production_type TEXT NOT NULL,
      mw DOUBLE PRECISION,
      source TEXT NOT NULL,
      created_at TIMESTAMPTZ DEFAULT now(),
      PRIMARY KEY (issue_time_utc, ts_utc, production_type)
    )
    """,
    """
    CREATE TABLE weather_forecast (
      issue_time_utc TIMESTAMPTZ NOT NULL,
      ts_utc TIMESTAMPTZ NOT NULL,
      location TEXT NOT NULL,
      variable TEXT NOT NULL,
      value DOUBLE PRECISION,
      created_at TIMESTAMPTZ DEFAULT now(),
      PRIMARY KEY (issue_time_utc, ts_utc, location, variable)
    )
    """,
    """
    CREATE TABLE renewable_share (
      id BIGSERIAL PRIMARY KEY,
      ts_utc TIMESTAMPTZ NOT NULL,
      kind TEXT NOT NULL,
      issue_time_utc TIMESTAMPTZ,
      share_pct DOUBLE PRECISION,
      created_at TIMESTAMPTZ DEFAULT now(),
      CONSTRAINT renewable_share_key UNIQUE NULLS NOT DISTINCT (ts_utc, kind, issue_time_utc)
    )
    """,
    """
    CREATE TABLE predictions (
      run_id TEXT NOT NULL,
      model_version TEXT NOT NULL,
      target TEXT NOT NULL,
      issue_time_utc TIMESTAMPTZ NOT NULL,
      ts_utc TIMESTAMPTZ NOT NULL,
      p10 DOUBLE PRECISION, p50 DOUBLE PRECISION, p90 DOUBLE PRECISION,
      created_at TIMESTAMPTZ DEFAULT now(),
      PRIMARY KEY (target, issue_time_utc, ts_utc, model_version)
    )
    """,
    """
    CREATE TABLE evaluation_daily (
      delivery_date DATE NOT NULL,
      target TEXT NOT NULL,
      model_version TEXT NOT NULL,
      mae DOUBLE PRECISION, rmse DOUBLE PRECISION,
      pinball_p10 DOUBLE PRECISION, pinball_p50 DOUBLE PRECISION,
      pinball_p90 DOUBLE PRECISION,
      coverage_p10_p90 DOUBLE PRECISION,
      baseline_mae DOUBLE PRECISION,
      n_slots INT NOT NULL,
      created_at TIMESTAMPTZ DEFAULT now(),
      PRIMARY KEY (delivery_date, target, model_version)
    )
    """,
    """
    CREATE TABLE pipeline_runs (
      id BIGSERIAL PRIMARY KEY,
      flow_name TEXT NOT NULL,
      started_at TIMESTAMPTZ NOT NULL,
      finished_at TIMESTAMPTZ,
      status TEXT NOT NULL,
      details JSONB,
      created_at TIMESTAMPTZ DEFAULT now()
    )
    """,
]

TABLE_NAMES = [
    "raw_api_responses",
    "prices",
    "generation_actual",
    "generation_forecast",
    "weather_forecast",
    "renewable_share",
    "predictions",
    "evaluation_daily",
    "pipeline_runs",
]


def upgrade() -> None:
    """Create all tables."""
    for ddl in TABLES_DDL:
        op.execute(ddl)


def downgrade() -> None:
    """Drop all tables."""
    for name in reversed(TABLE_NAMES):
        op.execute(f"DROP TABLE IF EXISTS {name}")
