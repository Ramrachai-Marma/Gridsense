"""The ingest flow helpers record pipeline_runs and survive one failing source."""

from __future__ import annotations

from typing import Any

import pytest
from sqlalchemy import Engine, text

from flows.ingest import run_snapshots
from gridsense.db import pipeline_run


def last_run(engine: Engine) -> Any:
    """Most recent pipeline_runs row."""
    with engine.connect() as c:
        return c.execute(
            text(
                "SELECT flow_name, status, details, finished_at FROM pipeline_runs ORDER BY id DESC"
            )
        ).first()


def test_success_is_recorded(migrated_engine: Engine) -> None:
    """A successful run writes status 'success' with the row counts."""
    with pipeline_run(migrated_engine, "ingest_forecasts") as details:
        run_snapshots({"weather": lambda: 10, "provider": lambda: 5}, details)
    row = last_run(migrated_engine)
    assert row.flow_name == "ingest_forecasts"
    assert row.status == "success"
    assert row.details == {"weather_rows": 10, "provider_rows": 5}
    assert row.finished_at is not None


def test_one_source_fails_other_still_runs(migrated_engine: Engine) -> None:
    """If weather fails, provider forecasts are still stored and the run is 'failed'."""
    calls: list[str] = []

    def broken() -> int:
        calls.append("weather")
        raise ConnectionError("open-meteo down")

    def provider() -> int:
        calls.append("provider")
        return 7

    with pytest.raises(RuntimeError), pipeline_run(migrated_engine, "ingest_forecasts") as d:
        run_snapshots({"weather": broken, "provider": provider}, d)
    assert calls == ["weather", "provider"]
    row = last_run(migrated_engine)
    assert row.status == "failed"
    assert row.details["provider_rows"] == 7
    assert "open-meteo down" in row.details["errors"]["weather"]
    assert "RuntimeError" in row.details["error"]
