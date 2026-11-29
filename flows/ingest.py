"""Ingestion flows (spec Section 14).

``ingest_forecasts`` (daily, Europe/Berlin window ``schedules.ingest_forecasts``, before the
10:00 cutoff): snapshot the weather forecast and the provider forecasts (wind, solar, load,
renewable share) that exist right now, with the real fetch time as issue time. Run every day
from day 1: this history is what makes leakage-free training possible later. Skips if today's
snapshot already succeeded (several GitHub cron attempts per morning, decision #53).

Run by hand:   uv run python -m flows.ingest --manual [--force]
"""

from __future__ import annotations

import logging
from collections.abc import Callable
from datetime import UTC, date, datetime
from typing import Any

from prefect import flow, task
from prefect.cache_policies import NO_CACHE
from sqlalchemy import Engine

from flows.schedule import RunContext, run_context, skip_reason, skipped, succeeded_before
from gridsense.db import get_engine, pipeline_run
from gridsense.ingestion.energy_charts import EnergyChartsClient, load_forecast_snapshot
from gridsense.ingestion.weather import OpenMeteoClient, load_weather_snapshot
from gridsense.timeutils import local_day_of

log = logging.getLogger(__name__)


@task(retries=2, retry_delay_seconds=60, cache_policy=NO_CACHE)
def snapshot_weather(engine: Engine, today: date) -> int:
    """Store the live Open-Meteo forecast for the coming days."""
    return load_weather_snapshot(OpenMeteoClient.from_settings(engine=engine), engine, today)


@task(retries=2, retry_delay_seconds=60, cache_policy=NO_CACHE)
def snapshot_provider_forecasts(engine: Engine, today: date) -> int:
    """Store the live Energy-Charts generation, load and renewable-share forecasts."""
    client = EnergyChartsClient.from_settings(engine=engine)
    return load_forecast_snapshot(client, engine, today)


def run_snapshots(steps: dict[str, Callable[[], int]], details: dict[str, Any]) -> dict[str, Any]:
    """Run every snapshot step; one failing source does not stop the others.

    Row counts and errors are written into ``details``. Raises ``RuntimeError`` at the end
    if any step failed, so the run is recorded as 'failed' (the forecast flow then uses
    fallback features).
    """
    errors: dict[str, str] = {}
    for name, step in steps.items():
        try:
            details[f"{name}_rows"] = step()
        except Exception as exc:  # noqa: BLE001 - keep going, report below
            errors[name] = f"{type(exc).__name__}: {exc}"
    if errors:
        details["errors"] = errors
        raise RuntimeError(f"snapshot failed for {sorted(errors)}")
    return details


@flow(name="ingest_forecasts", validate_parameters=False)
def ingest_forecasts(ctx: RunContext | None = None, engine: Engine | None = None) -> dict[str, Any]:
    """Daily forecast snapshot (weather + provider forecasts) -> validate -> store."""
    ctx = ctx or RunContext(now=datetime.now(UTC), manual=True)
    engine = engine or get_engine()
    day = local_day_of(ctx.now)
    with pipeline_run(engine, "ingest_forecasts") as details:
        details["today"] = day.isoformat()
        reason = skip_reason("ingest_forecasts", ctx)
        if (
            reason is None
            and not ctx.force
            and succeeded_before(engine, "ingest_forecasts", "today", day.isoformat())
        ):
            reason = f"snapshot for {day} already stored"
        if reason:
            return skipped(details, reason)
        run_snapshots(
            {
                "weather": lambda: snapshot_weather(engine, day),
                "provider": lambda: snapshot_provider_forecasts(engine, day),
            },
            details,
        )
        log.info("ingest_forecasts done: %s", details)
        return dict(details)


if __name__ == "__main__":
    ingest_forecasts(run_context(__doc__.splitlines()[0]))
