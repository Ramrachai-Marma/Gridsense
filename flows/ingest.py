"""Ingestion flows (spec Section 14).

``ingest_forecasts`` (daily, Europe/Berlin window ``schedules.ingest_forecasts``, before the
10:00 cutoff): snapshot the weather forecast and the provider forecasts (wind, solar, load,
renewable share) that exist right now, with the real fetch time as issue time. Run every day
from day 1: this history is what makes leakage-free training possible later.

Several triggers fire each morning (decision #53, #61). A run skips only if today's snapshot
already succeeded AND tomorrow is complete: every slot of tomorrow has a load forecast and a
weather forecast fetched today. Otherwise it fetches again - the provider publishes tomorrow's
load forecast some time after 07:15, and a run that skipped would leave the model without it
(decision #65). Every run records the coverage it found (``tomorrow_load_slots``,
``tomorrow_weather_slots``, ``expected_slots``, ``complete``), which also shows when the
provider published.

Run by hand:   uv run python -m flows.ingest --manual [--force]
"""

from __future__ import annotations

import logging
from collections.abc import Callable
from datetime import UTC, date, datetime, timedelta
from typing import Any

from prefect import flow, task
from prefect.cache_policies import NO_CACHE
from sqlalchemy import Engine, text

from flows.schedule import RunContext, run_context, skip_reason, skipped, succeeded_before
from gridsense.db import get_engine, pipeline_run
from gridsense.ingestion.energy_charts import EnergyChartsClient, load_forecast_snapshot
from gridsense.ingestion.weather import OpenMeteoClient, load_weather_snapshot
from gridsense.timeutils import local_day_of, local_midnight_utc, slots_for_local_day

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


Steps = dict[str, Callable[[], int]]


def live_snapshots(engine: Engine, day: date) -> Steps:
    """The real snapshot steps (network)."""
    return {
        "weather": lambda: snapshot_weather(engine, day),
        "provider": lambda: snapshot_provider_forecasts(engine, day),
    }


def snapshot_coverage(engine: Engine, today: date) -> dict[str, Any]:
    """Slots of tomorrow with a load / weather forecast fetched today (local day)."""
    tomorrow = today + timedelta(days=1)
    params = {
        "fetched": local_midnight_utc(today),
        "first": local_midnight_utc(tomorrow),
        "end": local_midnight_utc(tomorrow + timedelta(days=1)),
    }
    where = "ts_utc >= :first AND ts_utc < :end AND issue_time_utc >= :fetched"
    with engine.connect() as conn:
        load = conn.execute(text(
            f"SELECT count(DISTINCT ts_utc) FROM generation_forecast "
            f"WHERE production_type = 'load' AND {where}"), params).scalar()  # fmt: skip
        weather = conn.execute(text(
            f"SELECT count(DISTINCT ts_utc) FROM weather_forecast WHERE {where}"), params,
        ).scalar()  # fmt: skip
    expected = len(slots_for_local_day(tomorrow))
    load, weather = int(load or 0), int(weather or 0)
    return {
        "tomorrow_load_slots": load,
        "tomorrow_weather_slots": weather,
        "expected_slots": expected,
        "complete": load >= expected and weather >= expected,
    }


@flow(name="ingest_forecasts", validate_parameters=False)
def ingest_forecasts(
    ctx: RunContext | None = None,
    engine: Engine | None = None,
    snapshots: Callable[[Engine, date], Steps] = live_snapshots,
) -> dict[str, Any]:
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
            before = snapshot_coverage(engine, day)
            if before["complete"]:
                reason = f"snapshot for {day} already stored"
            else:
                details["refetch"] = (
                    f"tomorrow incomplete: load {before['tomorrow_load_slots']}, weather "
                    f"{before['tomorrow_weather_slots']} of {before['expected_slots']} slots"
                )
        if reason:
            return skipped(details, reason)
        run_snapshots(snapshots(engine, day), details)
        details.update(snapshot_coverage(engine, day))
        if not details["complete"]:
            log.warning("tomorrow still incomplete after the snapshot: %s", details)
        log.info("ingest_forecasts done: %s", details)
        return dict(details)


if __name__ == "__main__":
    ingest_forecasts(run_context(__doc__.splitlines()[0]))
