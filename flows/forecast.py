"""``forecast_daily``: store the D+1 forecast of both champions (spec Section 14).

Runs in the window ``schedules.forecast_daily`` (from the 10:30 cutoff on). The features are
always built with ``as_of = forecast cutoff`` of the delivery day, so a late GitHub start can
never use data published after the cutoff; a run before the cutoff does nothing. Skips if a
complete forecast issued at the cutoff is already stored for every target (idempotent; the
upsert in ``write_predictions`` would not duplicate rows anyway).

Inputs (decision #60): before forecasting, the job re-fetches the day-ahead prices of the last
``PRICE_LOOKBACK_DAYS`` days up to today. They were all published before the cutoff (today's at
13:00 yesterday), so this uses nothing from after the cutoff, and it no longer depends on
``ingest_prices`` having run. If yesterday's or today's prices are still incomplete, or an older
lag day is mostly missing, the job fails (red workflow + GitHub e-mail) instead of storing a
forecast built on empty price features.

Storage (decision #70): after a successful forecast the job deletes the weather-forecast rows
that no feature will ever read (``gridsense.ingestion.prune``). A failed clean-up is logged and
never fails the job.

Run by hand:   uv run python -m flows.forecast --manual [--force]
"""

from __future__ import annotations

import logging
from collections.abc import Callable
from datetime import UTC, date, datetime, timedelta
from typing import Any

from prefect import flow
from sqlalchemy import Engine, text

from flows.schedule import RunContext, run_context, skip_reason, skipped
from gridsense.db import get_engine, pipeline_run
from gridsense.features.build import LOOKBACK_DAYS
from gridsense.ingestion.prune import prune_weather
from gridsense.models.baselines import day_index
from gridsense.models.forecast import TARGETS, ChampionLoader, forecast_daily, load_champion
from gridsense.timeutils import forecast_cutoff

log = logging.getLogger(__name__)

PRICE_LOOKBACK_DAYS = LOOKBACK_DAYS  # lags 1..7 of delivery day D+1 = days D-6 .. D (today)
MIN_LAG_DAY_SHARE = 0.9  # older lag days may miss a few slots (e.g. a short source gap)
PriceRefresher = Callable[[Engine, date], int]
Pruner = Callable[[Engine, datetime], int]


def refresh_public_prices(engine: Engine, day: date) -> int:
    """Re-fetch the prices of the lag days of delivery ``day`` (all public at its cutoff)."""
    from gridsense.ingestion.energy_charts import EnergyChartsClient, load_prices

    client = EnergyChartsClient.from_settings(engine=engine)
    first = day - timedelta(days=PRICE_LOOKBACK_DAYS)
    return load_prices(client, engine, first, day - timedelta(days=1), refresh=True)


def missing_price_inputs(engine: Engine, day: date) -> list[str]:
    """Lag days of ``day`` whose stored prices are too incomplete to forecast (empty = ok)."""
    from flows.prices import stored_price_slots

    problems = []
    for back in range(1, PRICE_LOOKBACK_DAYS + 1):
        lag_day = day - timedelta(days=back)
        stored, needed = stored_price_slots(engine, lag_day), len(day_index(lag_day))
        required = needed if back <= 2 else MIN_LAG_DAY_SHARE * needed
        if stored < required:
            problems.append(f"{lag_day} ({stored}/{needed})")
    return problems


def forecast_stored(engine: Engine, day: date, targets: tuple[str, ...] = TARGETS) -> bool:
    """True if every target has a complete forecast for ``day`` issued at its cutoff."""
    slots = day_index(day)
    with engine.connect() as conn:
        for target in targets:
            n = conn.execute(
                text(
                    "SELECT count(DISTINCT ts_utc) FROM predictions WHERE target = :t "
                    "AND issue_time_utc = :issue AND ts_utc >= :a AND ts_utc <= :b"
                ),
                {"t": target, "issue": forecast_cutoff(day), "a": slots[0].to_pydatetime(),
                 "b": slots[-1].to_pydatetime()},
            ).scalar()  # fmt: skip
            if int(n or 0) < len(slots):
                return False
    return True


@flow(name="forecast_daily", validate_parameters=False)
def forecast_daily_flow(
    ctx: RunContext | None = None,
    engine: Engine | None = None,
    loader: ChampionLoader = load_champion,
    refresher: PriceRefresher = refresh_public_prices,
    pruner: Pruner = prune_weather,
) -> dict[str, Any]:
    """Forecast tomorrow (local) with as_of = its cutoff and store it."""
    ctx = ctx or RunContext(now=datetime.now(UTC), manual=True)
    engine = engine or get_engine()
    day = ctx.today + timedelta(days=1)
    cutoff = forecast_cutoff(day)
    with pipeline_run(engine, "forecast_daily") as details:
        details["delivery_date"] = day.isoformat()
        details["as_of"] = cutoff.isoformat()
        reason = skip_reason("forecast_daily", ctx)
        if reason is None and ctx.now < cutoff:
            reason = f"before the forecast cutoff {cutoff.isoformat()}"
        if reason is None and not ctx.force and forecast_stored(engine, day):
            reason = f"forecast for {day} already stored"
        if reason:
            return skipped(details, reason)
        try:
            details["price_rows_refreshed"] = refresher(engine, day)
        except Exception as exc:  # noqa: BLE001 - the stored prices may still be complete
            log.warning("price refresh failed: %s: %s", type(exc).__name__, exc)
            details["price_refresh_error"] = f"{type(exc).__name__}: {exc}"[:300]
        if missing := missing_price_inputs(engine, day):
            details["missing_price_days"] = missing
            raise RuntimeError(f"price inputs incomplete for {day}: {', '.join(missing)}; "
                               "no forecast stored")  # fmt: skip
        # now >= cutoff here, so forecast_daily uses as_of = min(now, cutoff) = cutoff
        summary = forecast_daily(engine, day, now=cutoff, loader=loader)
        details.update({k: v for k, v in summary.items() if k in TARGETS})
        details["run_id"] = summary["run_id"]
        missing = [t for t in TARGETS if not isinstance(summary.get(t), dict)]
        if missing:
            raise RuntimeError(f"no forecast stored for {missing}: {summary}")
        try:
            details["pruned_weather_rows"] = pruner(engine, ctx.now)
        except Exception as exc:  # noqa: BLE001 - storage clean-up must not fail the forecast
            log.warning("weather prune failed: %s: %s", type(exc).__name__, exc)
            details["prune_error"] = f"{type(exc).__name__}: {exc}"[:300]
        log.info("forecast_daily done: %s", details)
        return dict(details)


if __name__ == "__main__":
    forecast_daily_flow(run_context(__doc__.splitlines()[0]))
