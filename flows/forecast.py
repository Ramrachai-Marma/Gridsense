"""``forecast_daily``: store the D+1 forecast of both champions (spec Section 14).

Runs in the window ``schedules.forecast_daily`` (from the 10:00 cutoff on). The features are
always built with ``as_of = forecast cutoff`` of the delivery day, so a late GitHub start can
never use data published after the cutoff; a run before the cutoff does nothing. Skips if a
complete forecast issued at the cutoff is already stored for every target (idempotent; the
upsert in ``write_predictions`` would not duplicate rows anyway).

Run by hand:   uv run python -m flows.forecast --manual [--force]
"""

from __future__ import annotations

import logging
from datetime import UTC, date, datetime, timedelta
from typing import Any

from prefect import flow
from sqlalchemy import Engine, text

from flows.schedule import RunContext, run_context, skip_reason, skipped
from gridsense.db import get_engine, pipeline_run
from gridsense.models.baselines import day_index
from gridsense.models.forecast import TARGETS, ChampionLoader, forecast_daily, load_champion
from gridsense.timeutils import forecast_cutoff

log = logging.getLogger(__name__)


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
        # now >= cutoff here, so forecast_daily uses as_of = min(now, cutoff) = cutoff
        summary = forecast_daily(engine, day, now=cutoff, loader=loader)
        details.update({k: v for k, v in summary.items() if k in TARGETS})
        details["run_id"] = summary["run_id"]
        missing = [t for t in TARGETS if not isinstance(summary.get(t), dict)]
        if missing:
            raise RuntimeError(f"no forecast stored for {missing}: {summary}")
        log.info("forecast_daily done: %s", details)
        return dict(details)


if __name__ == "__main__":
    forecast_daily_flow(run_context(__doc__.splitlines()[0]))
