"""``ingest_prices``: published day-ahead prices for tomorrow + latest actuals (spec Section 14).

The auction result for delivery day D+1 is published around 13:00 Europe/Berlin on D. GitHub
starts several attempts across the afternoon (window ``schedules.ingest_prices``):

* D+1 prices already complete in the database -> skipped (idempotent);
* not published yet -> status 'waiting', exit code 0, the next attempt tries again;
* still missing at/after ``give_up`` (16:00) -> failed, which makes the workflow red and
  sends GitHub's failure e-mail (the only alert);
* published -> prices of D and D+1 upserted, and the actual generation (wind) and actual
  renewable share of the last days refreshed for evaluation and features. ``evaluate_daily``
  runs after a successful attempt.

Run by hand:   uv run python -m flows.prices --manual [--force]
"""

from __future__ import annotations

import logging
from datetime import UTC, date, datetime, timedelta
from typing import Any

from prefect import flow
from sqlalchemy import Engine, text

from flows.schedule import RunContext, past, run_context, skip_reason, skipped
from gridsense.config import settings
from gridsense.db import get_engine, pipeline_run
from gridsense.ingestion.energy_charts import EnergyChartsClient, load_generation, load_prices
from gridsense.models.baselines import day_index

log = logging.getLogger(__name__)

ACTUALS_DAYS = 3  # refresh actual generation/share of D-2..D


def stored_price_slots(engine: Engine, day: date) -> int:
    """Number of price slots stored for the local delivery ``day``."""
    slots = day_index(day)
    with engine.connect() as conn:
        n = conn.execute(
            text(
                "SELECT count(*) FROM prices WHERE bzn = :bzn AND ts_utc >= :a AND ts_utc <= :b "
                "AND price_eur_mwh IS NOT NULL"
            ),
            {"bzn": settings.market.bzn, "a": slots[0].to_pydatetime(),
             "b": slots[-1].to_pydatetime()},
        ).scalar()  # fmt: skip
    return int(n or 0)


def prices_complete(engine: Engine, day: date) -> bool:
    """True if every slot of ``day`` has a price (92/96/100 on DST days)."""
    return stored_price_slots(engine, day) >= len(day_index(day))


@flow(name="ingest_prices", validate_parameters=False)
def ingest_prices(
    ctx: RunContext | None = None,
    engine: Engine | None = None,
    client: EnergyChartsClient | None = None,
) -> dict[str, Any]:
    """Fetch the published D+1 prices (+ recent actuals) once they exist."""
    ctx = ctx or RunContext(now=datetime.now(UTC), manual=True)
    engine = engine or get_engine()
    target = ctx.today + timedelta(days=1)
    with pipeline_run(engine, "ingest_prices") as details:
        details["delivery_date"] = target.isoformat()
        reason = skip_reason("ingest_prices", ctx)
        if reason is None and not ctx.force and prices_complete(engine, target):
            reason = f"prices for {target} already complete"
        if reason:
            return skipped(details, reason)
        client = client or EnergyChartsClient.from_settings(engine=engine)
        details["price_rows"] = load_prices(client, engine, ctx.today, target, refresh=True)
        if not prices_complete(engine, target):
            stored = stored_price_slots(engine, target)
            msg = f"prices for {target} not published yet ({stored}/{len(day_index(target))})"
            if past("ingest_prices", ctx.now) and not ctx.manual:
                raise RuntimeError(msg + " after the last attempt")
            details["status"] = "waiting"
            details["reason"] = msg
            log.info(msg)
            return dict(details)
        gen_rows, share_rows = load_generation(
            client, engine, ctx.today - timedelta(days=ACTUALS_DAYS - 1), ctx.today,
            refresh=True, production_types=settings.ingestion.live_actual_production_types,
        )  # fmt: skip
        details["generation_rows"], details["share_rows"] = gen_rows, share_rows
        log.info("ingest_prices done: %s", details)
        return dict(details)


if __name__ == "__main__":
    ingest_prices(run_context(__doc__.splitlines()[0]))
