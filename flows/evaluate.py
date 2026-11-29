"""``evaluate_daily``: score stored forecasts against actuals (spec Section 14).

Triggered on GitHub after a successful ``ingest_prices`` run (and by hand). It looks at the
last ``LOOKBACK_DAYS`` delivery days (price: up to tomorrow, whose auction is public;
renewable share: up to yesterday) and evaluates every day that has a stored forecast and
complete actuals but no ``evaluation_daily`` row yet, so missed days are caught up and a
second run does nothing (status 'skipped').

Run by hand:   uv run python -m flows.evaluate --manual [--force]
"""

from __future__ import annotations

import logging
from datetime import UTC, datetime, timedelta
from typing import Any

from prefect import flow
from sqlalchemy import Engine

from flows.schedule import RunContext, run_context, skipped
from gridsense.db import get_engine, pipeline_run
from gridsense.evaluation.live import already_evaluated, evaluate_stored, write_evaluation

log = logging.getLogger(__name__)

LOOKBACK_DAYS = 7
LATEST = {"price": 1, "ren_share": -1}  # newest evaluable day relative to today


@flow(name="evaluate_daily", validate_parameters=False)
def evaluate_daily(ctx: RunContext | None = None, engine: Engine | None = None) -> dict[str, Any]:
    """Evaluate every ready, not yet evaluated delivery day of the last week."""
    ctx = ctx or RunContext(now=datetime.now(UTC), manual=True)
    engine = engine or get_engine()
    with pipeline_run(engine, "evaluate_daily") as details:
        details["today"] = ctx.today.isoformat()
        done: dict[str, list[dict[str, Any]]] = {}
        for target, latest in LATEST.items():
            newest = ctx.today + timedelta(days=latest)
            for back in range(LOOKBACK_DAYS - 1, -1, -1):
                day = newest - timedelta(days=back)
                if not ctx.force and already_evaluated(engine, target, day):
                    continue
                row = evaluate_stored(engine, target, day)
                if row is None:
                    continue
                write_evaluation(engine, row)
                done.setdefault(target, []).append(
                    {"day": day.isoformat(), "model_version": row["model_version"],
                     "mae": round(row["mae"], 3),
                     "baseline_mae": None if row["baseline_mae"] is None
                     else round(row["baseline_mae"], 3)}
                )  # fmt: skip
        if not done:
            return skipped(details, "nothing new to evaluate")
        details["evaluated"] = done
        log.info("evaluate_daily done: %s", done)
        return dict(details)


if __name__ == "__main__":
    evaluate_daily(run_context(__doc__.splitlines()[0]))
