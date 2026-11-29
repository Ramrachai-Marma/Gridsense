"""``monitor``: daily health check of the live forecasts (spec Section 18).

Window ``schedules.monitor`` (17:00 Europe/Berlin, after prices and evaluation); skips if it
already ran today. Step 7.2 version: for each target the rolling 7-day MAE from
``evaluation_daily`` is compared with the champion's walk-forward backtest MAE and the ratio
is recorded in ``pipeline_runs`` (``ok`` / ``degraded`` against
``monitoring.mae_alert_ratio``). Drift reports, the consecutive-days rule, alerts and the
retrain trigger are added in Phase 8.

Run by hand:   uv run python -m flows.monitor --manual [--force]
"""

from __future__ import annotations

import logging
from datetime import UTC, datetime, timedelta
from typing import Any

import pandas as pd
from prefect import flow
from sqlalchemy import Engine, text

from flows.schedule import RunContext, run_context, skip_reason, skipped, succeeded_before
from gridsense.config import settings
from gridsense.db import get_engine, pipeline_run

log = logging.getLogger(__name__)

ROLLING_DAYS = 7


def rolling_mae(
    engine: Engine, target: str, until: datetime, days: int = ROLLING_DAYS
) -> dict[str, Any]:
    """Mean daily MAE (and baseline MAE) of the last ``days`` evaluated delivery days."""
    df = pd.read_sql(
        text(
            "SELECT delivery_date, mae, baseline_mae FROM evaluation_daily WHERE target = :t "
            "AND delivery_date > :since AND delivery_date <= :until ORDER BY delivery_date"
        ),
        engine,
        params={"t": target, "since": until.date() - timedelta(days=days),
                "until": until.date() + timedelta(days=1)},
    )  # fmt: skip
    if df.empty:
        return {"days": 0}
    return {"days": len(df), "mae_7d": round(float(df["mae"].mean()), 3),
            "baseline_mae_7d": round(float(df["baseline_mae"].mean()), 3)}  # fmt: skip


def champion_backtest_mae(target: str) -> float | None:
    """``backtest_mae`` logged by the champion's training run (None if unavailable)."""
    try:
        import mlflow

        from gridsense.models.forecast import registered_name
        from gridsense.models.registry import CHAMPION, setup_mlflow

        setup_mlflow("gridsense-forecasts")
        client = mlflow.MlflowClient()
        mv = client.get_model_version_by_alias(registered_name(target), CHAMPION)
        value = client.get_run(str(mv.run_id)).data.metrics.get("backtest_mae")
        return float(value) if value is not None else None
    except Exception:  # noqa: BLE001 - registry unreachable: report unknown
        return None


@flow(name="monitor", validate_parameters=False)
def monitor(ctx: RunContext | None = None, engine: Engine | None = None) -> dict[str, Any]:
    """Rolling live error vs. the champion's backtest error, per target."""
    ctx = ctx or RunContext(now=datetime.now(UTC), manual=True)
    engine = engine or get_engine()
    with pipeline_run(engine, "monitor") as details:
        details["today"] = ctx.today.isoformat()
        reason = skip_reason("monitor", ctx)
        if (
            reason is None
            and not ctx.force
            and succeeded_before(engine, "monitor", "today", ctx.today.isoformat())
        ):
            reason = f"already monitored {ctx.today}"
        if reason:
            return skipped(details, reason)
        for target in ("price", "ren_share"):
            live = rolling_mae(engine, target, ctx.local)
            backtest = champion_backtest_mae(target)
            check: dict[str, Any] = {**live, "backtest_mae": backtest}
            if live.get("mae_7d") is not None and backtest:
                ratio = live["mae_7d"] / backtest
                check["ratio"] = round(ratio, 3)
                check["state"] = "degraded" if ratio > settings.monitoring.mae_alert_ratio else "ok"
            else:
                check["state"] = "no data"
            details[target] = check
        log.info("monitor: %s", details)
        return dict(details)


if __name__ == "__main__":
    monitor(run_context(__doc__.splitlines()[0]))
