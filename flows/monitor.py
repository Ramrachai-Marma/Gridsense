"""``monitor``: daily health check of the live forecasts (spec Section 18, Step 8.1).

Window ``schedules.monitor`` (17:00 Europe/Berlin, after prices and evaluation); skips if it
already ran today. For each target the evaluated days of the last 30 days are assessed with
:mod:`gridsense.monitoring.performance` (rolling 7-day MAE / champion backtest MAE, alert after
``monitoring.consecutive_days`` degraded days in a row). The latest state goes to
``pipeline_runs`` and every assessed day to ``reports/daily_summary.csv``, which the monitor
workflow commits (``[skip ci]``). Then the data drift check (:mod:`gridsense.monitoring.drift`,
Step 8.2) writes the Evidently report into ``site/`` for GitHub Pages and stores its summary
(``drift``, ``report_url``) for the retrain decision. If the drift check fails, the performance
results are kept and the run still ends red. Notifications and the retrain trigger: Step 8.3.

Run by hand:   uv run python -m flows.monitor --manual [--force]
"""

from __future__ import annotations

import logging
from collections.abc import Callable
from datetime import UTC, date, datetime, timedelta
from pathlib import Path
from typing import Any

import pandas as pd
from prefect import flow
from sqlalchemy import Engine

from flows.schedule import RunContext, run_context, skip_reason, skipped, succeeded_before
from gridsense.db import get_engine, pipeline_run
from gridsense.monitoring.drift import run_drift
from gridsense.monitoring.performance import (
    ROLLING_DAYS,
    assess,
    champion_backtest_mae,
    current_state,
    load_evaluations,
    recent_window,
    summary_rows,
    upsert_summary,
)

log = logging.getLogger(__name__)

SUMMARY_PATH = Path("reports/daily_summary.csv")
SUMMARY_DAYS = 30
SITE_DIR = Path("site")  # published to GitHub Pages by the monitor workflow
DriftRunner = Callable[[Engine, date, Path], dict[str, Any]]


def rolling_mae(
    engine: Engine, target: str, until: datetime, days: int = ROLLING_DAYS
) -> dict[str, Any]:
    """Mean daily MAE (and baseline MAE) of the last ``days`` evaluated delivery days."""
    df = load_evaluations(engine, target, until.date() - timedelta(days=days - 1),
                          until.date() + timedelta(days=1))  # fmt: skip
    if df.empty:
        return {"days": 0}
    return {"days": len(df), "mae_7d": round(float(df["mae"].mean()), 3),
            "baseline_mae_7d": round(float(df["baseline_mae"].mean()), 3)}  # fmt: skip


@flow(name="monitor", validate_parameters=False)
def monitor(
    ctx: RunContext | None = None,
    engine: Engine | None = None,
    summary_path: Path = SUMMARY_PATH,
    site_dir: Path = SITE_DIR,
    drift: DriftRunner = run_drift,
) -> dict[str, Any]:
    """Rolling live error vs. the champion's backtest error and the alert rule, per target."""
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
        first, last = recent_window(ctx.today + timedelta(days=1), SUMMARY_DAYS)
        report_from = last - timedelta(days=SUMMARY_DAYS - 1)
        rows: list[pd.DataFrame] = []
        for target in ("price", "ren_share"):
            assessed = assess(load_evaluations(engine, target, first, last),
                              champion_backtest_mae(target))  # fmt: skip
            details[target] = current_state(assessed)
            if details[target]["alert"]:
                log.warning("ALERT %s: %s", target, details[target])
            if not assessed.empty:
                assessed = assessed[assessed["delivery_date"] >= report_from]
            rows.append(summary_rows(assessed, target))
        frames = [r for r in rows if not r.empty]
        details["summary_changed"] = bool(frames) and upsert_summary(
            summary_path, pd.concat(frames, ignore_index=True))  # fmt: skip
        try:
            found = drift(engine, ctx.today, site_dir)
        except Exception as exc:  # noqa: BLE001 - keep the performance results, fail below
            log.exception("drift check failed")
            details["drift_error"] = f"{type(exc).__name__}: {str(exc)[:300]}"
        else:
            details["drift"] = {k: found.get(k) for k in (
                "drift_share", "n_drifted", "n_columns", "threshold", "retrain_suggested",
                "drifted_columns", "empty_columns", "unused_columns", "current_days",
                "latest_url")}  # fmt: skip
            details["report_url"] = found.get("report_url")
        log.info("monitor: %s", details)
        if "drift_error" in details:
            raise RuntimeError(f"drift check failed: {details['drift_error']}")
        return dict(details)


if __name__ == "__main__":
    monitor(run_context(__doc__.splitlines()[0]))
