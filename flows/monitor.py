"""``monitor``: daily health check of the live forecasts (spec Section 18, Step 8.1).

Window ``schedules.monitor`` (17:00 Europe/Berlin, after prices and evaluation); skips if it
already ran today. For each target the evaluated days of the last 30 days are assessed with
:mod:`gridsense.monitoring.performance` (rolling 7-day MAE / champion backtest MAE, alert after
``monitoring.consecutive_days`` degraded days in a row). The latest state goes to
``pipeline_runs`` and every assessed day to ``site/daily_summary.csv``, which the monitor
workflow publishes on GitHub Pages with the drift reports (no commit, decision #67). Then the
data drift check (:mod:`gridsense.monitoring.drift`, Step 8.2) writes the Evidently report
into ``site/`` and stores its summary (``drift``, ``report_url``). If the drift check fails,
the performance results are kept and the run still ends red.

Step 8.3: if the error rule or the drift rule fires, the run sends an alert
(``ALERT_WEBHOOK_URL``) and - outside the cooldown - starts the ``retrain`` workflow, which
applies the promotion gate (:mod:`gridsense.monitoring.actions`). The decision is stored as
``details["retrain"]`` (none / cooldown / trigger). ``--alert-ratio`` and ``--drift-threshold``
override the thresholds for one run only (demonstration, decision #66).

Run by hand:   uv run python -m flows.monitor --manual [--force] [--drift-threshold 0.05]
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
from gridsense.monitoring.actions import (
    decide_retrain,
    dispatch_workflow,
    last_retrain,
    retrain_reasons,
    send_alert,
)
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
from gridsense.monitoring.usage import write_usage

log = logging.getLogger(__name__)

SITE_DIR = Path("site")  # published to GitHub Pages by the monitor workflow
SUMMARY_PATH = SITE_DIR / "daily_summary.csv"
SUMMARY_DAYS = 30
DriftRunner = Callable[[Engine, date, Path], dict[str, Any]]
Trigger = Callable[[dict[str, str]], None]
Alert = Callable[[str, list[str]], bool]


def start_retrain(inputs: dict[str, str]) -> None:
    dispatch_workflow("retrain.yml", inputs)


def alert(title: str, lines: list[str]) -> bool:
    return send_alert(title, lines)


def act(engine: Engine, ctx: RunContext, details: dict[str, Any], trigger: Trigger,
        notify: Alert) -> None:  # fmt: skip
    """Alert and (outside the cooldown) start the retrain workflow if a rule fired."""
    reasons = retrain_reasons(details)
    decision = decide_retrain(reasons, last_retrain(engine), ctx.now)
    if decision["action"] == "trigger":
        try:
            trigger({"force": "true", "reason": "; ".join(reasons)[:900]})
            decision["dispatched"] = True
        except Exception as exc:  # noqa: BLE001 - record it, the alert still goes out
            log.exception("could not start the retrain workflow")
            decision["dispatched"] = False
            decision["error"] = f"{type(exc).__name__}: {str(exc)[:200]}"
    details["retrain"] = decision
    if not reasons:
        return
    action = {
        "trigger": "retrain workflow started" if decision.get("dispatched")
        else f"retrain NOT started ({decision.get('error')})",
        "cooldown": f"no retrain: cooldown until {decision.get('next_possible', '')[:16]}",
    }[decision["action"]]  # fmt: skip
    lines = [*reasons, action]
    if details.get("report_url"):
        lines.append(f"drift report: {details['report_url']}")
    if details.get("overrides"):
        lines.append(f"thresholds overridden for this run: {details['overrides']}")
    details["alert_sent"] = notify(f"monitor rule fired ({ctx.today})", lines)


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
    trigger: Trigger = start_retrain,
    notify: Alert = alert,
    alert_ratio: float | None = None,
    drift_threshold: float | None = None,
) -> dict[str, Any]:
    """Rolling live error vs. the champion's backtest error and the alert rule, per target."""
    ctx = ctx or RunContext(now=datetime.now(UTC), manual=True)
    engine = engine or get_engine()
    with pipeline_run(engine, "monitor") as details:
        details["today"] = ctx.today.isoformat()
        given = {"alert_ratio": alert_ratio, "drift_threshold": drift_threshold}
        overrides = {k: v for k, v in given.items() if v is not None}
        if overrides:
            details["overrides"] = overrides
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
                              champion_backtest_mae(target), alert_ratio=alert_ratio)  # fmt: skip
            details[target] = current_state(assessed)
            if details[target]["alert"]:
                log.warning("ALERT %s: %s", target, details[target])
            if not assessed.empty:
                assessed = assessed[assessed["delivery_date"] >= report_from]
            rows.append(summary_rows(assessed, target))
        frames = [r for r in rows if not r.empty]
        details["summary_changed"] = bool(frames) and upsert_summary(
            summary_path, pd.concat(frames, ignore_index=True))  # fmt: skip
        try:  # monthly Neon usage reports (Step 8.4), published next to the summary
            details["usage_rows"] = write_usage(engine, summary_path.parent / "usage.csv")
        except Exception:  # noqa: BLE001 - a missing usage table must not stop monitoring
            log.exception("usage.csv not written")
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
            if drift_threshold is not None and found.get("drift_share") is not None:
                details["drift"]["threshold"] = drift_threshold
                details["drift"]["retrain_suggested"] = found["drift_share"] >= drift_threshold
        act(engine, ctx, details, trigger, notify)
        log.info("monitor: %s", details)
        if "drift_error" in details:
            raise RuntimeError(f"drift check failed: {details['drift_error']}")
        return dict(details)


if __name__ == "__main__":
    import argparse

    extra = argparse.ArgumentParser(add_help=False)
    extra.add_argument("--alert-ratio", type=float, default=None)
    extra.add_argument("--drift-threshold", type=float, default=None)
    known, rest = extra.parse_known_args()
    monitor(run_context(__doc__.splitlines()[0], rest), alert_ratio=known.alert_ratio,
            drift_threshold=known.drift_threshold)  # fmt: skip
