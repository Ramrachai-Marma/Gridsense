"""``retrain``: weekly re-training of both models (spec Sections 14, 17).

Window ``schedules.retrain`` (Sunday early morning, Europe/Berlin); skips if this ISO week was
already retrained. For each target it runs the Step 4.5 pipeline without Optuna (tuned
parameters come from the config): DVC snapshot -> walk-forward backtest -> final fit -> SHAP
-> register. A new version becomes ``challenger`` (``champion`` only if none exists), then the
promotion gate (Step 7.3, ``models/promotion.py``) compares it with the champion on the same
window and promotes or rejects it. The data/model tests run first in the workflow and their
result arrives as ``GRIDSENSE_TESTS_PASSED`` (missing = not run = the gate rejects).
Afterwards the new data snapshots are pushed to the DVC remote (DagsHub).

Step 8.3: the monitor job starts this workflow when the error or drift rule fires (input
``reason``, stored in ``details["reason"]``); at the end an alert (``ALERT_WEBHOOK_URL``) reports
the promotion decision of every target.

Run by hand:   uv run python -m flows.retrain --manual [--force] [--targets price] [--reason ...]
"""

from __future__ import annotations

import logging
import os
import subprocess
import sys
from datetime import UTC, date, datetime, timedelta
from typing import TYPE_CHECKING, Any

from prefect import flow
from sqlalchemy import Engine

from flows.schedule import RunContext, run_context, skip_reason, skipped, succeeded_before
from gridsense.config import PROJECT_ROOT, settings
from gridsense.db import get_engine, pipeline_run
from gridsense.monitoring.actions import send_alert

if TYPE_CHECKING:
    import pandas as pd

log = logging.getLogger(__name__)

TARGETS = ("price", "ren_share")


def iso_week(ctx: RunContext) -> str:
    year, week, _ = ctx.today.isocalendar()
    return f"{year}-W{week:02d}"


def prepare_target(engine: Engine, name: str) -> tuple[pd.DataFrame, date, date]:
    """Target history and the feature-table day range it trains on."""
    from gridsense.evaluation.backtest import load_target, select_test_days
    from gridsense.features.build import LOOKBACK_DAYS

    data = load_target(engine, name)
    days = select_test_days(data, settings.backtest)
    return data, min(data["delivery_date"]) + timedelta(days=LOOKBACK_DAYS), days[-1]


def days_between(table: pd.DataFrame, first: date, last: date) -> pd.DataFrame:
    """Rows of ``table`` whose local delivery day lies in ``first``..``last``."""
    import pandas as pd

    from gridsense.timeutils import local_midnight_utc

    ts = pd.to_datetime(table["ts_utc"], utc=True)
    keep = (ts >= local_midnight_utc(first)) & (ts < local_midnight_utc(last + timedelta(days=1)))
    return table.loc[keep].reset_index(drop=True)


def shared_features(
    engine: Engine, ranges: dict[str, tuple[date, date]]
) -> dict[str, pd.DataFrame]:
    """One feature table for all targets, read from Neon once instead of once per target (#80)."""
    from gridsense.evaluation.backtest import feature_table

    first = min(a for a, _ in ranges.values())
    last = max(b for _, b in ranges.values())
    table = feature_table(engine, first, last)
    return {name: days_between(table, a, b) for name, (a, b) in ranges.items()}


def train_target(name: str, data: pd.DataFrame, table: pd.DataFrame) -> dict[str, Any]:
    """Train, backtest and register one target (no tuning)."""
    from gridsense.models.training import TARGETS as TRAINING_TARGETS
    from gridsense.models.training import train

    summary = train(TRAINING_TARGETS[name], table, data, tune_first=False)
    keep = ("version", "alias", "snapshot_id", "mae", "coverage_p10_p90", "skill")
    return {k: summary[k] for k in keep if k in summary}


def gate(name: str, version: str, tests_passed: bool) -> dict[str, Any]:
    """Promotion gate for the new challenger (Step 7.3)."""
    from gridsense.models.promotion import decide

    return decide(name, version, tests_passed)


def decision_lines(details: dict[str, Any], targets: tuple[str, ...]) -> list[str]:
    """One line per target: promotion decision, reason and the gate metrics."""
    lines = []
    for name in targets:
        result = details.get(name) or {}
        g = result.get("gate")
        if g is None:
            lines.append(f"{name}: v{result.get('version')} registered as {result.get('alias')}")
            continue
        lines.append(f"{name}: v{g.get('challenger')} vs champion v{g.get('champion')}: "
                     f"{str(g.get('decision', '')).upper()} - {g.get('reason')}")  # fmt: skip
    return lines


def dvc_push() -> str:
    """Push the snapshots to the DVC remote with the MLflow (DagsHub) credentials."""
    user = os.environ.get("MLFLOW_TRACKING_USERNAME")
    token = os.environ.get("MLFLOW_TRACKING_PASSWORD")
    if not (user and token):
        return "skipped (no DagsHub credentials in the environment)"
    dvc = [sys.executable, "-m", "dvc"]
    for key, value in (("auth", "basic"), ("user", user), ("password", token)):
        subprocess.run([*dvc, "remote", "modify", "--local", "dagshub", key, value],
                       cwd=PROJECT_ROOT, check=True, capture_output=True)  # fmt: skip
    targets = [str(p) for p in (PROJECT_ROOT / "data" / "snapshots").glob("*.dvc")]
    out = subprocess.run([*dvc, "push", *targets], cwd=PROJECT_ROOT, check=True,
                         capture_output=True, text=True)  # fmt: skip
    return out.stdout.strip().splitlines()[-1] if out.stdout.strip() else "pushed"


@flow(name="retrain", validate_parameters=False)
def retrain(
    ctx: RunContext | None = None,
    engine: Engine | None = None,
    targets: tuple[str, ...] = TARGETS,
    reason: str | None = None,
) -> dict[str, Any]:
    """Weekly challenger training for ``targets``."""
    ctx = ctx or RunContext(now=datetime.now(UTC), manual=True)
    engine = engine or get_engine()
    week = iso_week(ctx)
    with pipeline_run(engine, "retrain") as details:
        details["week"] = week
        details["targets"] = list(targets)
        if reason:
            details["reason"] = reason
        skip = skip_reason("retrain", ctx)
        if skip is None and not ctx.force and succeeded_before(engine, "retrain", "week", week):
            skip = f"already retrained in {week}"
        if skip:
            return skipped(details, skip)
        tests_passed = os.environ.get("GRIDSENSE_TESTS_PASSED", "").lower() == "true"
        details["tests_passed"] = tests_passed
        prepared = {name: prepare_target(engine, name) for name in targets}
        tables = shared_features(engine, {n: (p[1], p[2]) for n, p in prepared.items()})
        for name in targets:
            details[name] = train_target(name, prepared[name][0], tables.pop(name))
            if details[name].get("alias") == "challenger":
                details[name]["gate"] = gate(name, details[name]["version"], tests_passed)
            log.info("%s: %s", name, details[name])
        details["dvc_push"] = dvc_push()
        title = f"retrain {week} " + ("(triggered by monitor)" if reason else "(weekly)")
        lines = decision_lines(details, targets) + ([f"trigger: {reason}"] if reason else [])
        details["alert_sent"] = send_alert(title, lines)
        return dict(details)


if __name__ == "__main__":
    import argparse

    extra = argparse.ArgumentParser(add_help=False)
    extra.add_argument("--targets", nargs="+", choices=TARGETS, default=list(TARGETS))
    extra.add_argument("--reason", default="")
    known, rest = extra.parse_known_args()
    retrain(run_context(__doc__.splitlines()[0], rest), targets=tuple(known.targets),
            reason=known.reason or None)  # fmt: skip
