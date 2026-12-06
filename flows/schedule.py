"""Run guards for the scheduled jobs on GitHub Actions (Step 7.2, decision #53).

GitHub cron runs in UTC and may start late or twice, so every workflow fires at several UTC
times that cover both Berlin offsets (CET = UTC+1, CEST = UTC+2). Before doing any work a job
asks :func:`skip_reason`:

* outside its Europe/Berlin window (``schedules.<job>`` in the config) -> skip; a manual run
  (workflow_dispatch) ignores the window, unless it was sent by the external on-time
  trigger with ``--scheduled`` (cron-job.org, decision #61);
* work for that day already done (checked against the database by the job) -> skip, unless
  ``--force``.

Every run, also a skipped one, is written to ``pipeline_runs``.
"""

from __future__ import annotations

import argparse
import logging
import os
from dataclasses import dataclass
from datetime import UTC, date, datetime, time
from typing import Any

from sqlalchemy import Engine, text

from gridsense.config import RunWindow, settings
from gridsense.timeutils import local_tz

log = logging.getLogger(__name__)


@dataclass(frozen=True)
class RunContext:
    """How a job was started."""

    now: datetime  # UTC
    manual: bool = False  # workflow_dispatch / command line: ignore the time window
    force: bool = False  # redo work that is already done

    @property
    def local(self) -> datetime:
        return self.now.astimezone(local_tz())

    @property
    def today(self) -> date:
        """Local (Berlin) calendar day."""
        return self.local.date()


def window(job: str) -> RunWindow:
    """Configured run window of ``job``."""
    found: RunWindow = getattr(settings.schedules, job)
    return found


def in_window(job: str, now: datetime) -> bool:
    """True if Berlin local time of ``now`` lies in the job's window (start <= t <= end)."""
    w = window(job)
    local = now.astimezone(local_tz())
    if w.weekday is not None and local.weekday() != w.weekday:
        return False
    t = local.time().replace(tzinfo=None)
    return w.start <= t <= w.end


def past(job: str, now: datetime, field: str = "give_up") -> bool:
    """True if Berlin local time of ``now`` is at or after the window's ``field`` time."""
    limit: time | None = getattr(window(job), field)
    return limit is not None and now.astimezone(local_tz()).time().replace(tzinfo=None) >= limit


def skip_reason(job: str, ctx: RunContext) -> str | None:
    """Why ``job`` should not run now (None = run)."""
    if ctx.manual:
        return None
    if not in_window(job, ctx.now):
        w = window(job)
        day = "" if w.weekday is None else f" on weekday {w.weekday}"
        return (f"outside window {w.start:%H:%M}-{w.end:%H:%M} Europe/Berlin{day} "
                f"(now {ctx.local:%a %H:%M})")  # fmt: skip
    return None


def succeeded_before(engine: Engine, flow_name: str, key: str, value: str) -> bool:
    """True if a successful ``flow_name`` run with ``details[key] == value`` exists."""
    with engine.connect() as conn:
        row = conn.execute(
            text(
                "SELECT 1 FROM pipeline_runs WHERE flow_name = :f AND status = 'success' "
                "AND details ->> :k = :v LIMIT 1"
            ),
            {"f": flow_name, "k": key, "v": value},
        ).first()
    return row is not None


def run_context(description: str, argv: list[str] | None = None) -> RunContext:
    """Command-line options shared by all jobs.

    ``--manual`` is implied when GitHub started the run by hand (GITHUB_EVENT_NAME is
    workflow_dispatch), except with ``--scheduled``: the on-time trigger (cron-job.org) also
    uses workflow_dispatch but must keep the window (decision #61). ``--now`` fakes the clock
    (ISO time with offset) for testing.
    """
    parser = argparse.ArgumentParser(description=description)
    parser.add_argument("--manual", action="store_true", help="ignore the time window")
    parser.add_argument("--force", action="store_true", help="redo work already done")
    parser.add_argument("--scheduled", action="store_true",
                        help="external on-time trigger: keep the time window")  # fmt: skip
    parser.add_argument("--now", type=datetime.fromisoformat, help="pretend it is this time")
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(name)s %(message)s")
    now = args.now or datetime.now(UTC)
    if now.tzinfo is None:
        raise SystemExit("--now needs a UTC offset, e.g. 2026-12-01T10:15:00+01:00")
    dispatched = os.environ.get("GITHUB_EVENT_NAME") == "workflow_dispatch" and not args.scheduled
    manual = args.manual or dispatched
    return RunContext(now=now.astimezone(UTC), manual=manual, force=args.force)


def skipped(details: dict[str, Any], reason: str) -> dict[str, Any]:
    """Mark a run as skipped (recorded in pipeline_runs, exit code 0)."""
    details["status"] = "skipped"
    details["reason"] = reason
    log.info("skipped: %s", reason)
    return dict(details)  # a copy: pipeline_run pops "status" from ``details`` when it ends
