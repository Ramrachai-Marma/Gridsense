"""``usage``: monthly free-tier usage report (Step 8.4).

Measures the Neon database (total size, rows and size per table), stores the report in
``pipeline_runs`` and warns when the database passes ``monitoring.storage_warn_share`` (70 %)
of the free storage (``monitoring.neon_storage_limit_mb``): a GitHub warning annotation plus an
alert (:mod:`gridsense.monitoring.actions`). Runs once per calendar month (the workflow fires
on the 1st); a second run in the same month skips unless ``--force``. The monitor job publishes
all reports as ``usage.csv`` on GitHub Pages.

Run by hand:   uv run python -m flows.usage --manual [--force]
"""

from __future__ import annotations

import logging
import os
from collections.abc import Callable
from datetime import UTC, datetime
from typing import Any

from prefect import flow
from sqlalchemy import Engine

from flows.schedule import RunContext, run_context, skipped, succeeded_before
from gridsense.db import get_engine, pipeline_run
from gridsense.monitoring.actions import send_alert
from gridsense.monitoring.usage import assess, collect

log = logging.getLogger(__name__)

Alert = Callable[[str, list[str]], bool]


def alert(title: str, lines: list[str]) -> bool:
    return send_alert(title, lines)


@flow(name="usage", validate_parameters=False)
def usage(
    ctx: RunContext | None = None, engine: Engine | None = None, notify: Alert = alert
) -> dict[str, Any]:
    """Measure the database against the free plan and warn above the threshold."""
    ctx = ctx or RunContext(now=datetime.now(UTC), manual=True)
    engine = engine or get_engine()
    month = ctx.local.strftime("%Y-%m")
    with pipeline_run(engine, "usage") as details:
        details["month"] = month
        if not ctx.force and succeeded_before(engine, "usage", "month", month):
            return skipped(details, f"usage already reported for {month}")
        details.update(assess(collect(engine)))
        summary = (f"Neon storage {details['db_mb']:.0f} MB of {details['limit_mb']:.0f} MB "
                   f"({details['used_share']:.0%})")  # fmt: skip
        log.info("%s; tables: %s", summary, details["tables"])
        if details["warning"]:
            largest = ", ".join(f"{t['table']} {t['mb']:.0f} MB" for t in details["tables"][:3])
            if os.environ.get("GITHUB_ACTIONS"):
                print(f"::warning title=Neon storage above {details['warn_share']:.0%}::{summary}")
            details["alert_sent"] = notify(
                f"free-tier usage {month}",
                [f"{summary}, warning at {details['warn_share']:.0%}", f"largest: {largest}",
                 "free space: drop old forecast issues or upgrade (see README, Operations)"],
            )  # fmt: skip
        return dict(details)


if __name__ == "__main__":
    usage(run_context(__doc__.splitlines()[0]))
