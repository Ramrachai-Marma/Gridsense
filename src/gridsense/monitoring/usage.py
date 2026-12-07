"""Free-tier usage of the database (Step 8.4).

:func:`collect` measures the Neon database: total size and, per table, the exact row count and
the size on disk (table + indexes + TOAST). :func:`assess` compares the total with the free
plan limit (``monitoring.neon_storage_limit_mb``) and flags it at
``monitoring.storage_warn_share`` (70 %). The monthly ``usage`` job stores each report in
``pipeline_runs``; :func:`usage_table` turns all stored reports into ``usage.csv``, which the
monitor job publishes on GitHub Pages next to the daily summary.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pandas as pd
from sqlalchemy import Engine, text

from gridsense.config import settings

MB = 1024 * 1024
USAGE_COLUMNS = ["month", "checked_at", "table", "rows", "table_mb", "db_mb", "limit_mb",
                 "used_share"]  # fmt: skip


def collect(engine: Engine) -> dict[str, Any]:
    """Database size and exact rows / size of every user table."""
    with engine.connect() as conn:
        db_bytes = int(
            conn.execute(text("SELECT pg_database_size(current_database())")).scalar_one()
        )
        tables = conn.execute(text(
            "SELECT relname, pg_total_relation_size(relid) FROM pg_stat_user_tables "
            "ORDER BY pg_total_relation_size(relid) DESC")).all()  # fmt: skip
        out = []
        for name, size in tables:
            rows = conn.execute(text(f'SELECT count(*) FROM "{name}"')).scalar_one()
            out.append({"table": str(name), "rows": int(rows), "mb": round(int(size) / MB, 2)})
    return {"db_mb": round(db_bytes / MB, 1), "tables": out}


def assess(
    report: dict[str, Any], limit_mb: float | None = None, warn_share: float | None = None
) -> dict[str, Any]:
    """Add the used share of the free storage and the warning flag."""
    limit = settings.monitoring.neon_storage_limit_mb if limit_mb is None else limit_mb
    warn = settings.monitoring.storage_warn_share if warn_share is None else warn_share
    share = report["db_mb"] / limit if limit else 0.0
    return {**report, "limit_mb": limit, "used_share": round(share, 3),
            "warn_share": warn, "warning": share >= warn}  # fmt: skip


def usage_table(engine: Engine) -> pd.DataFrame:
    """One row per table of every stored monthly report (oldest first)."""
    with engine.connect() as conn:
        runs = conn.execute(text(
            "SELECT started_at, details FROM pipeline_runs WHERE flow_name = 'usage' "
            "AND status = 'success' AND details ? 'tables' ORDER BY started_at")).all()  # fmt: skip
    rows = []
    for started, d in runs:
        checked = started.isoformat(timespec="minutes")
        for t in d["tables"]:
            rows.append({"month": d.get("month"), "checked_at": checked,
                         "table": t["table"], "rows": t["rows"], "table_mb": t["mb"],
                         "db_mb": d["db_mb"], "limit_mb": d["limit_mb"],
                         "used_share": d["used_share"]})  # fmt: skip
    return pd.DataFrame(rows, columns=USAGE_COLUMNS)


def write_usage(engine: Engine, path: Path) -> int:
    """Write ``usage.csv`` (nothing if no report exists yet); returns the number of rows."""
    table = usage_table(engine)
    if table.empty:
        return 0
    path.parent.mkdir(parents=True, exist_ok=True)
    table.to_csv(path, index=False, lineterminator="\n")
    return len(table)
