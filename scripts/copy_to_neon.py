"""One-off copy of the local GridSense database to Neon (Step 7.1, decision #52).

Source: DATABASE_URL (local PostgreSQL). Target: NEON_DATABASE_URL. Both are read from the
environment or ``.env`` and are never printed.

1. ``alembic upgrade head`` on the target (same schema as local).
2. Every table is streamed with binary COPY. The Neon free tier has 1 GB, so the two large
   tables keep only the rows the code reads: the 4 weather variables used as features, and
   the wind actuals used as features. The full history stays local and in the DVC snapshots.
3. Sequences are reset, then row counts are compared (source with the same filter vs target).

Refuses to write into a target that already has data, unless ``--replace``::

    uv run python scripts/copy_to_neon.py            # copy + report
    uv run python scripts/copy_to_neon.py --check    # only compare row counts
"""

from __future__ import annotations

import argparse
import os
import sys
import time
from pathlib import Path

import psycopg
from dotenv import dotenv_values
from sqlalchemy.engine import make_url

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from gridsense.features.build import WEATHER_FEATURES  # noqa: E402

# Rows copied per table (None = all). Keep in line with what the code reads (decision #52).
FILTERS: dict[str, str | None] = {
    "prices": None,
    "generation_forecast": None,
    "renewable_share": None,
    "raw_api_responses": None,
    "predictions": None,
    "evaluation_daily": None,
    "pipeline_runs": None,
    "weather_forecast": "variable IN ({})".format(
        ", ".join(f"'{v}'" for v in sorted(WEATHER_FEATURES.values()))
    ),
    "generation_actual": "production_type IN ('wind_onshore', 'wind_offshore')",
}
SEQUENCES = {"pipeline_runs": "id", "renewable_share": "id", "raw_api_responses": "id"}


def setting(name: str) -> str:
    value = os.environ.get(name) or dotenv_values(ROOT / ".env").get(name)
    if not value:
        raise SystemExit(f"{name} is not set (environment or .env)")
    return value


def libpq(url: str) -> str:
    """SQLAlchemy URL -> libpq conninfo for psycopg."""
    return make_url(url).set(drivername="postgresql").render_as_string(hide_password=False)


def host(url: str) -> str:
    return str(make_url(url).host)


def where(table: str) -> str:
    cond = FILTERS[table]
    return f" WHERE {cond}" if cond else ""


def count(conn: psycopg.Connection, table: str, filtered: bool) -> int:
    sql = f"SELECT count(*) FROM {table}" + (where(table) if filtered else "")
    row = conn.execute(sql).fetchone()
    return int(row[0]) if row else 0


def columns(conn: psycopg.Connection, table: str) -> list[str]:
    rows = conn.execute(
        "SELECT column_name FROM information_schema.columns WHERE table_schema = 'public' "
        "AND table_name = %s ORDER BY ordinal_position",
        (table,),
    ).fetchall()
    return [r[0] for r in rows]


def migrate(target_url: str) -> None:
    from alembic import command
    from alembic.config import Config

    cfg = Config(str(ROOT / "alembic.ini"))
    cfg.set_main_option("script_location", str(ROOT / "migrations"))
    cfg.cmd_opts = argparse.Namespace(x=[f"url={target_url}"])
    command.upgrade(cfg, "head")


def copy_table(src: psycopg.Connection, dst: psycopg.Connection, table: str) -> None:
    cols = ", ".join(columns(src, table))
    out_sql = f"COPY (SELECT {cols} FROM {table}{where(table)}) TO STDOUT (FORMAT BINARY)"
    in_sql = f"COPY {table} ({cols}) FROM STDIN (FORMAT BINARY)"
    with src.cursor().copy(out_sql) as out, dst.cursor().copy(in_sql) as sink:
        for chunk in out:
            sink.write(chunk)


def report(src: psycopg.Connection, dst: psycopg.Connection) -> bool:
    ok = True
    print(f"{'table':22s} {'local (all)':>12s} {'local (copied)':>15s} {'neon':>10s}")
    for table in FILTERS:
        total, expected, got = (
            count(src, table, False),
            count(src, table, True),
            count(dst, table, False),
        )
        flag = "ok" if expected == got else "MISMATCH"
        ok &= expected == got
        print(f"{table:22s} {total:>12,} {expected:>15,} {got:>10,}  {flag}")
    size = dst.execute("SELECT pg_size_pretty(pg_database_size(current_database()))").fetchone()
    print(f"neon database size: {size[0] if size else '?'}")
    return ok


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--replace", action="store_true", help="truncate the target first")
    parser.add_argument("--check", action="store_true", help="only compare row counts")
    args = parser.parse_args()
    source_url, target_url = setting("DATABASE_URL"), setting("NEON_DATABASE_URL")
    if host(source_url) == host(target_url):
        raise SystemExit("source and target are the same host - refusing")
    print(f"source: {host(source_url)}  ->  target: {host(target_url)}")

    if not args.check:
        migrate(target_url)
    with psycopg.connect(libpq(source_url)) as src, psycopg.connect(libpq(target_url)) as dst:
        if args.check:
            return 0 if report(src, dst) else 1
        existing = sum(count(dst, t, False) for t in FILTERS)
        if existing and not args.replace:
            raise SystemExit(f"target already holds {existing:,} rows; use --replace")
        dst.execute("TRUNCATE " + ", ".join(FILTERS))
        for table in FILTERS:
            t0 = time.monotonic()
            copy_table(src, dst, table)
            print(f"copied {table} ({time.monotonic() - t0:.0f} s)", flush=True)
        for table, col in SEQUENCES.items():
            dst.execute(
                f"SELECT setval(pg_get_serial_sequence('{table}', '{col}'), "
                f"COALESCE((SELECT max({col}) FROM {table}), 1))"
            )
        dst.commit()
        dst.execute("ANALYZE")
        return 0 if report(src, dst) else 1


if __name__ == "__main__":
    raise SystemExit(main())
