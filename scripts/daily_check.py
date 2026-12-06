"""Daily production check for the 7 live days (Step 7.7). Read-only.

For each delivery day of the last week (up to tomorrow) it shows whether both targets were
forecast (slots, issue time, when stored) and evaluated (MAE vs baseline, P10-P90 coverage),
then every job of the last 24 h that did not succeed::

    DATABASE_URL=<neon url> uv run python scripts/daily_check.py            # last 7 days
    DATABASE_URL=<neon url> uv run python scripts/daily_check.py --days 10

Day verdicts: OK (forecast + evaluation), PENDING (forecast stored, actuals not public yet),
MISSING FORECAST, NOT EVALUATED, INCOMPLETE (fewer slots than the day has), WORSE THAN
BASELINE (pipeline worked, but the model's MAE is above the naive baseline's).
"""

from __future__ import annotations

import argparse
import sys
from dataclasses import dataclass
from datetime import UTC, date, datetime, timedelta
from typing import Any

import pandas as pd
from sqlalchemy import Engine, text

from gridsense.timeutils import local_midnight_utc, local_tz, slots_for_local_day

TARGETS = ("price", "ren_share")


@dataclass
class DayCheck:
    """Forecast + evaluation state of one delivery day."""

    day: date
    verdict: str
    lines: list[str]


def check_day(day: date, preds: pd.DataFrame, evals: pd.DataFrame, now: datetime) -> DayCheck:
    """Verdict for ``day`` from its prediction summary and evaluation rows.

    ``preds``: target, issue_time_utc, model_version, slots, stored_at (latest issue per target).
    ``evals``: target, mae, baseline_mae, coverage_p10_p90, n_slots.
    """
    need = len(slots_for_local_day(day))
    lines: list[str] = []
    verdicts: list[str] = []
    for target in TARGETS:
        p = preds[preds["target"] == target]
        if p.empty:
            verdicts.append("MISSING FORECAST")
            lines.append(f"{target:9} no forecast stored")
            continue
        row = p.sort_values("issue_time_utc").iloc[-1]
        issued = pd.Timestamp(row["issue_time_utc"]).tz_convert(local_tz())
        stored = pd.Timestamp(row["stored_at"]).tz_convert(local_tz())
        text_ = (f"{target:9} {int(row['slots'])}/{need} slots, issued {issued:%a %d %H:%M}, "
                 f"stored {stored:%a %d %H:%M} ({row['model_version']})")  # fmt: skip
        if int(row["slots"]) < need:
            verdicts.append("INCOMPLETE")
        e = evals[evals["target"] == target]
        if not e.empty:
            ev = e.iloc[-1]
            text_ += (f" | MAE {ev['mae']:.2f} vs baseline {ev['baseline_mae']:.2f}, "
                      f"coverage {ev['coverage_p10_p90']:.2f}")  # fmt: skip
            if ev["mae"] > ev["baseline_mae"]:
                verdicts.append("WORSE THAN BASELINE")
                text_ += "  <- worse than baseline"
        elif now >= local_midnight_utc(day + timedelta(days=2)):
            verdicts.append("NOT EVALUATED")  # a full day after D ended: actuals are public
            text_ += " | not evaluated"
        else:
            verdicts.append("PENDING")
            text_ += " | evaluation pending (actuals not complete yet)"
        lines.append(text_)
    order = ["MISSING FORECAST", "INCOMPLETE", "NOT EVALUATED", "WORSE THAN BASELINE", "PENDING"]
    verdict = next((v for v in order if v in verdicts), "OK")
    return DayCheck(day, verdict, lines)


def load_predictions(engine: Engine, first: date, last: date) -> pd.DataFrame:
    """Latest issue per (delivery day, target) with slot count and storage time."""
    sql = text(
        "SELECT target, issue_time_utc, model_version, ts_utc, created_at FROM predictions "
        "WHERE ts_utc >= :lo AND ts_utc < :hi"
    )
    bounds = {"lo": local_midnight_utc(first), "hi": local_midnight_utc(last + timedelta(days=1))}
    df = pd.read_sql(sql, engine, params=bounds)
    if df.empty:
        return pd.DataFrame(columns=["day", "target", "issue_time_utc", "model_version",
                                     "slots", "stored_at"])  # fmt: skip
    df["day"] = pd.to_datetime(df["ts_utc"], utc=True).dt.tz_convert(local_tz()).dt.date
    return df.groupby(["day", "target", "issue_time_utc", "model_version"], as_index=False).agg(
        slots=("ts_utc", "count"), stored_at=("created_at", "max")
    )


def load_evaluations(engine: Engine, first: date, last: date) -> pd.DataFrame:
    sql = text(
        "SELECT delivery_date AS day, target, mae, baseline_mae, coverage_p10_p90, n_slots "
        "FROM evaluation_daily WHERE delivery_date BETWEEN :lo AND :hi ORDER BY created_at"
    )
    return pd.read_sql(sql, engine, params={"lo": first, "hi": last})


def problem_runs(engine: Engine, since: datetime) -> pd.DataFrame:
    """Jobs since ``since`` that did not succeed (failed, skipped, running)."""
    sql = text(
        "SELECT flow_name, status, started_at, details ->> 'reason' AS reason, "
        "details ->> 'error' AS error FROM pipeline_runs "
        "WHERE started_at >= :since AND status <> 'success' ORDER BY started_at"
    )
    return pd.read_sql(sql, engine, params={"since": since})


def report(engine: Engine, days: int = 7, now: datetime | None = None) -> tuple[str, bool]:
    """Text report and whether all finished days are OK."""
    now = now or datetime.now(UTC)
    last = now.astimezone(local_tz()).date() + timedelta(days=1)  # tomorrow
    first = last - timedelta(days=days - 1)
    preds = load_predictions(engine, first, last)
    evals = load_evaluations(engine, first, last)
    out: list[str] = [f"GridSense daily check {now.astimezone(local_tz()):%Y-%m-%d %H:%M} Berlin",
                      ""]  # fmt: skip
    healthy = True
    for i in range(days):
        day = first + timedelta(days=i)
        res = check_day(day, preds[preds["day"] == day], evals[evals["day"] == day], now)
        healthy &= res.verdict in ("OK", "PENDING")
        out.append(f"{day:%a %Y-%m-%d}  {res.verdict}")
        out += [f"    {line}" for line in res.lines]
    runs = problem_runs(engine, now - timedelta(hours=24))
    out += ["", "Jobs of the last 24 h that did not succeed:"]
    if runs.empty:
        out.append("    none")
    for r in runs.to_dict("records"):
        healthy &= r["status"] != "failed"
        out.append(f"    {_local(r['started_at'])}  {r['flow_name']:16} {r['status']:8} "
                   f"{(r['error'] or r['reason'] or '')[:120]}")  # fmt: skip
    out += ["", "ALL OK" if healthy else "ATTENTION: see the lines above"]
    return "\n".join(out), healthy


def _local(ts: Any) -> str:
    return f"{pd.Timestamp(ts).tz_convert(local_tz()):%a %d %H:%M}"


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Daily production check (read-only)")
    parser.add_argument("--days", type=int, default=7, help="delivery days up to tomorrow")
    args = parser.parse_args(argv)
    from gridsense.db import get_engine

    text_, healthy = report(get_engine(), args.days)
    print(text_)
    return 0 if healthy else 1


if __name__ == "__main__":
    sys.exit(main())
