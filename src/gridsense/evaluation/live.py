"""Live evaluation: stored forecasts vs. actuals -> ``evaluation_daily`` (spec Sections 12, 14).

For a target and local delivery day the forecast evaluated is the latest one issued at or
before that day's cutoff (the one users saw). It is scored once every slot has an actual:

* price: the day-ahead auction result, public on D-1 at ~13:00, so tomorrow's forecast can
  be scored the same afternoon;
* renewable share: the measured share, complete a few hours after the day ends.

Metrics are those of Section 12.2 with the seasonal-naive-7d forecast (same slot one week
earlier) as baseline. Rows are upserted on (delivery_date, target, model_version), so
re-running never duplicates anything.
"""

from __future__ import annotations

from datetime import date
from typing import Any

import pandas as pd
from sqlalchemy import Engine, text

from gridsense.config import settings
from gridsense.evaluation.metrics import evaluate_day
from gridsense.models.baselines import day_index, same_slot_reference
from gridsense.timeutils import forecast_cutoff
from gridsense.validation.schemas import TS_UNIT

BASELINE_LAG_DAYS = 7
COLUMNS = ["mae", "rmse", "pinball_p10", "pinball_p50", "pinball_p90", "coverage_p10_p90",
           "baseline_mae", "n_slots"]  # fmt: skip


def _series(df: pd.DataFrame, value: str) -> pd.Series:
    index = pd.DatetimeIndex(pd.to_datetime(df["ts_utc"], utc=True)).as_unit(TS_UNIT)
    return pd.Series(df[value].to_numpy(dtype=float), index=index)


def stored_forecast(engine: Engine, target: str, day: date) -> tuple[pd.DataFrame, str] | None:
    """Latest forecast for ``day`` issued at or before its cutoff: (p10/p50/p90, version)."""
    slots = day_index(day)
    params: dict[str, Any] = {
        "t": target,
        "a": slots[0].to_pydatetime(),
        "b": slots[-1].to_pydatetime(),
        "cutoff": forecast_cutoff(day),
    }
    with engine.connect() as conn:
        head = conn.execute(
            text(
                "SELECT issue_time_utc, model_version FROM predictions WHERE target = :t "
                "AND ts_utc >= :a AND ts_utc <= :b AND issue_time_utc <= :cutoff "
                "ORDER BY issue_time_utc DESC, created_at DESC LIMIT 1"
            ),
            params,
        ).first()
        if head is None:
            return None
        rows = pd.read_sql(
            text(
                "SELECT ts_utc, p10, p50, p90 FROM predictions WHERE target = :t AND ts_utc >= :a "
                "AND ts_utc <= :b AND issue_time_utc = :issue AND model_version = :v"
            ),
            conn,
            params={**params, "issue": head[0], "v": head[1]},
        )
    frame = pd.DataFrame({q: _series(rows, q) for q in ("p10", "p50", "p90")}).reindex(slots)
    return frame, str(head[1])


def actuals(engine: Engine, target: str, first: date, last: date) -> pd.Series:
    """Actual values per slot for local days ``first``..``last``."""
    a = day_index(first)[0].to_pydatetime()
    b = day_index(last)[-1].to_pydatetime()
    if target == "price":
        sql = ("SELECT ts_utc, price_eur_mwh AS v FROM prices WHERE bzn = :bzn "
               "AND ts_utc >= :a AND ts_utc <= :b")  # fmt: skip
        params: dict[str, Any] = {"bzn": settings.market.bzn, "a": a, "b": b}
    elif target == "ren_share":
        sql = ("SELECT ts_utc, share_pct AS v FROM renewable_share WHERE kind = 'actual' "
               "AND ts_utc >= :a AND ts_utc <= :b")  # fmt: skip
        params = {"a": a, "b": b}
    else:
        raise ValueError(f"unknown target {target!r}")
    df = pd.read_sql(text(sql), engine, params=params).dropna(subset=["v"])
    return _series(df, "v").sort_index()


def evaluate_stored(engine: Engine, target: str, day: date) -> dict[str, Any] | None:
    """Metrics of the stored forecast for ``day`` (None if forecast or actuals are missing)."""
    found = stored_forecast(engine, target, day)
    if found is None:
        return None
    fc, version = found
    slots = day_index(day)
    history = actuals(engine, target, day - pd.Timedelta(days=BASELINE_LAG_DAYS), day)
    y = history.reindex(slots)
    if y.isna().any() or fc["p50"].isna().any():
        return None
    baseline = same_slot_reference(history, day, BASELINE_LAG_DAYS)
    has_interval = bool(fc[["p10", "p90"]].notna().all().all())
    metrics = evaluate_day(
        y.to_numpy(),
        fc["p10"].to_numpy() if has_interval else None,
        fc["p50"].to_numpy(),
        fc["p90"].to_numpy() if has_interval else None,
        baseline.to_numpy() if baseline.notna().all() else None,
    )
    row = {k: metrics.get(k) for k in COLUMNS}
    return {"delivery_date": day, "target": target, "model_version": version, **row}


def already_evaluated(engine: Engine, target: str, day: date) -> bool:
    with engine.connect() as conn:
        row = conn.execute(
            text("SELECT 1 FROM evaluation_daily WHERE target = :t AND delivery_date = :d"),
            {"t": target, "d": day},
        ).first()
    return row is not None


def write_evaluation(engine: Engine, row: dict[str, Any]) -> None:
    """Upsert one ``evaluation_daily`` row."""
    cols = ["delivery_date", "target", "model_version", *COLUMNS]
    updates = ", ".join(f"{c} = EXCLUDED.{c}" for c in COLUMNS)
    sql = text(
        f"INSERT INTO evaluation_daily ({', '.join(cols)}) VALUES "
        f"({', '.join(':' + c for c in cols)}) ON CONFLICT (delivery_date, target, model_version) "
        f"DO UPDATE SET {updates}, created_at = now()"
    )
    with engine.begin() as conn:
        conn.execute(sql, {c: row[c] for c in cols})
