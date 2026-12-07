"""Live performance monitoring of the champion (spec Section 18, Step 8.1).

For each evaluated delivery day the rolling 7-day MAE (mean daily MAE of the evaluated days in
the 7 calendar days up to it) is divided by the champion's walk-forward backtest MAE:

* ``ratio > monitoring.mae_alert_ratio``                     -> ``degraded`` that day
* degraded on ``monitoring.consecutive_days`` calendar days in a row -> ``alert``
  (a day without evaluation breaks the streak)
* no backtest MAE or no evaluations                          -> ``no data``

``monitor`` writes the per-day result to ``site/daily_summary.csv`` on GitHub Pages (one row
per day and target, re-runs replace rows); the API computes the same states for the
dashboard (``/metrics/daily``).
Notifications and the retrain trigger use the ``alert`` state (Step 8.3).
"""

from __future__ import annotations

import logging
from datetime import date, timedelta
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sqlalchemy import Engine, text

from gridsense.config import settings

log = logging.getLogger(__name__)

ROLLING_DAYS = 7
SUMMARY_COLUMNS = ["date", "target", "model_version", "mae", "baseline_mae", "coverage",
                   "mae_7d", "backtest_mae", "ratio", "status"]  # fmt: skip


def load_evaluations(engine: Engine, target: str, first: date, last: date) -> pd.DataFrame:
    """``evaluation_daily`` rows of ``target`` for ``first..last`` (latest row per day)."""
    df = pd.read_sql(
        text(
            "SELECT delivery_date, model_version, mae, baseline_mae, coverage_p10_p90 "
            "FROM evaluation_daily WHERE target = :t AND delivery_date BETWEEN :lo AND :hi "
            "ORDER BY created_at"
        ),
        engine,
        params={"t": target, "lo": first, "hi": last},
    )
    return latest_per_day(df)


def latest_per_day(df: pd.DataFrame) -> pd.DataFrame:
    """One row per delivery day (the last one, i.e. the latest evaluation), sorted by day."""
    if df.empty:
        return df
    out = df.assign(delivery_date=pd.to_datetime(df["delivery_date"]).dt.date)
    return out.drop_duplicates("delivery_date", keep="last").sort_values("delivery_date")


def assess(
    evals: pd.DataFrame,
    backtest_mae: float | None,
    alert_ratio: float | None = None,
    consecutive_days: int | None = None,
    window: int = ROLLING_DAYS,
) -> pd.DataFrame:
    """Per evaluated day: mae_7d, ratio, streak of degraded days and status.

    ``evals`` needs ``delivery_date`` and ``mae`` (one row per day, see :func:`latest_per_day`).
    """
    alert_ratio = alert_ratio if alert_ratio is not None else settings.monitoring.mae_alert_ratio
    need = (
        consecutive_days if consecutive_days is not None else settings.monitoring.consecutive_days
    )
    if evals.empty:
        return evals.assign(mae_7d=[], backtest_mae=[], ratio=[], streak=[], status=[])
    days = pd.to_datetime(evals["delivery_date"])
    mae = pd.Series(evals["mae"].to_numpy(dtype=float), index=pd.DatetimeIndex(days))
    mae_7d = mae.rolling(f"{window}D").mean()  # calendar window, missing days skipped
    ratio = mae_7d / backtest_mae if backtest_mae else pd.Series(np.nan, index=mae.index)
    over = (ratio > alert_ratio).to_numpy()
    streak: list[int] = []
    prev_day: pd.Timestamp | None = None
    for day, is_over in zip(mae.index, over, strict=True):
        run = streak[-1] if streak and prev_day is not None and (day - prev_day).days == 1 else 0
        streak.append(run + 1 if is_over else 0)
        prev_day = day
    status = [
        "no data" if np.isnan(r) else "alert" if s >= need else "degraded" if o else "ok"
        for r, s, o in zip(ratio.to_numpy(), streak, over, strict=True)
    ]
    return evals.assign(mae_7d=mae_7d.to_numpy(), backtest_mae=backtest_mae,
                        ratio=ratio.to_numpy(), streak=streak, status=status)  # fmt: skip


def current_state(assessed: pd.DataFrame) -> dict[str, Any]:
    """Monitor result of the latest evaluated day (stored in ``pipeline_runs``)."""
    if assessed.empty:
        return {"days": 0, "state": "no data", "streak": 0, "alert": False}
    last = assessed.iloc[-1]
    since = pd.Timestamp(last["delivery_date"]) - pd.Timedelta(days=ROLLING_DAYS)
    recent = assessed[pd.to_datetime(assessed["delivery_date"]) > since]
    out: dict[str, Any] = {
        "day": str(last["delivery_date"]),
        "days": len(recent),
        "mae_7d": _round(last["mae_7d"]),
        "baseline_mae_7d": _round(recent["baseline_mae"].mean())
        if "baseline_mae" in recent
        else None,
        "backtest_mae": _round(last["backtest_mae"]),
        "ratio": _round(last["ratio"]),
        "state": str(last["status"]),
        "streak": int(last["streak"]),
        "alert": last["status"] == "alert",
    }
    return out


def _round(value: Any, digits: int = 3) -> float | None:
    if value is None or (isinstance(value, float) and np.isnan(value)):
        return None
    return round(float(value), digits)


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
    except Exception as exc:  # noqa: BLE001 - registry unreachable: report unknown
        log.warning("backtest MAE of the %s champion unavailable: %s", target, type(exc).__name__)
        return None


def summary_rows(assessed: pd.DataFrame, target: str) -> pd.DataFrame:
    """Rows for ``daily_summary.csv``."""
    if assessed.empty:
        return pd.DataFrame(columns=SUMMARY_COLUMNS)
    out = pd.DataFrame({
        "date": [str(d) for d in assessed["delivery_date"]],
        "target": target,
        "model_version": assessed.get("model_version"),
        "mae": assessed["mae"].to_numpy(),
        "baseline_mae": assessed.get("baseline_mae"),
        "coverage": assessed.get("coverage_p10_p90"),
        "mae_7d": assessed["mae_7d"].to_numpy(),
        "backtest_mae": assessed["backtest_mae"].to_numpy(),
        "ratio": assessed["ratio"].to_numpy(),
        "status": assessed["status"].to_numpy(),
    })  # fmt: skip
    numeric = ["mae", "baseline_mae", "coverage", "mae_7d", "backtest_mae", "ratio"]
    out[numeric] = out[numeric].astype(float)
    return out[SUMMARY_COLUMNS]


def upsert_summary(path: Path, rows: pd.DataFrame) -> bool:
    """Merge ``rows`` into the CSV (one row per date and target); True if the file changed."""
    old_text = path.read_text(encoding="utf-8") if path.exists() else ""
    frames = [rows]
    if old_text:
        frames.insert(0, pd.read_csv(path, dtype={"date": str}))
    merged = pd.concat([f for f in frames if not f.empty], ignore_index=True) if any(
        not f.empty for f in frames) else pd.DataFrame(columns=SUMMARY_COLUMNS)  # fmt: skip
    merged = (merged.reindex(columns=SUMMARY_COLUMNS)
              .drop_duplicates(["date", "target"], keep="last")
              .sort_values(["date", "target"]))  # fmt: skip
    new_text = merged.to_csv(index=False, float_format="%.3f", lineterminator="\n")
    if new_text == old_text:
        return False
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(new_text, encoding="utf-8", newline="\n")
    return True


def recent_window(until: date, days: int = 30) -> tuple[date, date]:
    """Delivery days re-assessed by each monitor run (extra week for the rolling MAE)."""
    return until - timedelta(days=days + ROLLING_DAYS), until
