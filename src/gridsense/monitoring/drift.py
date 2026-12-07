"""Data drift of the live features (spec Section 18, Step 8.2) with Evidently.

* Reference: the feature table of the champion's training window (from its MLflow run).
* Current: the features of the last 7 forecast days, rebuilt as of each day's cutoff, i.e.
  exactly what the model saw.
* Columns: every numeric feature of the feature table (Section 10). A column that is empty
  in the reference window never reached the model (e.g. provider wind/solar forecasts are
  published after the cutoff); it is listed under ``unused_columns`` and left out of the share
  (decision #65). A column the model was trained with but that is empty in the current window
  cannot be tested; it counts as drifted and is listed under ``empty_columns``, because a
  missing input is the worst kind of drift.
* ``drift_share`` = drifted / used columns; ``retrain_suggested`` if it reaches
  ``monitoring.drift_share_threshold`` (read by the retrain decision, Step 8.3).

The HTML report and a JSON summary go to a static site folder that the monitor workflow
publishes on GitHub Pages: ``drift/latest.html|json``, a dated copy per day (the last
``ARCHIVE_DAYS`` are kept) and ``drift/index.html``.
"""

from __future__ import annotations

import html
import json
import logging
from dataclasses import dataclass
from datetime import UTC, date, datetime, timedelta
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sqlalchemy import Engine, text

from gridsense.config import settings

log = logging.getLogger(__name__)

NOT_FEATURES = {"ts_utc", "delivery_date", "as_of_utc"}
CURRENT_DAYS = 7
ARCHIVE_DAYS = 30
DRIFT_DIR = "drift"


def _pandas3_shim() -> None:
    """Evidently 0.7.23 imports a helper that pandas 3 removed (decision #64).

    It is only used by Evidently's legacy data-integrity *tests*, which GridSense does not run;
    the drift metrics never call it. The shim restores the name so the import succeeds.
    """
    import pandas.core.dtypes.common as common

    if not hasattr(common, "infer_dtype_from_object"):
        common.infer_dtype_from_object = lambda dtype: np.dtype(dtype).type  # type: ignore[attr-defined]


@dataclass
class DriftResult:
    """Outcome of one drift check."""

    summary: dict[str, Any]
    html: str | None  # Evidently HTML report (None if nothing could be tested)


def feature_columns(frame: pd.DataFrame) -> list[str]:
    """Numeric feature columns (ids and timestamps excluded)."""
    return [c for c in frame.columns
            if c not in NOT_FEATURES and pd.api.types.is_numeric_dtype(frame[c])]  # fmt: skip


def compute_drift(
    reference: pd.DataFrame,
    current: pd.DataFrame,
    threshold: float | None = None,
    columns: list[str] | None = None,
) -> DriftResult:
    """Evidently data drift of ``current`` against ``reference``."""
    threshold = settings.monitoring.drift_share_threshold if threshold is None else threshold
    candidates = columns or feature_columns(reference)
    unused = [c for c in candidates if reference[c].isna().all()]
    columns = [c for c in candidates if c not in unused]
    empty = [c for c in columns if current[c].isna().all()]
    usable = [c for c in columns if c not in empty]
    scores: dict[str, dict[str, Any]] = {}
    drifted_usable = 0
    report_html: str | None = None
    if usable:
        _pandas3_shim()
        from evidently import Report
        from evidently.presets import DataDriftPreset

        snapshot = Report([DataDriftPreset()]).run(current[usable], reference[usable])
        for metric in snapshot.dict()["metrics"]:
            cfg = metric.get("config", {})
            if cfg.get("type", "").endswith("DriftedColumnsCount"):
                drifted_usable = int(metric["value"]["count"])
            elif cfg.get("type", "").endswith("ValueDrift"):
                method, limit, value = cfg.get("method", ""), cfg.get("threshold"), metric["value"]
                is_p_value = "p_value" in method.lower() or "test" in method.lower()
                drift = value < limit if is_p_value else value >= limit
                scores[cfg["column"]] = {"method": method, "score": _num(value),
                                         "threshold": limit, "drifted": bool(drift)}  # fmt: skip
        report_html = snapshot.get_html_str(as_iframe=False)
    drifted = sorted([c for c, s in scores.items() if s["drifted"]] + empty)
    n_drifted = drifted_usable + len(empty)
    share = n_drifted / len(columns) if columns else 0.0
    summary = {
        "n_columns": len(columns),
        "n_drifted": n_drifted,
        "drift_share": round(share, 3),
        "threshold": threshold,
        "retrain_suggested": share >= threshold,
        "drifted_columns": drifted,
        "empty_columns": empty,
        "unused_columns": unused,
        "columns": scores,
        "reference_rows": len(reference),
        "current_rows": len(current),
    }
    return DriftResult(summary, report_html)


def _num(value: Any) -> float | None:
    try:
        out = float(value)
    except (TypeError, ValueError):
        return None
    return None if np.isnan(out) else round(out, 4)


# ------------------------------------------------------------------------- data windows


def champion_train_window(target: str = "price") -> tuple[date, date] | None:
    """First and last training day of the champion (MLflow run params)."""
    import mlflow

    from gridsense.models.forecast import registered_name
    from gridsense.models.registry import CHAMPION, setup_mlflow

    setup_mlflow("gridsense-forecasts")
    client = mlflow.MlflowClient()
    mv = client.get_model_version_by_alias(registered_name(target), CHAMPION)
    params = client.get_run(str(mv.run_id)).data.params
    first, last = params.get("final_train_first_day"), params.get("final_train_last_day")
    if not first or not last:
        return None
    return date.fromisoformat(first), date.fromisoformat(last)


def forecast_days(engine: Engine, until: date, days: int = CURRENT_DAYS) -> list[date]:
    """The last ``days`` local delivery days (<= ``until``) that have a stored forecast."""
    with engine.connect() as conn:
        rows = conn.execute(
            text(
                "SELECT DISTINCT (ts_utc AT TIME ZONE :tz)::date AS day FROM predictions "
                "WHERE ts_utc >= :lo ORDER BY day DESC"
            ),
            {"tz": settings.market.timezone,
             "lo": datetime.combine(until - timedelta(days=60), datetime.min.time(), UTC)},
        ).all()  # fmt: skip
    found = [r[0] for r in rows if r[0] <= until]
    return sorted(found[:days])


def current_features(engine: Engine, days: list[date]) -> pd.DataFrame:
    """Features of ``days`` as of each day's forecast cutoff (what the model saw)."""
    from gridsense.features.build import build_features
    from gridsense.timeutils import forecast_cutoff

    frames = [build_features(d, forecast_cutoff(d), engine) for d in days]
    return pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()


def reference_features(engine: Engine, window: tuple[date, date]) -> pd.DataFrame:
    """Feature table of the training window."""
    from gridsense.features.build import build_feature_table

    return build_feature_table(engine, window[0], window[1])


# ----------------------------------------------------------------------------- the site


def report_urls(day: date, base_url: str | None = None) -> dict[str, str]:
    base = (base_url if base_url is not None else settings.monitoring.reports_base_url).rstrip("/")
    return {"report_url": f"{base}/{DRIFT_DIR}/{day.isoformat()}.html",
            "latest_url": f"{base}/{DRIFT_DIR}/latest.html"}  # fmt: skip


def write_site(site: Path, day: date, result: DriftResult, keep: int = ARCHIVE_DAYS) -> list[Path]:
    """Write latest + dated report and summary, prune the archive, rebuild the index."""
    folder = site / DRIFT_DIR
    folder.mkdir(parents=True, exist_ok=True)
    payload = json.dumps(result.summary, indent=2, default=str)
    body = result.html or _no_report_html(result.summary)
    written = []
    for name in (day.isoformat(), "latest"):
        (folder / f"{name}.html").write_text(body, encoding="utf-8")
        (folder / f"{name}.json").write_text(payload, encoding="utf-8")
        written += [folder / f"{name}.html", folder / f"{name}.json"]
    dated = sorted(p.stem for p in folder.glob("????-??-??.json"))
    for old in dated[:-keep] if len(dated) > keep else []:
        for ext in (".html", ".json"):
            (folder / f"{old}{ext}").unlink(missing_ok=True)
    (site / ".nojekyll").touch()
    _write_index(site, folder)
    return written


def _no_report_html(summary: dict[str, Any]) -> str:
    cols = ", ".join(summary.get("empty_columns", []) + summary.get("unused_columns", []))
    return (f"<html><body><h1>GridSense drift</h1><p>No column could be tested; empty "
            f"columns: {html.escape(cols)}</p></body></html>")  # fmt: skip


def _write_index(site: Path, folder: Path) -> None:
    rows = []
    for summary_file in sorted(folder.glob("????-??-??.json"), reverse=True):
        s = json.loads(summary_file.read_text(encoding="utf-8"))
        flag = "retrain suggested" if s.get("retrain_suggested") else "ok"
        day, share = summary_file.stem, s.get("drift_share", 0)
        rows.append(f"<tr><td><a href='{DRIFT_DIR}/{day}.html'>{day}</a></td>"
                    f"<td>{share:.0%}</td><td>{s.get('n_drifted')}/{s.get('n_columns')}</td>"
                    f"<td>{flag}</td></tr>")  # fmt: skip
    page = (
        "<!doctype html><html><head><meta charset='utf-8'><title>GridSense drift reports</title>"
        "<style>body{font-family:sans-serif;margin:2rem}td,th{padding:.3rem 1rem;"
        "text-align:left}</style></head><body><h1>GridSense data drift reports</h1>"
        f"<p><a href='{DRIFT_DIR}/latest.html'>Latest report</a> · "
        f"<a href='{DRIFT_DIR}/latest.json'>latest summary (JSON)</a> · "
        "<a href='daily_summary.csv'>daily performance summary (CSV)</a> · "
        "<a href='usage.csv'>monthly free-tier usage (CSV)</a></p>"
        "<table><tr><th>Day</th><th>Drift share</th><th>Drifted columns</th><th>Status</th></tr>"
        + "".join(rows)
        + "</table><p>Reference: the champion's training window. Current: the last 7 "
        "forecast days. Data: energy-charts.info, SMARD.de, Open-Meteo.</p></body></html>"
    )
    (site / "index.html").write_text(page, encoding="utf-8")


def run_drift(engine: Engine, today: date, site: Path) -> dict[str, Any]:
    """Full drift check for ``today``: build data, compute, write the site; returns the summary."""
    window = champion_train_window("price")
    if window is None:
        raise RuntimeError("champion training window unknown (MLflow params missing)")
    days = forecast_days(engine, today + timedelta(days=1))
    if not days:
        raise RuntimeError("no stored forecasts: nothing to compare")
    reference = reference_features(engine, window)
    current = current_features(engine, days)
    result = compute_drift(reference, current)
    result.summary.update({
        "day": today.isoformat(),
        "reference_window": [window[0].isoformat(), window[1].isoformat()],
        "current_days": [d.isoformat() for d in days],
        **report_urls(today),
    })  # fmt: skip
    write_site(site, today, result)
    log.info("drift %s: share %.2f (%d/%d), empty %s, unused %s", today,
             result.summary["drift_share"], result.summary["n_drifted"],
             result.summary["n_columns"], result.summary["empty_columns"],
             result.summary["unused_columns"])  # fmt: skip
    return result.summary
