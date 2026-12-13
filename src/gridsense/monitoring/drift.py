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

import csv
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
from gridsense.timeutils import local_tz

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


def reference_window(train: tuple[date, date], days: int | None = None) -> tuple[date, date]:
    """The last ``days`` days of the training window (``monitoring.drift_reference_days``).

    Reading the whole multi-year window from Neon on every run used most of the free monthly
    network transfer, and mixed all seasons into the reference (#80).
    """
    days = days if days is not None else settings.monitoring.drift_reference_days
    first, last = train
    return max(first, last - timedelta(days=days - 1)), last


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


REPO_URL = "https://github.com/Ramrachai-Marma/Gridsense"
DASHBOARD_URL = "https://gridsense-forecast.streamlit.app"
TARGET_LABELS = {"price": ("Day-ahead price", "EUR/MWh"), "ren_share": ("Renewable share", "pp")}
PERF_STYLE = {"ok": "ok", "degraded": "warn", "alert": "bad"}

PAGE_CSS = """
:root{--bg:#f6f7f9;--card:#fff;--text:#1d2330;--muted:#5d6676;--line:#e3e6eb;--accent:#1f6feb;
--ok:#1a7f37;--ok-bg:#dafbe1;--warn:#9a6700;--warn-bg:#fff8c5;--bad:#cf222e;--bad-bg:#ffebe9}
@media (prefers-color-scheme:dark){:root{--bg:#0d1117;--card:#161b22;--text:#e6edf3;
--muted:#9198a1;--line:#30363d;--accent:#4493f8;--ok:#3fb950;--ok-bg:#12261e;--warn:#d29922;
--warn-bg:#272115;--bad:#f85149;--bad-bg:#2d1517}}
*{box-sizing:border-box}
body{margin:0;background:var(--bg);color:var(--text);line-height:1.5;
font:15px/1.5 system-ui,-apple-system,"Segoe UI",Roboto,sans-serif}
.wrap{max-width:1040px;margin:0 auto;padding:32px 20px 48px}
header{display:flex;flex-wrap:wrap;gap:16px;justify-content:space-between;align-items:flex-end;
margin-bottom:24px}
h1{font-size:26px;margin:0}
h2{font-size:17px;margin:32px 0 12px}
.sub{color:var(--muted);margin:4px 0 0}
a{color:var(--accent);text-decoration:none}
a:hover{text-decoration:underline}
.nav a{display:inline-block;margin-left:8px;padding:6px 12px;border:1px solid var(--line);
border-radius:8px;background:var(--card);font-weight:500}
.grid{display:grid;grid-template-columns:repeat(auto-fit,minmax(220px,1fr));gap:12px}
.card{background:var(--card);border:1px solid var(--line);border-radius:12px;padding:16px}
.label{color:var(--muted);font-size:13px}
.value{font-size:26px;font-weight:650;margin:4px 0}
.note{color:var(--muted);font-size:13px}
.pill{display:inline-block;padding:2px 10px;border-radius:999px;font-size:12px;font-weight:600}
.ok{color:var(--ok);background:var(--ok-bg)}
.warn{color:var(--warn);background:var(--warn-bg)}
.bad{color:var(--bad);background:var(--bad-bg)}
.buttons a{display:inline-block;margin:0 8px 8px 0;padding:8px 14px;border-radius:8px;
border:1px solid var(--line);background:var(--card);font-weight:500}
.buttons a.primary{background:var(--accent);border-color:var(--accent);color:#fff}
table{width:100%;border-collapse:collapse;background:var(--card);border:1px solid var(--line);
border-radius:12px;overflow:hidden}
th,td{padding:10px 14px;text-align:left;border-bottom:1px solid var(--line)}
th{font-size:13px;color:var(--muted);font-weight:600}
tr:last-child td{border-bottom:0}
tbody tr:hover{background:var(--bg)}
footer{margin-top:32px;color:var(--muted);font-size:13px}
.banner{display:flex;gap:12px;align-items:center;padding:12px 16px;border-radius:12px;
margin:0 0 16px;border:1px solid var(--line);background:var(--card)}
.banner .dot{width:10px;height:10px;border-radius:50%;flex:none}
.banner.is-ok .dot{background:var(--ok)}.banner.is-warn .dot{background:var(--warn)}
.banner.is-bad .dot{background:var(--bad)}
.banner b{font-weight:650}.banner.is-ok b{color:var(--ok)}
.banner.is-warn b{color:var(--warn)}.banner.is-bad b{color:var(--bad)}
.updated{color:var(--muted);font-size:13px;margin:6px 0 0}
abbr{text-decoration:underline dotted;cursor:help}
"""
STATUS_RANK = {"ok": 0, "warn": 1, "bad": 2}


def _pill(text: str, style: str) -> str:
    return f"<span class='pill {style}'>{html.escape(text)}</span>"


def _drift_pill(s: dict[str, Any]) -> str:
    return _pill("retrain suggested", "warn") if s.get("retrain_suggested") else _pill("ok", "ok")


def _latest_performance(site: Path) -> dict[str, dict[str, str]]:
    """Latest row per target of ``daily_summary.csv`` (empty if the file is missing)."""
    path = site / "daily_summary.csv"
    if not path.exists():
        return {}
    latest: dict[str, dict[str, str]] = {}
    with path.open(encoding="utf-8", newline="") as f:
        for row in csv.DictReader(f):
            target = row.get("target", "")
            if target and row.get("date", "") >= latest.get(target, {}).get("date", ""):
                latest[target] = row
    return latest


def _fmt(value: str | None, digits: int = 1) -> str:
    """'143.724' -> '143.7'; anything unparsable -> '–'."""
    try:
        return f"{float(value or ''):.{digits}f}"
    except ValueError:
        return "–"


def _performance_cards(site: Path) -> str:
    cards = []
    for target, row in _latest_performance(site).items():
        name, unit = TARGET_LABELS.get(target, (target, ""))
        status = row.get("status") or "no data"
        cards.append(
            f"<div class='card'><div class='label'>{html.escape(name)} · 7-day MAE</div>"
            f"<div class='value'>{_fmt(row.get('mae_7d'))} "
            f"<span class='note'>{unit}</span></div>"
            f"<div class='note'>{_fmt(row.get('ratio'))}× the backtest MAE "
            f"({_fmt(row.get('backtest_mae'))}) · as of {html.escape(row.get('date', ''))}</div>"
            f"<div style='margin-top:8px'>{_pill(status, PERF_STYLE.get(status, 'warn'))}</div>"
            "</div>"
        )
    return "".join(cards)


def _banner(latest_drift: dict[str, Any] | None, performance: dict[str, dict[str, str]]) -> str:
    """One-line overall status: the worst of the drift check and every target's performance."""
    issues: list[tuple[str, str]] = []
    for target, row in performance.items():
        status = row.get("status") or ""
        if status in ("degraded", "alert"):
            name = TARGET_LABELS.get(target, (target, ""))[0].lower()
            issues.append((PERF_STYLE[status], f"{name} forecast error {status}"))
    if latest_drift and latest_drift.get("retrain_suggested"):
        issues.append(("warn", f"data drift {latest_drift.get('drift_share', 0):.0%}"))
    if not issues:
        return ("<div class='banner is-ok'><span class='dot'></span>"
                "<span><b>All systems normal.</b> "
                "Forecast error and input data are within their limits.</span></div>")  # fmt: skip
    level = max((s for s, _ in issues), key=STATUS_RANK.__getitem__)
    title = "Action in progress" if level == "bad" else "Attention"
    text = "; ".join(html.escape(i) for _, i in issues)
    return (f"<div class='banner is-{level}'><span class='dot'></span>"
            f"<span><b>{title}:</b> {text}. "
            "Retraining starts automatically (at most once every 7 days); a new model goes live "
            "only if it beats the current one.</span></div>")  # fmt: skip


def _empty_inputs(s: dict[str, Any]) -> str:
    """Count of inputs without live values, with their names as a tooltip."""
    empty = s.get("empty_columns") or []
    if not empty:
        return "0"
    return f"<abbr title='{html.escape(', '.join(empty))}'>{len(empty)}</abbr>"


def _write_index(site: Path, folder: Path, now: datetime | None = None) -> None:
    summaries = []
    for summary_file in sorted(folder.glob("????-??-??.json"), reverse=True):
        s = json.loads(summary_file.read_text(encoding="utf-8"))
        summaries.append((summary_file.stem, s))
    rows = []
    for day, s in summaries:
        rows.append(f"<tr><td><a href='{DRIFT_DIR}/{day}.html'>{day}</a></td>"
                    f"<td>{s.get('drift_share', 0):.0%}</td>"
                    f"<td>{s.get('n_drifted')} / {s.get('n_columns')}</td>"
                    f"<td>{_empty_inputs(s)}</td>"
                    f"<td>{_drift_pill(s)}</td></tr>")  # fmt: skip
    cards = ""
    if summaries:
        day, s = summaries[0]
        threshold = s.get("threshold")
        limit = f"retraining suggested at ≥ {threshold:.0%}" if threshold is not None else ""
        cards = (
            f"<div class='card'><div class='label'>Data drift · latest check</div>"
            f"<div class='value'>{s.get('drift_share', 0):.0%}</div>"
            f"<div class='note'>{html.escape(limit)}</div>"
            f"<div style='margin-top:8px'>{_drift_pill(s)}</div></div>"
            f"<div class='card'><div class='label'>Drifted features</div>"
            f"<div class='value'>{s.get('n_drifted')} / {s.get('n_columns')}</div>"
            f"<div class='note'>checked {day} · {_empty_inputs(s)} "
            "input(s) with no live values</div></div>"
        )
    cards += _performance_cards(site)
    banner = _banner(summaries[0][1] if summaries else None, _latest_performance(site))
    updated = (now or datetime.now(UTC)).astimezone(local_tz())
    page = (
        "<!doctype html><html lang='en'><head><meta charset='utf-8'>"
        "<meta name='viewport' content='width=device-width,initial-scale=1'>"
        "<title>GridSense · Model monitoring</title>"
        "<meta name='description' content='Live data drift and forecast performance of the "
        "GridSense day-ahead electricity price model.'>"
        f"<style>{PAGE_CSS}</style></head><body><div class='wrap'>"
        "<header><div><h1>GridSense · Model monitoring</h1>"
        "<p class='sub'>Live data drift and forecast performance of the German day-ahead "
        "price and renewable-share models. Updated every evening by GitHub Actions.</p>"
        f"<p class='updated'>Last updated {updated:%a %d %b %Y, %H:%M} (Berlin time)</p></div>"
        f"<nav class='nav'><a href='{DASHBOARD_URL}'>Dashboard</a>"
        f"<a href='{REPO_URL}'>GitHub</a></nav></header>"
        f"{banner}<section class='grid'>{cards}</section>"
        "<h2>Reports and data</h2><div class='buttons'>"
        f"<a class='primary' href='{DRIFT_DIR}/latest.html'>Open latest drift report</a>"
        "<a href='daily_summary.csv'>Daily performance (CSV)</a>"
        "<a href='usage.csv'>Monthly free-tier usage (CSV)</a>"
        f"<a href='{DRIFT_DIR}/latest.json'>Latest drift summary (JSON)</a></div>"
        "<h2>Drift history</h2><table><thead><tr><th>Day</th><th>Drift share</th>"
        "<th>Drifted features</th><th>Empty live inputs</th><th>Status</th></tr></thead>"
        "<tbody>" + "".join(rows) + "</tbody></table>"
        "<footer><p>Drift: Evidently DataDriftPreset. Reference = the champion's training "
        "window; current = the features of the last 7 forecast days as of each day's cutoff. "
        "Performance: rolling 7-day MAE vs. the champion's walk-forward backtest MAE "
        "(degraded above 1.3×, alert after 3 days).</p>"
        "<p>Data: Bundesnetzagentur | SMARD.de (CC BY 4.0) · energy-charts.info (Fraunhofer "
        "ISE) · Weather data by Open-Meteo.com (CC BY 4.0). Forecasts are estimates, not "
        "trading advice.</p></footer></div></body></html>"
    )
    (site / "index.html").write_text(page, encoding="utf-8")


def run_drift(engine: Engine, today: date, site: Path) -> dict[str, Any]:
    """Full drift check for ``today``: build data, compute, write the site; returns the summary."""
    train_window = champion_train_window("price")
    if train_window is None:
        raise RuntimeError("champion training window unknown (MLflow params missing)")
    window = reference_window(train_window)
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
