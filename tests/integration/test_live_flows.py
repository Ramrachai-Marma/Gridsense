"""Scheduled jobs against PostgreSQL: guards, idempotency, waiting/failed paths (Step 7.2).

The flows are called through ``.fn`` (the plain function behind the Prefect decorator), with a
fake clock, a fake Energy-Charts client and a constant champion; no network, no MLflow.
"""

from __future__ import annotations

from collections.abc import Iterator
from datetime import UTC, date, datetime, timedelta
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pytest
from sqlalchemy import Engine, text

from flows.evaluate import evaluate_daily
from flows.forecast import forecast_daily_flow, forecast_stored
from flows.ingest import ingest_forecasts
from flows.monitor import monitor, rolling_mae
from flows.prices import ingest_prices
from flows.retrain import retrain
from flows.schedule import RunContext
from gridsense.db import pipeline_run
from gridsense.models.baselines import day_index
from gridsense.models.forecast import Champion, write_predictions
from gridsense.timeutils import forecast_cutoff, local_tz

TODAY = date(2026, 12, 1)  # Tuesday, winter (UTC+1)
TOMORROW = TODAY + timedelta(days=1)
TABLES = (
    "predictions, prices, renewable_share, generation_actual, evaluation_daily, "
    "pipeline_runs, generation_forecast, weather_forecast"
)


def at(hh: int, mm: int = 0, day: date = TODAY, **kw: Any) -> RunContext:
    local = datetime(day.year, day.month, day.day, hh, mm, tzinfo=local_tz())
    return RunContext(now=local.astimezone(UTC), **kw)


@pytest.fixture
def engine(migrated_engine: Engine) -> Iterator[Engine]:
    with migrated_engine.begin() as conn:
        conn.execute(text(f"TRUNCATE {TABLES}"))
    yield migrated_engine
    with migrated_engine.begin() as conn:
        conn.execute(text(f"TRUNCATE {TABLES}"))


def runs(engine: Engine, flow: str) -> list[tuple[str, str]]:
    with engine.connect() as conn:
        rows = conn.execute(
            text("SELECT status, coalesce(details->>'reason', '') FROM pipeline_runs "
                 "WHERE flow_name = :f ORDER BY id"), {"f": flow},
        ).all()  # fmt: skip
    return [(r[0], r[1]) for r in rows]


def count(engine: Engine, sql: str) -> int:
    with engine.connect() as conn:
        return int(conn.execute(text(sql)).scalar() or 0)


def days_index(first: date, last: date) -> pd.DatetimeIndex:
    """UTC slots of the local days ``first``..``last``."""
    days = [first + timedelta(days=i) for i in range((last - first).days + 1)]
    return pd.DatetimeIndex(np.concatenate([day_index(d) for d in days]))


# ------------------------------------------------------------------------------ pipeline_run


def test_pipeline_run_statuses(engine: Engine) -> None:
    for status in ("skipped", "waiting"):
        with pipeline_run(engine, "x") as details:
            details["status"] = status
    with (
        pytest.raises(ValueError, match="unknown pipeline status"),
        pipeline_run(engine, "x") as details,
    ):
        details["status"] = "bogus"
    assert [s for s, _ in runs(engine, "x")] == ["skipped", "waiting", "failed"]


# ------------------------------------------------------------------------------ forecasts


def store_tomorrow(engine: Engine, issued: datetime, load: bool, weather: bool = True) -> int:
    """Rows a snapshot fetched at ``issued`` stores for TOMORROW (load and/or weather)."""
    slots = list(day_index(TOMORROW).to_pydatetime())
    with engine.begin() as conn:
        if load:
            conn.execute(text(
                "INSERT INTO generation_forecast (issue_time_utc, ts_utc, production_type, mw, "
                "source) VALUES (:i, :t, 'load', 50000, 'test')"),
                [{"i": issued, "t": t} for t in slots])  # fmt: skip
        if weather:
            conn.execute(text(
                "INSERT INTO weather_forecast (issue_time_utc, ts_utc, location, variable, value) "
                "VALUES (:i, :t, 'berlin', 'temperature_2m', 5)"),
                [{"i": issued, "t": t} for t in slots])  # fmt: skip
    return len(slots)


def fake_snapshots(load_published: bool) -> Any:
    """Snapshot steps without network: weather always, tomorrow's load only once published."""

    def steps(engine: Engine, day: date) -> dict[str, Any]:
        now = datetime.now(UTC)
        return {
            "weather": lambda: store_tomorrow(engine, now, load=False),
            "provider": lambda: store_tomorrow(engine, now, load_published, weather=False),
        }

    return steps


def test_ingest_forecasts_guard(engine: Engine) -> None:
    out = ingest_forecasts.fn(at(19), engine, fake_snapshots(True))
    assert out["status"] == "skipped" and "07:00-10:30" in out["reason"]
    out = ingest_forecasts.fn(at(8, 15), engine, fake_snapshots(True))
    assert out.get("status") is None and out["complete"] is True
    out = ingest_forecasts.fn(at(9, 15), engine, fake_snapshots(True))
    assert out["status"] == "skipped" and "already stored" in out["reason"]


def test_ingest_forecasts_refetches_until_tomorrow_is_complete(engine: Engine) -> None:
    """07:15: tomorrow's load is not published yet -> the 08:15 run fetches again."""
    early = ingest_forecasts.fn(at(7, 15), engine, fake_snapshots(load_published=False))
    n = len(day_index(TOMORROW))
    assert early.get("status") is None  # the snapshot itself succeeded
    assert early["complete"] is False and early["tomorrow_load_slots"] == 0
    assert early["tomorrow_weather_slots"] == n == early["expected_slots"]

    later = ingest_forecasts.fn(at(8, 15), engine, fake_snapshots(load_published=True))
    assert later.get("status") is None and "tomorrow incomplete: load 0" in later["refetch"]
    assert later["complete"] is True and later["tomorrow_load_slots"] == n

    last = ingest_forecasts.fn(at(9, 15), engine, fake_snapshots(load_published=True))
    assert last["status"] == "skipped" and "already stored" in last["reason"]


def test_snapshot_from_yesterday_does_not_count(engine: Engine) -> None:
    """Only forecasts fetched today count; an old issue for tomorrow is not a fresh snapshot."""
    yesterday = datetime(2026, 11, 30, 8, tzinfo=UTC)
    store_tomorrow(engine, yesterday, load=True)
    with pipeline_run(engine, "ingest_forecasts") as details:
        details["today"] = TODAY.isoformat()
    out = ingest_forecasts.fn(at(9, 15), engine, fake_snapshots(True))
    assert "refetch" in out and out["complete"] is True


class Constant:
    def predict(self, features: pd.DataFrame) -> pd.DataFrame:
        n = len(features)
        return pd.DataFrame({"p10": np.full(n, 70.0), "p50": np.full(n, 80.0),
                             "p90": np.full(n, 90.0)})  # fmt: skip


def loader(target: str) -> Champion:
    return Champion(Constant(), f"gridsense-{target}:1")


def no_refresh(engine: Engine, day: date) -> int:
    return 0


def with_price_lags(engine: Engine) -> None:
    """Prices of the 7 lag days of TOMORROW (TODAY-6 .. TODAY), as public at the cutoff."""
    seed_prices(engine, TOMORROW - timedelta(days=7), TODAY, 100.0)


def test_forecast_daily_runs_once_with_as_of_cutoff(engine: Engine) -> None:
    with_price_lags(engine)
    assert forecast_daily_flow.fn(at(9, 20), engine, loader, no_refresh)["status"] == "skipped"
    early = forecast_daily_flow.fn(at(9, 20, manual=True), engine, loader, no_refresh)
    assert early["status"] == "skipped" and "before the forecast cutoff" in early["reason"]

    late = forecast_daily_flow.fn(at(14, 20), engine, loader, no_refresh)  # GitHub 4 h late
    assert late.get("status") is None and late["as_of"] == forecast_cutoff(TOMORROW).isoformat()
    with engine.connect() as conn:
        issues = conn.execute(text("SELECT DISTINCT issue_time_utc FROM predictions")).all()
    assert issues == [(forecast_cutoff(TOMORROW),)]  # stored as issued at the cutoff
    assert forecast_stored(engine, TOMORROW)
    n = count(engine, "SELECT count(*) FROM predictions")
    assert n == 2 * len(day_index(TOMORROW))

    again = forecast_daily_flow.fn(at(15, 20), engine, loader, no_refresh)
    assert again["status"] == "skipped" and "already stored" in again["reason"]
    forecast_daily_flow.fn(at(16, manual=True, force=True), engine, loader, no_refresh)  # redo
    assert count(engine, "SELECT count(*) FROM predictions") == n  # no duplicates
    assert [s for s, _ in runs(engine, "forecast_daily")] == [
        "skipped", "skipped", "success", "skipped", "success"]  # fmt: skip


def test_forecast_daily_fails_without_champion(engine: Engine) -> None:
    with_price_lags(engine)
    with pytest.raises(RuntimeError, match="no forecast stored"):
        forecast_daily_flow.fn(at(11), engine, lambda target: None, no_refresh)
    assert runs(engine, "forecast_daily")[-1][0] == "failed"


def test_forecast_daily_refuses_empty_price_lags(engine: Engine) -> None:
    """Dec 2026: yesterday's prices were missing and the model guessed 48 instead of 491."""
    seed_prices(engine, TOMORROW - timedelta(days=7), TODAY - timedelta(days=1), 100.0)
    with pytest.raises(RuntimeError, match=f"price inputs incomplete .*{TODAY}"):
        forecast_daily_flow.fn(at(11), engine, loader, no_refresh)  # today's prices missing
    assert runs(engine, "forecast_daily")[-1][0] == "failed"
    assert count(engine, "SELECT count(*) FROM predictions") == 0  # nothing half-baked stored


def test_forecast_daily_fetches_missing_prices_itself(engine: Engine) -> None:
    calls: list[date] = []

    def refresher(eng: Engine, day: date) -> int:
        calls.append(day)
        with_price_lags(eng)  # what Energy-Charts returns: all published before the cutoff
        return 7 * 96

    out = forecast_daily_flow.fn(at(11), engine, loader, refresher)
    assert calls == [TOMORROW] and out["price_rows_refreshed"] == 7 * 96
    assert forecast_stored(engine, TOMORROW)


def test_forecast_daily_survives_a_failed_refresh(engine: Engine) -> None:
    with_price_lags(engine)

    def down(eng: Engine, day: date) -> int:
        raise ConnectionError("energy-charts down")

    out = forecast_daily_flow.fn(at(11), engine, loader, down)
    assert "ConnectionError" in out["price_refresh_error"] and forecast_stored(engine, TOMORROW)


def store_weather(engine: Engine, day: date, issued: datetime, variable: str, value: float) -> None:
    with engine.begin() as conn:
        conn.execute(text(
            "INSERT INTO weather_forecast (issue_time_utc, ts_utc, location, variable, value) "
            "VALUES (:i, :t, 'berlin', :v, :x)"),
            [{"i": issued, "t": t, "v": variable, "x": value}
             for t in day_index(day).to_pydatetime()])  # fmt: skip


def test_prune_keeps_exactly_what_the_features_read(engine: Engine) -> None:
    """Decision #70: earlier, later and unused weather rows go; the features stay the same."""
    from gridsense.features.build import build_features
    from gridsense.ingestion.prune import prune_weather

    after_tomorrow = TOMORROW + timedelta(days=1)
    for hh, value in ((7, 1.0), (8, 2.0), (9, 3.0), (11, 9.0)):  # 11:00 is after the cutoff
        store_weather(engine, TOMORROW, at(hh, 15).now, "temperature_2m", value)
    store_weather(engine, TOMORROW, at(9, 15).now, "wind_speed_10m", 4.0)  # not a feature
    store_weather(engine, after_tomorrow, at(9, 15).now, "temperature_2m", 5.0)  # cutoff ahead
    n = len(day_index(TOMORROW))

    before = build_features(TOMORROW, forecast_cutoff(TOMORROW), engine)
    assert (before["temp_fc"] == 3.0).all()  # the 09:15 issue: latest at the 10:30 cutoff

    assert prune_weather(engine, at(10, 40).now) == 4 * n  # 07:15, 08:15, 11:15, wind_10m
    after = build_features(TOMORROW, forecast_cutoff(TOMORROW), engine)
    pd.testing.assert_frame_equal(before, after)
    assert count(engine, "SELECT count(*) FROM weather_forecast") == 2 * n  # + day after
    assert prune_weather(engine, at(10, 40).now) == 0  # idempotent


def test_forecast_daily_prunes_and_survives_a_failed_prune(engine: Engine) -> None:
    with_price_lags(engine)
    out = forecast_daily_flow.fn(at(11), engine, loader, no_refresh, lambda e, now: 7)
    assert out["pruned_weather_rows"] == 7

    def broken(eng: Engine, now: datetime) -> int:
        raise RuntimeError("disk")

    out = forecast_daily_flow.fn(at(12, manual=True, force=True), engine, loader, no_refresh,
                                 broken)  # fmt: skip
    assert "RuntimeError" in out["prune_error"] and forecast_stored(engine, TOMORROW)


def test_older_lag_day_may_miss_a_few_slots(engine: Engine) -> None:
    from flows.forecast import missing_price_inputs

    with_price_lags(engine)
    old = day_index(TOMORROW - timedelta(days=7))
    with engine.begin() as conn:  # 5 of 96 slots missing on the oldest lag day: ok
        conn.execute(text("DELETE FROM prices WHERE ts_utc = ANY(:ts)"),
                     {"ts": [t.to_pydatetime() for t in old[:5]]})  # fmt: skip
    assert missing_price_inputs(engine, TOMORROW) == []
    with engine.begin() as conn:  # one slot missing yesterday: not ok
        conn.execute(
            text("DELETE FROM prices WHERE ts_utc = :ts"),
            {"ts": day_index(TODAY - timedelta(days=1))[0].to_pydatetime()},
        )
    assert missing_price_inputs(engine, TOMORROW) == [f"{TODAY - timedelta(days=1)} (95/96)"]


# ---------------------------------------------------------------------------------- prices


class FakeEnergyCharts:
    """Serves prices up to ``published`` (inclusive) and wind/solar actuals."""

    def __init__(self, published: date) -> None:
        self.published = published

    def fetch_price(self, start: date, end: date, refresh: bool = False) -> pd.DataFrame:
        days = [
            start + timedelta(days=i) for i in range((min(end, self.published) - start).days + 1)
        ]
        idx = pd.DatetimeIndex(np.concatenate([day_index(d) for d in days])) if days else \
            pd.DatetimeIndex([], tz="UTC")  # fmt: skip
        return pd.DataFrame({"ts_utc": idx, "bzn": "DE-LU", "price_eur_mwh": 100.0,
                             "resolution_min": 15, "source": "test"})  # fmt: skip

    def fetch_public_power(self, start: date, end: date, refresh: bool = False) -> Any:
        idx = days_index(start, end)
        gen = pd.concat([pd.DataFrame({"ts_utc": idx, "production_type": t, "mw": 1000.0,
                                       "source": "test"})
                         for t in ("wind_onshore", "wind_offshore", "solar")])  # fmt: skip
        share = pd.DataFrame({"ts_utc": idx, "kind": "actual",
                              "issue_time_utc": pd.Series(pd.NaT, index=range(len(idx)),
                                                          dtype="datetime64[us, UTC]"),
                              "share_pct": 55.0})  # fmt: skip
        return gen.reset_index(drop=True), share


def test_ingest_prices_waits_then_fails_after_give_up(engine: Engine) -> None:
    client = FakeEnergyCharts(published=TODAY)  # tomorrow's auction not out yet
    assert ingest_prices.fn(at(12), engine, client)["status"] == "skipped"  # before 13:00
    waiting = ingest_prices.fn(at(13, 40), engine, client)
    assert waiting["status"] == "waiting" and "not published yet (0/96)" in waiting["reason"]
    with pytest.raises(RuntimeError, match="after the last attempt"):
        ingest_prices.fn(at(16, 10), engine, client)
    assert [s for s, _ in runs(engine, "ingest_prices")] == ["skipped", "waiting", "failed"]


def test_ingest_prices_stores_once_published(engine: Engine) -> None:
    client = FakeEnergyCharts(published=TOMORROW)
    out = ingest_prices.fn(at(13, 40), engine, client)
    assert out.get("status") is None and out["price_rows"] == 2 * 96
    types = count(engine, "SELECT count(DISTINCT production_type) FROM generation_actual")
    assert types == 2  # only the configured wind types are kept (solar dropped)
    assert count(engine, "SELECT count(*) FROM renewable_share WHERE kind = 'actual'") == 3 * 96
    again = ingest_prices.fn(at(14, 10), engine, client)
    assert again["status"] == "skipped" and "already complete" in again["reason"]


# ------------------------------------------------------------------------------ evaluation


def seed_prices(engine: Engine, first: date, last: date, value: float) -> None:
    idx = days_index(first, last)
    with engine.begin() as conn:
        conn.execute(
            text("INSERT INTO prices (ts_utc, bzn, price_eur_mwh, resolution_min, source, "
                 "ingested_at) VALUES (:ts, 'DE-LU', :v, 15, 'test', now()) "
                 "ON CONFLICT DO NOTHING"),
            [{"ts": ts.to_pydatetime(), "v": value} for ts in idx],
        )  # fmt: skip


def test_evaluate_daily_scores_each_day_once(engine: Engine) -> None:
    seed_prices(engine, TOMORROW - timedelta(days=7), TOMORROW, 100.0)
    slots = day_index(TOMORROW)
    fc = pd.DataFrame({"p10": 90.0, "p50": 104.0, "p90": 110.0}, index=slots)
    write_predictions(engine, fc, "price", "gridsense-price:3", forecast_cutoff(TOMORROW), "r")
    late = pd.DataFrame({"p10": 0.0, "p50": 0.0, "p90": 0.0}, index=slots)  # after the cutoff
    write_predictions(engine, late, "price", "gridsense-price:4",
                      forecast_cutoff(TOMORROW) + timedelta(hours=2), "r2")  # fmt: skip

    out = evaluate_daily.fn(at(13, 45), engine)
    assert out["evaluated"]["price"] == [
        {"day": TOMORROW.isoformat(), "model_version": "gridsense-price:3", "mae": 4.0,
         "baseline_mae": 0.0}]  # fmt: skip
    with engine.connect() as conn:
        row = conn.execute(text("SELECT model_version, mae, coverage_p10_p90, n_slots "
                                "FROM evaluation_daily")).one()  # fmt: skip
    assert tuple(row) == ("gridsense-price:3", 4.0, 1.0, 96)

    again = evaluate_daily.fn(at(14, 15), engine)
    assert again["status"] == "skipped"
    assert count(engine, "SELECT count(*) FROM evaluation_daily") == 1

    # monitor reads it back
    assert rolling_mae(engine, "price", at(17).local)["mae_7d"] == 4.0


def test_monitor_records_ratio_once_a_day(
    engine: Engine, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    monkeypatch.setattr("flows.monitor.champion_backtest_mae", lambda target: 2.0)
    with engine.begin() as conn:
        conn.execute(text("INSERT INTO evaluation_daily (delivery_date, target, model_version, "
                          "mae, baseline_mae, coverage_p10_p90, n_slots) "
                          "VALUES (:d, 'price', 'v', 3.0, 5.0, 0.75, 96)"),
                     [{"d": TODAY - timedelta(days=i)} for i in range(3)])  # fmt: skip
    csv = tmp_path / "daily_summary.csv"
    site = tmp_path / "site"
    calls: list[date] = []

    def fake_drift(eng: Engine, today: date, folder: Path) -> dict[str, Any]:
        calls.append(today)
        return {"drift_share": 0.6, "n_drifted": 3, "n_columns": 5, "threshold": 0.5,
                "retrain_suggested": True, "drifted_columns": ["a", "b", "c"],
                "empty_columns": ["c"], "current_days": [str(TODAY)],
                "report_url": "https://x/drift/2026-12-01.html",
                "latest_url": "https://x/drift/latest.html"}  # fmt: skip

    started: list[dict[str, str]] = []
    alerts: list[tuple[str, list[str]]] = []

    def run(ctx: RunContext, **kw: Any) -> dict[str, Any]:
        def notify(title: str, lines: list[str]) -> bool:
            alerts.append((title, lines))
            return True

        return monitor.fn(ctx, engine, csv, site, fake_drift, started.append, notify, **kw)

    assert run(at(12))["status"] == "skipped"
    out = run(at(17, 10))
    assert out["price"] == {"day": TODAY.isoformat(), "days": 3, "mae_7d": 3.0,
                            "baseline_mae_7d": 5.0, "backtest_mae": 2.0, "ratio": 1.5,
                            "state": "alert", "streak": 3, "alert": True}  # fmt: skip
    assert out["ren_share"]["state"] == "no data"
    assert out["summary_changed"] is True
    lines = csv.read_text(encoding="utf-8").splitlines()
    assert len(lines) == 4  # header + 3 price days
    assert lines[-1] == f"{TODAY},price,v,3.000,5.000,0.750,3.000,2.000,1.500,alert"
    assert out["drift"]["drift_share"] == 0.6 and out["drift"]["retrain_suggested"] is True
    assert out["report_url"] == "https://x/drift/2026-12-01.html" and calls == [TODAY]

    # Step 8.3: both rules fired -> retrain workflow started once, alert with the values
    assert out["retrain"]["action"] == "trigger" and out["retrain"]["dispatched"] is True
    assert len(started) == 1 and started[0]["force"] == "true"
    assert "price: 7-day MAE 3.0 EUR/MWh = 1.50x backtest MAE 2.0" in started[0]["reason"]
    assert "data drift: 60% of features drifted (3/5, threshold 50%)" in started[0]["reason"]
    title, lines = alerts[0]
    assert "monitor rule fired" in title and out["alert_sent"] is True
    assert "retrain workflow started" in lines and any("drift report" in x for x in lines)

    assert run(at(18, 10))["status"] == "skipped"
    forced = run(at(18, 20, force=True))
    assert forced["summary_changed"] is False  # same data: CSV unchanged, nothing to commit
    assert forced["retrain"]["action"] == "cooldown" and len(started) == 1  # no second retrain
    assert alerts[1][1][-2].startswith("no retrain: cooldown until")

    # demonstration overrides: stricter thresholds for one run -> no rule fires
    calm = run(at(18, 30, force=True), alert_ratio=2.0, drift_threshold=0.7)
    assert calm["price"]["state"] == "ok" and calm["drift"]["retrain_suggested"] is False
    assert calm["retrain"] == {"action": "none"} and len(alerts) == 2
    assert calm["overrides"] == {"alert_ratio": 2.0, "drift_threshold": 0.7}


def test_monitor_records_a_failed_dispatch(
    engine: Engine, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    monkeypatch.setattr("flows.monitor.champion_backtest_mae", lambda target: 2.0)

    def drifted(eng: Engine, today: date, folder: Path) -> dict[str, Any]:
        return {"drift_share": 0.9, "n_drifted": 9, "n_columns": 10, "threshold": 0.5,
                "retrain_suggested": True}  # fmt: skip

    def no_token(inputs: dict[str, str]) -> None:
        raise RuntimeError("GITHUB_TOKEN / GITHUB_REPOSITORY missing")

    alerts: list[list[str]] = []
    out = monitor.fn(at(17, 10), engine, tmp_path / "s.csv", tmp_path / "site", drifted,
                     no_token, lambda t, lines: alerts.append(lines) or False)  # fmt: skip
    assert out["retrain"]["dispatched"] is False and "GITHUB_TOKEN" in out["retrain"]["error"]
    assert any("retrain NOT started" in x for x in alerts[0]) and out["alert_sent"] is False
    # a failed dispatch does not start the cooldown: the next run tries again
    again = monitor.fn(at(18, 10, force=True), engine, tmp_path / "s.csv", tmp_path / "site",
                       drifted, no_token, lambda t, lines: True)  # fmt: skip
    assert again["retrain"]["action"] == "trigger"


def test_monitor_failed_drift_keeps_performance_and_fails(
    engine: Engine, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    monkeypatch.setattr("flows.monitor.champion_backtest_mae", lambda target: 2.0)
    monkeypatch.setattr("flows.monitor.send_alert", lambda *a, **k: False)
    with engine.begin() as conn:
        conn.execute(text("INSERT INTO evaluation_daily (delivery_date, target, model_version, "
                          "mae, baseline_mae, n_slots) VALUES (:d, 'price', 'v', 1.0, 5.0, 96)"),
                     {"d": TODAY})  # fmt: skip

    def broken(eng: Engine, today: date, folder: Path) -> dict[str, Any]:
        raise RuntimeError("no stored forecasts: nothing to compare")

    csv = tmp_path / "daily_summary.csv"
    with pytest.raises(RuntimeError, match="drift check failed"):
        monitor.fn(at(17, 10), engine, csv, tmp_path / "site", broken)
    assert csv.exists()  # performance summary written before the drift check
    with engine.connect() as conn:
        status, details = conn.execute(text("SELECT status, details FROM pipeline_runs "
                                            "WHERE flow_name = 'monitor'")).one()  # fmt: skip
    assert status == "failed" and details["price"]["state"] == "ok"
    assert "nothing to compare" in details["drift_error"]


def no_data(monkeypatch: pytest.MonkeyPatch) -> None:
    """Retrain without reading history: empty target data and feature tables."""
    monkeypatch.setattr("flows.retrain.prepare_target",
                        lambda eng, name: (pd.DataFrame(), date(2024, 1, 1), TODAY))  # fmt: skip
    monkeypatch.setattr("flows.retrain.shared_features",
                        lambda eng, ranges: {name: pd.DataFrame() for name in ranges})  # fmt: skip


def test_retrain_guard_and_weekly_idempotency(
    engine: Engine, monkeypatch: pytest.MonkeyPatch
) -> None:
    trained: list[str] = []
    no_data(monkeypatch)
    monkeypatch.setattr("flows.retrain.train_target",
                        lambda name, *_: trained.append(name) or {"version": "2"})  # fmt: skip
    monkeypatch.setattr("flows.retrain.dvc_push", lambda: "pushed")
    sunday = date(2026, 12, 6)
    assert retrain.fn(at(3, day=TODAY), engine)["status"] == "skipped"  # Tuesday
    out = retrain.fn(at(3, day=sunday), engine)
    assert out["week"] == "2026-W49" and out["dvc_push"] == "pushed"
    assert trained == ["price", "ren_share"]
    assert retrain.fn(at(4, day=sunday), engine)["status"] == "skipped"  # same week
    assert trained == ["price", "ren_share"]


def test_triggered_retrain_reports_the_promotion_decision(
    engine: Engine, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Started by the monitor (manual dispatch + force): gate result goes into the alert."""
    no_data(monkeypatch)
    monkeypatch.setattr("flows.retrain.train_target",
                        lambda name, *_: {"version": "8", "alias": "challenger"})  # fmt: skip
    monkeypatch.setattr("flows.retrain.gate", lambda name, version, ok: {
        "decision": "rejected", "reason": "MAE not better", "champion": "7",
        "challenger": version})  # fmt: skip
    monkeypatch.setattr("flows.retrain.dvc_push", lambda: "pushed")
    sent: list[tuple[str, list[str]]] = []
    monkeypatch.setattr("flows.retrain.send_alert",
                        lambda title, lines: sent.append((title, lines)) or True)  # fmt: skip
    out = retrain.fn(at(19, manual=True, force=True), engine, ("price",),
                     reason="data drift: 60% of features drifted")  # fmt: skip
    assert out["reason"].startswith("data drift") and out["price"]["gate"]["decision"] == "rejected"
    title, lines = sent[0]
    assert title == "retrain 2026-W49 (triggered by monitor)" and out["alert_sent"] is True
    assert lines[0] == "price: v8 vs champion v7: REJECTED - MAE not better"
    assert lines[-1] == "trigger: data drift: 60% of features drifted"


def test_usage_reports_once_a_month_and_warns_above_the_limit(
    engine: Engine, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """Step 8.4: Neon size + rows per table, monthly, warning at 70 % of the free storage."""
    from flows.usage import usage
    from gridsense.monitoring.usage import write_usage

    seed_prices(engine, TODAY - timedelta(days=1), TODAY, 100.0)
    alerts: list[list[str]] = []

    def notify(title: str, lines: list[str]) -> bool:
        alerts.append(lines)
        return True

    out = usage.fn(at(7, manual=True), engine, notify)
    prices = next(t for t in out["tables"] if t["table"] == "prices")
    assert prices["rows"] == count(engine, "SELECT count(*) FROM prices") > 0
    assert out["db_mb"] > 0 and out["limit_mb"] == 1024 and out["warning"] is False
    assert alerts == []  # a test database is far below 70 % of 1 GB
    again = usage.fn(at(8, manual=True), engine, notify)
    assert again["status"] == "skipped" and "2026-12" in again["reason"]

    monkeypatch.setattr("gridsense.config.settings.monitoring.neon_storage_limit_mb", 1.0)
    full = usage.fn(at(9, manual=True, force=True), engine, notify)
    assert full["warning"] is True and full["used_share"] > 0.7 and full["alert_sent"] is True
    assert "Neon storage" in alerts[0][0] and alerts[0][1].startswith("largest: ")

    path = tmp_path / "usage.csv"
    assert write_usage(engine, path) == 2 * len(out["tables"])  # two successful reports
    header = path.read_text(encoding="utf-8").splitlines()[0]
    assert header == "month,checked_at,table,rows,table_mb,db_mb,limit_mb,used_share"
